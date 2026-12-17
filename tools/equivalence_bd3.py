"""Equivalence test: the new DiT vs the vendored BD3 DIT on converted old checkpoints.

Runs only where the old code exists (it imports BD3's ``models.dit``):

    PYTHONPATH=src:<dc-test>/src:<dc-test>/third_party/bd3 \
        python tools/equivalence_bd3.py OLD.ckpt [--carry-check NEW.pt]

1. Builds BD3's DIT (attn_backend=sdpa, no time conditioning: sigma = 0) and
   loads the old backbone weights; builds the new DiT from ``nbs.convert``.
2. Feeds identical noisy inputs under bf16 autocast, eval mode, and compares
   logits (MASK column excluded) and log-probabilities.
3. Also checks the auxiliary features of ENP (old PairMLPBranch vs new
   PairBranch) when the checkpoint has them.
Pass: in fp32 the log-probabilities agree to 1e-3 nats (exact up to summation order);
in bf16 the mean gap is below twice BD3's own bf16-vs-fp32 gap (bf16 kernels are not
batch-invariant, so no tighter bf16 test is meaningful).
"""
import argparse
import json
import sys

import torch
from torch.nn import functional as F


def bd3_model(vocab, length=1024):
    from omegaconf import OmegaConf
    from models.dit import DIT

    cfg = OmegaConf.create({
        "model": {"length": length, "hidden_size": 768, "cond_dim": 128, "n_heads": 12, "n_blocks": 12,
                  "dropout": 0.1, "attn_backend": "sdpa", "tie_word_embeddings": False, "adaln": True},
        "algo": {"parameterization": "subs", "cross_attn": False},
        "block_size": length,
        "loader": {"eval_batch_size": 4},
    })
    return DIT(cfg, vocab)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("old")
    parser.add_argument("--arm", default="a0")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--valid", default=None, help="old BD3 validation arrow dir (else random tokens)")
    args = parser.parse_args()

    from nbs.convert import convert
    from nbs.model import DiT
    from nbs.aux import build_aux

    device = torch.device(args.device)
    old = torch.load(args.old, map_location="cpu", weights_only=False)
    backbone = {k[len("backbone."):]: v for k, v in old["state_dict"].items()
                if k.startswith("backbone.") and not k.startswith("backbone.dcache_")}
    reference = bd3_model(50259)
    missing = reference.load_state_dict(backbone, strict=False)
    unexpected = [k for k in missing.unexpected_keys]
    real_missing = [k for k in missing.missing_keys if not k.endswith("inv_freq")]
    if unexpected or real_missing:
        sys.exit(f"BD3 load mismatch: missing {real_missing} unexpected {unexpected}")
    reference.to(device).eval()

    converted = convert(args.old, args.arm)
    cfg = converted["config"]
    model = DiT(50259, 50258, carry=cfg["carry"]["kind"] == "final")
    model.load_state_dict(converted["model"])
    model.to(device).eval()

    generator = torch.Generator(device=device).manual_seed(0)
    if args.valid:
        import numpy as np
        from datasets import load_from_disk
        rows = load_from_disk(args.valid).with_format("numpy", columns=["input_ids"])[:args.batch]["input_ids"]
        ids = torch.from_numpy(np.asarray(rows)).long().to(device)
    else:
        ids = torch.randint(0, 50257, (args.batch, 1024), device=device, generator=generator)
    t = torch.linspace(0.1, 0.9, args.batch, device=device)
    masked = torch.rand(ids.shape, device=device, generator=generator) <= t[:, None]
    masked[:, 0] = False
    noisy = torch.where(masked, torch.full_like(ids, 50258), ids)
    report = {"checkpoint": args.old, "inputs": "valid" if args.valid else "random"}

    def logp(net, bf16, is_reference):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            if is_reference:
                net.force_fp32_eval = not bf16
                out = net(noisy, torch.zeros(args.batch, device=device)).float()
                net.force_fp32_eval = False
            else:
                out = net(noisy, carry).float() if carry is not None else net(noisy).float()
        out[..., 50258] = float("-inf")
        return F.log_softmax(out, -1)[..., :50258]

    carry = None
    if model.carry_norm is not None:
        # old MemoryAdd at block 0's input: hidden + LayerNorm(previous h^N) (cold start: zeros)
        weight = old["state_dict"]["backbone.dcache_memory.final_state.norm.weight"].to(device)
        bias = old["state_dict"]["backbone.dcache_memory.final_state.norm.bias"].to(device)
        holder = {"state": None}

        def pre_hook(module, inputs, kwargs):
            x = inputs[0]
            previous = holder["state"] if holder["state"] is not None else torch.zeros_like(x)
            return (x + F.layer_norm(previous.float(), [x.shape[-1]], weight, bias).to(x.dtype),) + inputs[1:], kwargs

        reference.blocks[0].register_forward_pre_hook(pre_hook, with_kwargs=True)
        with torch.no_grad():
            reference.force_fp32_eval = True
            capture = {}
            handle = reference.output_layer.register_forward_pre_hook(
                lambda module, inputs: capture.__setitem__("h", inputs[0]))
            reference(noisy, torch.zeros(args.batch, device=device))
            handle.remove()
            reference.force_fp32_eval = False
            warm_ref = capture["h"].float()
            warm_new = model.trunk(noisy)[0].float()
        report["carry_cold_state_max_abs"] = float((warm_ref - warm_new).abs().max())
        holder["state"] = warm_ref
        carry = warm_ref
        report["carry"] = "warm (second pass on the same input)"

    ref32, new32 = logp(reference, False, True), logp(model, False, False)
    ref16, new16 = logp(reference, True, True), logp(model, True, False)
    gap = lambda a, b: (a - b).abs()
    report["fp32_logp_max_abs"] = float(gap(ref32, new32).max())
    report["bf16_logp_max_abs"] = float(gap(ref16, new16).max())
    report["bf16_logp_mean_abs"] = float(gap(ref16, new16).mean())
    report["bd3_bf16_vs_fp32_mean_abs"] = float(gap(ref16, ref32).mean())
    nll = lambda lp: float(-lp.gather(-1, ids[..., None])[..., 0][masked].mean())
    report["masked_nll"] = {"ref32": nll(ref32), "new32": nll(new32), "ref16": nll(ref16), "new16": nll(new16)}

    if converted["aux"]:
        from dcache.neighbor.prediction import PairMLPBranch
        from dcache.adapters.model import NativeAuxiliaryNorm
        aux = build_aux(cfg["aux"], cfg["model"], 50259)
        aux.load_state_dict(converted["aux"])
        aux.to(device).eval()
        with torch.no_grad():  # fp32: exact comparison
            _, captured, c = model.trunk(noisy, capture=(11,))
            h = captured[11]
            own, partner = h[:, 1:-1].reshape(-1, 768), h[:, 2:].reshape(-1, 768)
            branch_state = {k.split("branches.1.", 1)[1]: v for k, v in old["state_dict"].items()
                            if "dcache_neighbor.branches.1." in k}
            old_branch = PairMLPBranch(768, NativeAuxiliaryNorm(768, 128, True))
            old_branch.load_state_dict(branch_state)
            old_branch.to(device).eval()
            ref_z = old_branch(own, partner, c.expand(own.shape[0], -1)).float()
            new_z = aux.branches["1"].features(own, partner, c).float()
        report["aux_feature_max_abs"] = float((ref_z - new_z).abs().max())
        report["aux_feature_scale"] = float(ref_z.abs().mean())
    report["pass"] = (report["fp32_logp_max_abs"] < 1e-3
                      and report["bf16_logp_mean_abs"] < 2 * report["bd3_bf16_vs_fp32_mean_abs"]
                      and report.get("aux_feature_max_abs", 0.0) < 1e-3 * max(1.0, report.get("aux_feature_scale", 1.0)))
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
