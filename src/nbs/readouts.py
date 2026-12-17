"""Pre-registered readouts of the hollow block (descriptive; S-ctx needs them).

    python -m nbs.readouts CKPT --out hollow.jsonl

1. ``attention``: at selected sources, the private block's attention entropy and
   its mass on the source itself (the target key is masked out).
2. ``gradient landing``: for single pairs, where the gradient of the hollow loss
   lands at h^{N-1} (the private block's input): the source i, the target j
   (zero by construction), the local context |k - i| <= 4, and the rest.
3. ``relay``: in the last *shared* trunk block (block N-1), remove attention to
   key j either from the source i only ("source") or from every query
   ("all"); report the rise of the hollow head's CE at the pairs. If the
   source-only cut accounts for most of the all-query cut, block N-1 relays j's
   state into i, and the hollow head is not reading a distributed reconstruction.
"""
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F

from .aux import pair_select
from .diffusion import cuda_generator, mix_seed
from .model import modulate


def _noisy(ids, rate, seed, start, mask_id):
    generator = cuda_generator(ids.device, mix_seed(seed, "readout", rate, start))
    masked = torch.rand(ids.shape, device=ids.device, generator=generator) <= rate
    masked[:, 0] = False
    return torch.where(masked, torch.full_like(ids, mask_id), ids), masked


def _pair_ce(aux, offset, out, c, rows, source, labels, mask_id):
    shift, scale = aux.modulations[str(offset)](c).chunk(2, dim=-1)
    z = modulate(aux.norms[str(offset)](out[rows, source]), shift, scale)
    logits = aux.heads[str(offset)](z).float()
    logits[:, mask_id] = float("-inf")
    return F.cross_entropy(logits, labels, reduction="none")


def gradient_landing(model, aux, rows, cfg, rate=0.5, pairs_per_row=8, seed=None, local=4):
    device = next(model.parameters()).device
    seed = cfg["eval"]["seed"] if seed is None else seed
    mask_id, boundary = cfg["data"]["mask_id"], cfg["data"]["boundary_ids"]
    shares = {offset: np.zeros(4) for offset in aux.offsets}
    count = {offset: 0 for offset in aux.offsets}
    for k in range(len(rows)):
        ids = torch.from_numpy(np.asarray(rows[k:k + 1])).to(device)
        noisy, masked = _noisy(ids, rate, seed, k, mask_id)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, captured, c = model.trunk(noisy, capture=(aux.layer,))
        h = captured[aux.layer].float().detach()
        c = c.float()
        cos, sin = model.rope(ids.shape[1], device)
        for offset in aux.offsets:
            selected, start = pair_select(ids, masked, boundary, offset)
            sources = (selected[0].nonzero()[:, 0] + start)
            if sources.numel() == 0:
                continue
            pick = sources[torch.randperm(sources.numel(), generator=torch.Generator().manual_seed(k))[:pairs_per_row]
                           .to(sources.device)]
            for i in pick.tolist():
                x = h.clone().requires_grad_(True)
                out = aux.run_block(offset, x, c, cos, sin)
                label = ids[0, i + offset] if aux.label == "neighbor" else ids[0, i]
                ce = _pair_ce(aux, offset, out, c, torch.zeros(1, dtype=torch.long, device=device),
                              torch.tensor([i], device=device), label[None], mask_id)
                grad, = torch.autograd.grad(ce.sum(), x)
                energy = grad[0].pow(2).sum(-1)
                total = float(energy.sum()) + 1e-30
                j = i + offset
                near = (torch.arange(ids.shape[1], device=device) - i).abs() <= local
                near[i] = False
                near[j] = False
                parts = [float(energy[i]), float(energy[j]), float(energy[near].sum())]
                parts.append(total - sum(parts))
                shares[offset] += np.array(parts) / total
                count[offset] += 1
    return {str(o): dict(zip(["source", "target", f"local<={local}", "rest"], (shares[o] / max(count[o], 1)).tolist()),
                         pairs=count[o]) for o in aux.offsets}


@torch.no_grad()
def relay(model, aux, rows, cfg, rate=0.5, seed=None, batch=4):
    device = next(model.parameters()).device
    seed = cfg["eval"]["seed"] if seed is None else seed
    mask_id, boundary = cfg["data"]["mask_id"], cfg["data"]["boundary_ids"]
    last_shared = aux.layer - 1          # 0-indexed trunk block that produces h^{layer}
    sums = {o: {"base": 0.0, "source": 0.0, "all": 0.0, "pairs": 0} for o in aux.offsets}
    for start in range(0, len(rows), batch):
        ids = torch.from_numpy(np.asarray(rows[start:start + batch])).to(device)
        noisy, masked = _noisy(ids, rate, seed, start, mask_id)
        B, L = ids.shape
        for offset in aux.offsets:
            selected, s0 = pair_select(ids, masked, boundary, offset)
            r, col = selected.nonzero(as_tuple=True)
            if r.numel() == 0:
                continue
            source = col + s0
            target = source + offset
            labels = ids[r, target] if aux.label == "neighbor" else ids[r, source]
            cut_source = torch.ones(B, 1, L, L, dtype=torch.bool, device=device)
            cut_source[r, 0, source, target] = False
            cut_all = torch.ones(B, 1, L, L, dtype=torch.bool, device=device)
            keys = torch.zeros(B, L, dtype=torch.bool, device=device)
            keys[r, target] = True
            cut_all &= ~keys[:, None, None, :]
            cut_all |= torch.eye(L, dtype=torch.bool, device=device)[None, None]   # a query always sees itself
            for name, masks in (("base", None), ("source", {last_shared: cut_source}), ("all", {last_shared: cut_all})):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, captured, c = model.trunk(noisy, capture=(aux.layer,), attn_masks=masks)
                    cos, sin = model.rope(L, device)
                    out = aux.run_block(offset, captured[aux.layer], c, cos, sin)
                    sums[offset][name] += float(_pair_ce(aux, offset, out, c, r, source, labels, mask_id).sum())
            sums[offset]["pairs"] += int(r.numel())
    result = {}
    for offset, s in sums.items():
        n = max(s["pairs"], 1)
        base, src, al = s["base"] / n, s["source"] / n, s["all"] / n
        result[str(offset)] = {"base_ce": base, "rise_source_only": src - base, "rise_all_queries": al - base,
                               "relay_share": (src - base) / (al - base) if al - base > 1e-6 else float("nan"),
                               "pairs": s["pairs"]}
    return result


def main(argv=None):
    from .config import compose
    from .data import validation_rows
    from .evaluate import hollow_readouts, load_checkpoint
    from .train import data_root

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--weights", default="raw", choices=["raw", "ema"])
    parser.add_argument("--arm", default=None)
    parser.add_argument("--data", default="owt")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    for path in args.checkpoints:
        cfg = compose(args.arm, args.data) if args.arm else None
        model, aux, cfg, update = load_checkpoint(path, args.weights, "cuda", cfg, with_aux=True)
        if aux is None or not hasattr(aux, "blocks"):
            raise SystemExit(f"{path}: no block auxiliary saved")
        rows = validation_rows(data_root(cfg) / "valid.bin", cfg["data"]["seq_len"], args.rows, cfg["eval"]["seed"])
        record = {"checkpoint": str(path), "update": update, "arm": cfg.get("arm"), "seed": cfg.get("seed"),
                  "attention": hollow_readouts(model, aux, rows, cfg),
                  "gradient_landing": gradient_landing(model, aux, rows[:16], cfg),
                  "relay": relay(model, aux, rows, cfg)}
        with open(args.out, "a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record, indent=1), flush=True)


if __name__ == "__main__":
    main()
