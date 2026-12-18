"""G: usable-information probes (proposal Sec. 2.2) and the attention cut (Gate 1 Part B).

    python -m nbs.probes CKPT --layers 9,11,12 --offsets 0,1,-1,2,-2,16,-16 --rates 0.5 --out g.jsonl
    python -m nbs.probes CKPT --cuts --out cuts.jsonl

Usable fraction, for masked source i and masked target j = i + d at layer l:

    rho = (CE_uni(x_j) - CE(r_l(h^l_i), x_j)) / (CE_uni(x_j) - CE(p_hat_j, x_j))

r_l is a trainable MLP (default one hidden layer, width 768) whose output goes
through the checkpoint's own frozen final norm and unembedding. It is trained on
frozen states of probe-training rows (best of three learning rates, early
stopping on a 10% split) and evaluated on disjoint held-out rows. CE_uni uses the
training unigram counts; p_hat_j is the model's own prediction at j on the same
input. Pairs follow the NP selection rule (both masked, no boundary in between);
d = 0 is the masked source's own token. Numerators and denominators are reported
beside rho, and nu = rho(+-1) - rho(+-16).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .aux import pair_select
from .diffusion import cuda_generator, mix_seed, vocab_logits


def head_logits(model, h, c):
    """The main head's fp32 logits (MASK class at -inf, vocabulary padded for the matmul)."""
    return vocab_logits(model.final_features(h, c), model.out.weight, model.out.bias, model.mask_id)


@torch.no_grad()
def collect(model, rows, cfg, layers, offsets, rate, seed, batch=16):
    """States h^l at masked sources, labels and the model's own CE at the targets."""
    device = next(model.parameters()).device
    mask_id, boundary = cfg["data"]["mask_id"], cfg["data"]["boundary_ids"]
    out = {(l, d): {"h": [], "label": [], "ce_model": []} for l in layers for d in offsets}
    for start in range(0, len(rows), batch):
        ids = torch.from_numpy(np.asarray(rows[start:start + batch])).to(device)
        generator = cuda_generator(device, mix_seed(seed, "probe-mask", rate, start))
        masked = torch.rand(ids.shape, device=device, generator=generator) <= rate
        masked[:, 0] = False
        noisy = torch.where(masked, torch.full_like(ids, mask_id), ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            carry = model.trunk(noisy)[0] if model.carry_norm is not None else None
            h, captured, c = model.trunk(noisy, carry, capture=tuple(layers))
            logits_ce = []
            for b in range(ids.shape[0]):
                logits = vocab_logits(model.final_features(h[b], c), model.out.weight, model.out.bias, mask_id)
                logits_ce.append(F.cross_entropy(logits, ids[b], reduction="none"))
            ce_model = torch.stack(logits_ce)
        for d in offsets:
            if d == 0:
                content = ~torch.isin(ids, torch.as_tensor(boundary, device=device))
                rows_, cols = (masked & content).nonzero(as_tuple=True)
                source, target = cols, cols
            else:
                selected, source_start = pair_select(ids, masked, boundary, d)
                rows_, cols = selected.nonzero(as_tuple=True)
                source = cols + source_start
                target = source + d
            for l in layers:
                slot = out[(l, d)]
                slot["h"].append(captured[l][rows_, source].to(torch.bfloat16).cpu())
                if l == layers[0]:
                    pass
                slot["label"].append(ids[rows_, target].cpu())
                slot["ce_model"].append(ce_model[rows_, target].cpu())
    return {key: {k: torch.cat(v) for k, v in slot.items()} for key, slot in out.items()}


class Probe(nn.Module):
    def __init__(self, dim, width, depth):
        super().__init__()
        layers, d_in = [], dim
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.GELU()]
            d_in = width
        layers.append(nn.Linear(d_in, dim))
        self.net = nn.Sequential(*layers)

    def forward(self, h):
        return self.net(h)


def probe_ce(model, probe, h, labels, c, batch=4096):
    device = next(model.parameters()).device
    total = 0.0
    with torch.no_grad():
        for start in range(0, len(h), batch):
            x = h[start:start + batch].to(device).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = head_logits(model, probe(x), c)
            total += float(F.cross_entropy(logits, labels[start:start + batch].to(device), reduction="sum"))
    return total / max(len(h), 1)


def train_probe(model, train, held, c, width=768, depth=1, lrs=(1e-3, 3e-4, 1e-4), epochs=4, seed=0, batch=1024):
    """Best-of-lrs probe with early stopping; returns held-out CE per pair (mean)."""
    device = next(model.parameters()).device
    for p in model.parameters():
        p.requires_grad_(False)
    n = len(train["h"])
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=generator)
    split = max(1, n // 10)
    val_idx, fit_idx = order[:split], order[split:]
    best = (float("inf"), None)
    for lr in lrs:
        torch.manual_seed(seed)
        probe = Probe(model.dim, width, depth).to(device)
        optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=0.0)
        best_lr = (float("inf"), None)
        for _ in range(epochs):
            perm = fit_idx[torch.randperm(len(fit_idx), generator=generator)]
            for start in range(0, len(perm), batch):
                idx = perm[start:start + batch]
                x = train["h"][idx].to(device).float()
                y = train["label"][idx].to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = head_logits(model, probe(x), c)
                loss = F.cross_entropy(logits, y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            val = probe_ce(model, probe, train["h"][val_idx], train["label"][val_idx], c)
            if val < best_lr[0]:
                best_lr = (val, {k: v.detach().clone() for k, v in probe.state_dict().items()})
            else:
                break   # early stopping
        if best_lr[0] < best[0]:
            best = (best_lr[0], best_lr[1], lr)
    probe = Probe(model.dim, width, depth).to(device)
    probe.load_state_dict(best[1])
    return probe_ce(model, probe, held["h"], held["label"], c), best[2]


def usable_fraction(model, cfg, train_rows, held_rows, unigram, layers, offsets, rate, seeds=(0, 1), width=768,
                    depth=1):
    device = next(model.parameters()).device
    with torch.no_grad():
        c = model.condition(device)
    log_uni = torch.log(torch.as_tensor(unigram, dtype=torch.float64) / unigram.sum()).float()
    train = collect(model, train_rows, cfg, layers, offsets, rate, seed=cfg["eval"]["seed"])
    held = collect(model, held_rows, cfg, layers, offsets, rate, seed=cfg["eval"]["seed"] + 1)
    results = []
    for (l, d), held_slot in held.items():
        if len(held_slot["label"]) == 0 or len(train[(l, d)]["label"]) == 0:
            continue
        ce_uni = float(-log_uni[held_slot["label"]].clamp_min(-50).mean())
        ce_model = float(held_slot["ce_model"].mean())
        for seed in seeds:
            ce_probe, lr = train_probe(model, train[(l, d)], held_slot, c, width, depth, seed=seed)
            numerator, denominator = ce_uni - ce_probe, ce_uni - ce_model
            results.append({"layer": l, "offset": d, "rate": rate, "probe_seed": seed, "width": width, "depth": depth,
                            "ce_uni": ce_uni, "ce_model": ce_model, "ce_probe": ce_probe, "lr": lr,
                            "numerator": numerator, "denominator": denominator,
                            "rho": numerator / denominator if denominator > 0 else float("nan"),
                            "pairs_train": int(len(train[(l, d)]["label"])), "pairs_held": int(len(held_slot["label"]))})
    return results


# ----------------------------------------------------------------------------
@torch.no_grad()
def attention_cuts(model, rows, cfg, blocks=(9, 10, 11, 12), rate=0.5, far=16, seed=None, batch=8):
    """Masked-token CE after removing attention at blocks >= 9 (1-indexed) from masked i to:
    masked i+-1 ('neighbor'), the same number of random masked keys at distance > far ('far'),
    or revealed i+-1 ('revealed'). Returns mean CE over masked tokens for each condition."""
    device = next(model.parameters()).device
    seed = cfg["eval"]["seed"] if seed is None else seed
    mask_id = cfg["data"]["mask_id"]
    sums = {"base": 0.0, "neighbor": 0.0, "far": 0.0, "revealed": 0.0}
    cut_counts = {"neighbor": 0, "far": 0, "revealed": 0}
    count = 0
    for start in range(0, len(rows), batch):
        ids = torch.from_numpy(np.asarray(rows[start:start + batch])).to(device)
        B, L = ids.shape
        generator = cuda_generator(device, mix_seed(seed, "cut-mask", start))
        masked = torch.rand(ids.shape, device=device, generator=generator) <= rate
        masked[:, 0] = False
        noisy = torch.where(masked, torch.full_like(ids, mask_id), ids)
        idx = torch.arange(L, device=device)
        adjacent = (idx[:, None] - idx[None, :]).abs() == 1                       # (L, L)
        q_masked = masked[:, :, None]
        nb_cut = q_masked & masked[:, None, :] & adjacent[None]                    # (B, L, L)
        rev_cut = q_masked & (~masked)[:, None, :] & adjacent[None]
        # far control: per query, as many random masked keys at distance > far as neighbors cut
        far_ok = (q_masked & masked[:, None, :] & ((idx[:, None] - idx[None, :]).abs() > far)[None]).float()
        scores = torch.rand(far_ok.shape, device=device, generator=generator) * far_ok - (1 - far_ok)
        k = nb_cut.sum(-1)                                                         # (B, L) in {0, 1, 2}
        ranks = scores.argsort(-1, descending=True).argsort(-1)
        far_cut = (ranks < k[..., None]) & far_ok.bool()
        conditions = {"base": None, "neighbor": nb_cut, "far": far_cut, "revealed": rev_cut}
        for name, cut in conditions.items():
            masks = None
            if cut is not None:
                allowed = ~cut[:, None]                                            # (B, 1, L, L)
                masks = {b - 1: allowed for b in blocks}
                cut_counts[name] += int(cut.sum())
            with torch.autocast("cuda", dtype=torch.bfloat16):
                carry = model.trunk(noisy, attn_masks=masks)[0] if model.carry_norm is not None else None
                h, _, c = model.trunk(noisy, carry, attn_masks=masks)
                r, col = masked.nonzero(as_tuple=True)
                total = 0.0
                for s in range(0, r.numel(), 8192):
                    logits = head_logits(model, h[r[s:s + 8192], col[s:s + 8192]], c)
                    total += float(F.cross_entropy(logits, ids[r[s:s + 8192], col[s:s + 8192]], reduction="sum"))
            sums[name] += total
        count += int(masked.sum())
    result = {name: value / count for name, value in sums.items()}
    result["cost_neighbor"] = result["neighbor"] - result["base"]
    result["cost_far"] = result["far"] - result["base"]
    result["cost_neighbor_minus_far"] = result["cost_neighbor"] - result["cost_far"]
    result["cost_revealed"] = result["revealed"] - result["base"]
    result["cuts"] = cut_counts
    return result


def main(argv=None):
    from .data import TokenFile, validation_rows
    from .evaluate import load_checkpoint
    from .train import data_root

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--layers", default="9,11,12")
    parser.add_argument("--offsets", default="0,1,-1,2,-2,16,-16")
    parser.add_argument("--rates", default="0.5")
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--probe-seeds", default="0,1")
    parser.add_argument("--train-rows", type=int, default=256)
    parser.add_argument("--held-rows", type=int, default=128)
    parser.add_argument("--weights", default="raw", choices=["raw", "ema"])
    parser.add_argument("--cuts", action="store_true", help="attention cuts instead of probes")
    parser.add_argument("--arm", default=None)
    parser.add_argument("--data", default="owt")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    from .config import compose
    for path in args.checkpoints:
        cfg = compose(args.arm, args.data) if args.arm else None
        model, _, cfg, update = load_checkpoint(path, args.weights, "cuda", cfg)
        root = data_root(cfg)
        held = validation_rows(root / "valid.bin", cfg["data"]["seq_len"], args.held_rows, cfg["eval"]["seed"])
        records = []
        if args.cuts:
            record = attention_cuts(model, held, cfg)
            records.append(record)
        else:
            train_file = TokenFile(root / "train.bin", cfg["data"]["seq_len"])
            rng = np.random.default_rng(mix_seed(cfg["eval"]["seed"], "probe-train-rows"))
            train_rows = train_file.get(np.sort(rng.choice(train_file.rows, args.train_rows, replace=False)))
            unigram = np.load(root / "unigram.npy")
            for rate in [float(r) for r in args.rates.split(",")]:
                records += usable_fraction(model, cfg, train_rows, held, unigram,
                                           [int(x) for x in args.layers.split(",")],
                                           [int(x) for x in args.offsets.split(",")], rate,
                                           seeds=[int(s) for s in args.probe_seeds.split(",")],
                                           width=args.width, depth=args.depth)
        with open(args.out, "a") as handle:
            for record in records:
                record.update(checkpoint=str(path), update=update, weights=args.weights)
                handle.write(json.dumps(record) + "\n")
        print(f"[probes] {path}: {len(records)} records -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
