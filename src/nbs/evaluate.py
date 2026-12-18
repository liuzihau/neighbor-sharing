"""Evaluation: NELBO (with per-t-bin and per-neighbor-count profiles), teacher-forced
K-step NLL along the recursion (with the carry for T0 arms), hollow-block readouts.

    python -m nbs.evaluate CKPT [CKPT ...] --metrics nelbo,nll128,nll16 --out results.jsonl

Conventions shared by every arm (so paired differences are exact):
* the same validation rows (seeded subset of ``valid.bin``),
* NELBO: stratified times t_k = eps + (1 - eps)(k + 1/2)/N over the N rows, masks
  from a fixed generator; nats per token over positions 1..L-1;
* NLL_K: per row a fixed random order of positions 1..L-1 (position 0 is always
  visible, matching the NELBO), cut into K near-equal groups; step k reveals
  groups < k and scores group k. With a carry, step k receives h^N of step k-1
  (cold start at k = 0); dropout is off.
* T0 NELBO: two passes on the same input (the record's protocol).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .aux import build_aux, neighbor_counts
from .diffusion import cuda_generator, mix_seed, vocab_logits
from .model import DiT


# ----------------------------------------------------------------------------
def load_checkpoint(path, weights="ema", device="cuda", cfg=None, with_aux=False):
    """Model (and optionally aux) from a new-format or converted checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = cfg or state["config"]
    data, model_cfg = cfg["data"], cfg["model"]
    model = DiT(data["vocab_size"], data["mask_id"], dim=model_cfg["dim"], heads=model_cfg["heads"],
                blocks=model_cfg["blocks"], cond_dim=model_cfg["cond_dim"], dropout=model_cfg["dropout"],
                carry=cfg["carry"]["kind"] == "final")
    model.load_state_dict(state["model"])
    if weights == "ema":
        if "ema_by_name" in state:
            missing = model.load_state_dict(state["ema_by_name"], strict=False)
            if missing.missing_keys:
                raise KeyError(f"EMA lacks {missing.missing_keys}")
        elif "ema" in state:
            shadow = state["ema"]["shadow"] if isinstance(state["ema"], dict) else state["ema"]
            with torch.no_grad():
                for p, s in zip(model.parameters(), shadow):
                    p.copy_(s)
        else:
            raise KeyError(f"{path} has no EMA weights")
    model.to(device).eval()
    aux = None
    if with_aux and state.get("aux"):
        aux = build_aux(cfg["aux"], model_cfg, data["vocab_size"])
        aux.load_state_dict({k: v.float() for k, v in state["aux"].items()})
        aux.to(device).eval()
    return model, aux, cfg, int(state.get("update", -1))


def _carry(model):
    return model.carry_norm is not None


def _scored_nll(model, h, c, ids, positions_mask, chunk=8192):
    """-log p(x) at positions_mask (B, L) from the main head; returns (rows, cols, nll)."""
    rows, cols = positions_mask.nonzero(as_tuple=True)
    out = []
    for start in range(0, rows.numel(), chunk):
        r, col = rows[start:start + chunk], cols[start:start + chunk]
        logits = vocab_logits(model.final_features(h[r, col], c), model.out.weight, model.out.bias, model.mask_id)
        out.append(F.cross_entropy(logits, ids[r, col], reduction="none"))
    nll = torch.cat(out) if out else h.new_zeros(0, dtype=torch.float32)
    return rows, cols, nll


@torch.no_grad()
def nelbo(model, rows, cfg, batch=64, seed=None, bins=10, by_neighbor=False):
    """NELBO (nats/token over positions 1..L-1) with stratified t and fixed masks."""
    device = next(model.parameters()).device
    seed = cfg["eval"]["seed"] if seed is None else seed
    eps = cfg["diffusion"]["eps"]
    mask_id = cfg["data"]["mask_id"]
    was_training = model.training
    model.eval()
    n, length = rows.shape
    total = 0.0
    row_totals = []
    bin_sum, bin_count = np.zeros(bins), np.zeros(bins)
    nb_sum, nb_count = np.zeros(3), np.zeros(3)
    for start in range(0, n, batch):
        ids = torch.from_numpy(np.asarray(rows[start:start + batch])).to(device)
        k = torch.arange(start, start + ids.shape[0], device=device, dtype=torch.float64)
        t = (eps + (1 - eps) * (k + 0.5) / n).float()
        generator = cuda_generator(device, mix_seed(seed, "nelbo-mask", start))
        masked = torch.rand(ids.shape, device=device, generator=generator) <= t[:, None]
        masked[:, 0] = False
        noisy = torch.where(masked, torch.full_like(ids, mask_id), ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            carry_state = model.trunk(noisy)[0] if _carry(model) else None
            h, _, c = model.trunk(noisy, carry_state)
            r, col, nll = _scored_nll(model, h, c, ids, masked)
        weighted = nll / t[r]
        total += float(weighted.sum())
        per_row = torch.zeros(ids.shape[0], device=device).index_add_(0, r, weighted)
        row_totals.append(per_row.cpu().numpy())
        which = torch.clamp((t * bins).long(), max=bins - 1).cpu().numpy()
        np.add.at(bin_sum, which, per_row.cpu().numpy())
        np.add.at(bin_count, which, 1)
        if by_neighbor:
            counts = neighbor_counts(ids, masked, cfg["data"]["boundary_ids"]).long()[r, col]
            nb_sum += torch.zeros(3, device=device).index_add_(0, counts, weighted).cpu().numpy()
            nb_count += torch.bincount(counts, minlength=3).cpu().numpy()
    model.train(was_training)
    rows_nelbo = np.concatenate(row_totals) / (length - 1)
    out = {"nelbo": total / (n * (length - 1)), "examples": n,
           "mc_se": float(rows_nelbo.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
           "bins": {"edges": np.linspace(0, 1, bins + 1).tolist(),
                    "per_token": (bin_sum / np.maximum(bin_count, 1) / (length - 1)).tolist()}}
    if by_neighbor:
        out["by_neighbor_count"] = {"weighted_sum": nb_sum.tolist(), "tokens": nb_count.tolist()}
    return out


def orders_for(n_rows, length, seed, start=0):
    """Fixed random orders over positions 1..L-1, keyed by (seed, row index)."""
    out = np.empty((n_rows, length - 1), dtype=np.int64)
    for k in range(n_rows):
        out[k] = 1 + np.random.default_rng(mix_seed(seed, "order", start + k)).permutation(length - 1)
    return out


@torch.no_grad()
def nll_k(model, rows, cfg, K, batch=64, seed=None, carry=True, knockout=None):
    """Teacher-forced K-step NLL along the recursion (nats/token over positions 1..L-1).

    ``carry=False`` evaluates a carry model with the cold carry at every step.
    ``knockout`` (optional callable) edits the carried state before each step.
    """
    device = next(model.parameters()).device
    seed = cfg["eval"]["seed"] if seed is None else seed
    mask_id = cfg["data"]["mask_id"]
    model.eval()
    n, length = rows.shape
    sizes = [len(part) for part in np.array_split(np.arange(length - 1), K)]
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    total = 0.0
    per_step = np.zeros(K)
    for start in range(0, n, batch):
        ids = torch.from_numpy(np.asarray(rows[start:start + batch])).to(device)
        order = torch.from_numpy(orders_for(ids.shape[0], length, seed, start)).to(device)
        visible = torch.zeros_like(ids, dtype=torch.bool)
        visible[:, 0] = True
        previous = None
        for k in range(K):
            if bounds[k + 1] == bounds[k]:
                continue
            group = order[:, bounds[k]:bounds[k + 1]]
            noisy = torch.where(visible, ids, torch.full_like(ids, mask_id))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                state = previous if (carry and _carry(model)) else None
                if state is not None and knockout is not None:
                    state = knockout(state, visible)
                h, _, c = model.trunk(noisy, state)
                target = torch.zeros_like(visible).scatter_(1, group, True)
                _, _, nll = _scored_nll(model, h, c, ids, target)
            total += float(nll.sum())
            per_step[k] += float(nll.sum())
            visible.scatter_(1, group, True)
            previous = h if _carry(model) else None
    return {"nll": total / (n * (length - 1)), "K": K, "examples": n,
            "per_step": (per_step / (n * np.maximum(np.diff(bounds), 1))).tolist()}


@torch.no_grad()
def hollow_readouts(model, aux, rows, cfg, batch=16, seed=None, t_value=0.5):
    """Attention entropy / self / target mass of the private block at selected sources."""
    device = next(model.parameters()).device
    seed = cfg["eval"]["seed"] if seed is None else seed
    acc = {}
    for start in range(0, len(rows), batch):
        ids = torch.from_numpy(np.asarray(rows[start:start + batch])).to(device)
        generator = cuda_generator(device, mix_seed(seed, "readout", start))
        masked = torch.rand(ids.shape, device=device, generator=generator) <= t_value
        masked[:, 0] = False
        noisy = torch.where(masked, torch.full_like(ids, cfg["data"]["mask_id"]), ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, captured, c = model.trunk(noisy, capture=(aux.layer,))
        cos, sin = model.rope(ids.shape[1], device)
        stats = aux.attention_stats(captured[aux.layer].float(), c.float(), cos, sin, ids, masked, cfg["data"]["boundary_ids"])
        for offset, values in stats.items():
            slot = acc.setdefault(offset, {"pairs": 0, "entropy": 0.0, "self_mass": 0.0, "target_mass": 0.0})
            for key in ("entropy", "self_mass", "target_mass"):
                slot[key] += values[key] * values["pairs"]
            slot["pairs"] += values["pairs"]
    return {str(o): {k: (v / max(s["pairs"], 1) if k != "pairs" else v) for k, v in s.items()}
            for o, s in acc.items()}


# ----------------------------------------------------------------------------
def main(argv=None):
    from .config import compose
    from .data import validation_rows
    from .train import data_root

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--metrics", default="nelbo,nll128,nll16")
    parser.add_argument("--weights", default="ema", choices=["ema", "raw"])
    parser.add_argument("--valid", default=None, help="valid.bin (default: the checkpoint's data root)")
    parser.add_argument("--examples", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--arm", default=None, help="config for converted checkpoints without one")
    parser.add_argument("--data", default="owt")
    parser.add_argument("--out", default=None, help="append JSON lines here")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    for path in args.checkpoints:
        cfg = compose(args.arm, args.data) if args.arm else None
        want_aux = "hollow" in args.metrics
        model, aux, cfg, update = load_checkpoint(path, args.weights, args.device, cfg, with_aux=want_aux)
        examples = args.examples or cfg["eval"]["examples"]
        batch = args.batch or cfg["eval"]["batch"]
        valid = Path(args.valid) if args.valid else data_root(cfg) / cfg["data"].get("valid_file", "valid.bin")
        rows = validation_rows(valid, cfg["data"]["seq_len"], examples, cfg["eval"]["seed"])
        record = {"checkpoint": str(path), "update": update, "weights": args.weights, "arm": cfg.get("arm"),
                  "seed": cfg.get("seed"), "valid": str(valid), "examples": len(rows)}
        for metric in args.metrics.split(","):
            if metric == "nelbo":
                record["nelbo"] = nelbo(model, rows, cfg, batch=batch, by_neighbor=True)
            elif metric.startswith("nll"):
                K = int(metric[3:])
                record[metric] = nll_k(model, rows, cfg, K, batch=batch)
                if _carry(model):
                    record[metric + "_cold"] = nll_k(model, rows, cfg, K, batch=batch, carry=False)
            elif metric == "hollow" and aux is not None:
                record["hollow"] = hollow_readouts(model, aux, rows[:256], cfg)
        line = json.dumps(record)
        print(line, flush=True)
        if args.out:
            with open(args.out, "a") as handle:
                handle.write(line + "\n")


if __name__ == "__main__":
    main()
