"""Stage summary: one row per run, plus the decision files.

    python -m nbs.report --data owt [--stage stage1a] [--csv summary.csv]

Columns: arm, seed, cell, last update, raw and EMA NELBO at 5k and 8k (with
Monte-Carlo SE), the training-curve AUC of the raw NELBO over 2k-5k
(trapezoid over the 250-update validations, divided by the span), the clip
rate and update RMS over the run, peak memory and hours.
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from .config import ROOT

NAME = re.compile(r"^(?P<arm>.+?)-(?P<cell>default|lr[0-9e.-]+-wu\d+)-s(?P<seed>\d+)(?P<rest>.*)$")


def summarize(run):
    row = {"run": run.name}
    match = NAME.match(run.name)
    if match:
        row.update(arm=match["arm"], cell=match["cell"], seed=int(match["seed"]), variant=match["rest"] or "")
    valid = [json.loads(l) for l in (run / "valid.jsonl").read_text().splitlines()] if (run / "valid.jsonl").exists() else []
    by_update = {r["update"]: r for r in valid}
    for step in (5000, 8000):
        if step in by_update:
            r = by_update[step]
            row[f"raw@{step}"] = r["raw"]
            row[f"ema@{step}"] = r["ema"]
            row[f"mc_se@{step}"] = r.get("raw_mc_se")
    span = sorted(u for u in by_update if 2000 <= u <= 5000)
    if len(span) >= 2 and span[0] == 2000 and span[-1] == 5000:
        x = np.array(span, dtype=float)
        y = np.array([by_update[u]["raw"] for u in span])
        row["auc_2k_5k"] = float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)) / (x[-1] - x[0]))
    metrics = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()] if (run / "metrics.jsonl").exists() else []
    if metrics:
        row["update"] = metrics[-1]["update"]
        row["clip_rate"] = float(np.mean([m.get("clip_rate", np.nan) for m in metrics]))
        rms = [m["update_rms_rel"] for m in metrics if "update_rms_rel" in m]
        row["update_rms_rel"] = float(np.mean(rms)) if rms else None
        row["mem_gb"] = max(m.get("mem_gb", 0) for m in metrics)
        row["hours"] = metrics[-1].get("elapsed_h")
        row["tok_s"] = float(np.median([m["tok_s"] for m in metrics[1:]] or [metrics[0]["tok_s"]]))
    row["complete"] = (run / "complete.json").exists()
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="owt")
    parser.add_argument("--stage", default="stage1a")
    parser.add_argument("--csv", default=None)
    args = parser.parse_args(argv)
    base = ROOT / "runs" / args.data / args.stage
    runs = sorted(p for p in base.iterdir() if p.is_dir() and p.name != "decisions")
    rows = [summarize(run) for run in runs]
    keys = []
    for row in rows:
        keys += [k for k in row if k not in keys]
    out = args.csv or base / "summary.csv"
    with open(out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['run']:34s} u={row.get('update')} raw5k={row.get('raw@5000', float('nan')):.4f} "
              f"ema5k={row.get('ema@5000', float('nan')):.4f} clip={row.get('clip_rate', float('nan')):.2f} "
              f"h={row.get('hours') or 0:.2f}")
    for path in sorted((base / "decisions").glob("*.json")) if (base / "decisions").exists() else []:
        print(f"\n== {path.name}\n" + path.read_text()[:4000])
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
