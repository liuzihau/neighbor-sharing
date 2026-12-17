"""Stage runner: the Stage-0 smoke/benchmark and the Stage-1a plan as a self-checking queue.

    python -m nbs.stage stage0     --data owt            # tests, benchmark, 200-update smoke of every 1a arm
    python -m nbs.stage stage1a    --data owt [--phase calibration|spatial|continue|all] [--dry-run]
    python -m nbs.stage status     --data owt

Every run is a subprocess of ``nbs.train`` (one GPU, one process at a time).
A finished run is skipped, an interrupted run resumes from ``last.pt``, and a
continued run resumes from its full 5k checkpoint. Decision files are written to
``runs/<data>/stage1a/decisions/``. The queue stops where the proposal
pre-registers a human decision, and it never deletes a full checkpoint.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .config import ROOT

DEFAULT_CELL = {"lr": 3.0e-4, "warmup": 2500}
CELLS = {"default": DEFAULT_CELL,
         "lr6e-4-wu2500": {"lr": 6.0e-4, "warmup": 2500},
         "lr3e-4-wu1000": {"lr": 3.0e-4, "warmup": 1000},
         "lr6e-4-wu1000": {"lr": 6.0e-4, "warmup": 1000}}

EVERY_500_FROM_2500 = list(range(2500, 8001, 500))
G_TRAJECTORY = [250, 500, 750, 1000, 1500, 2000] + EVERY_500_FROM_2500
RETENTION = {
    # A0 (and calibration cells, which may become A0 seeds): G probes and the q curve.
    "a0": {"save": G_TRAJECTORY, "ema": [5000, 8000], "full": [5000, 8000]},
    # Swap pairs that may carry T (SNP/S5, ENP-src/S2-sg, hollow pair): 2.5k-8k every 500, full at 5k.
    "pair": {"save": EVERY_500_FROM_2500, "ema": [5000, 8000], "full": [5000, 8000]},
    # Everything else: the 5k decision checkpoint with EMA (ENP keeps a short G trajectory).
    "plain": {"save": [5000], "ema": [5000], "full": []},
    "enp": {"save": [1000, 2000, 3000, 4000, 5000], "ema": [5000], "full": []},
    "smoke": {"save": [], "ema": [], "full": [], "last_every": 100},
}

# Stage 1a spatial arms: (arm, seeds, retention, attribution on seed 1)
SPATIAL = [
    ("snp", 4, "pair", True), ("s5", 4, "pair", True),
    ("enp_src", 4, "pair", True), ("s2_sg", 4, "pair", True),
    ("hollow_bnp", 4, "pair", True), ("hollow_s", 4, "pair", True),
    ("enp", 2, "enp", True), ("s3", 2, "plain", True),
    ("far_np", 4, "plain", True), ("enp_copy", 1, "plain", False),
]
SMOKE_ARMS = ["a0", "enp", "enp_src", "s2_sg", "snp", "s5", "hollow_bnp", "hollow_s", "s3", "far_np",
              "enp_copy", "t0", "bnp"]


def stage_dir(data):
    return ROOT / "runs" / data


def run_dir(data, stage, name):
    return stage_dir(data) / stage / name


def benchmark_micro(data):
    """The stage-wide micro-batch chosen by the Stage-0 benchmark (or the config default)."""
    path = stage_dir(data) / "stage0" / "benchmark.json"
    if path.exists():
        return json.loads(path.read_text())["micro_batch"]
    return None


def is_complete(out, steps):
    path = Path(out) / "complete.json"
    return path.exists() and json.loads(path.read_text()).get("update", -1) >= steps


GLOBAL_SETS = []   # --set overrides applied to every run of this invocation (smoke tests on small GPUs)


def launch(arm, seed, out, data, steps, retention, cell=None, attribution=False, extra=(), dry_run=False):
    """Run (or resume, or skip) one training run in a subprocess. Returns True when complete."""
    out = Path(out)
    if is_complete(out, steps):
        print(f"[stage] skip {out.name} (complete at {steps})", flush=True)
        return True
    keep = RETENTION[retention]
    sets = [f"train.steps={steps}",
            f"train.checkpoint.save={json.dumps([s for s in keep['save'] if s <= steps])}",
            f"train.checkpoint.ema={json.dumps([s for s in keep['ema'] if s <= steps])}",
            f"train.checkpoint.full={json.dumps([s for s in keep['full'] if s <= steps])}",
            f"train.checkpoint.last_every={keep.get('last_every', 250)}"]
    cell = cell or DEFAULT_CELL
    sets += [f"train.lr={cell['lr']}", f"train.warmup={cell['warmup']}"]
    micro = benchmark_micro(data)
    if micro:
        sets.append(f"train.micro_batch={micro}")
    if attribution:
        sets.append("train.attribution.enabled=true")
    sets += list(extra) + GLOBAL_SETS
    command = [sys.executable, "-m", "nbs.train", "--arm", arm, "--data", data, "--seed", str(seed),
               "--out", str(out)] + [item for s in sets for item in ("--set", s)]
    print("[stage] " + " ".join(command), flush=True)
    if dry_run:
        return False
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.log", "a") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(command)}\n")
        log.flush()
        code = subprocess.call(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                               env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    if code != 0:
        raise SystemExit(f"[stage] {out.name} failed (exit {code}); see {out / 'train.log'}. "
                         "Re-running the stage resumes it.")
    return is_complete(out, steps)


# ----------------------------------------------------------------------------
def calibration_phase(data, dry_run=False):
    from .decide import calibration

    base = stage_dir(data) / "stage1a"
    decisions = base / "decisions"
    # A0 seed 2 at the default cell is scheduled first (it is the default's second seed).
    plan = [("default", 2, "a0-default-s2", 5000), ("default", 1, "a0-default-s1", 5000),
            ("default", 1, "a0-default-s1-rerun", 5000)]
    plan += [(cell, 1, f"a0-{cell}-s1", 5000) for cell in CELLS if cell != "default"]
    for cell, seed, name, steps in plan:
        launch("a0", seed, base / name, data, steps, "a0", CELLS[cell], dry_run=dry_run)
    if dry_run:
        return None
    runs = {cell: {1: base / f"a0-{cell}-s1"} for cell in CELLS}
    runs["default"][2] = base / "a0-default-s2"
    runs["rerun"] = {1: base / "a0-default-s1-rerun"}
    decision = calibration(runs, decisions / "calibration.json")
    if decision["needs"]:
        cell = decision["needs"]["cell"]
        launch("a0", 2, base / f"a0-{cell}-s2", data, 5000, "a0", CELLS[cell])
        runs[cell][2] = base / f"a0-{cell}-s2"
        decision = calibration(runs, decisions / "calibration.json")
    cell = decision["cell"]
    print(f"[stage] calibration: cell = {cell} {CELLS[cell]}", flush=True)
    if cell != "default" and CELLS[cell]["lr"] != DEFAULT_CELL["lr"]:
        # no carry has been trained at this learning rate: 1k-update T0 smoke at the new cell
        launch("t0", 1, base / f"t0-smoke-{cell}-s1", data, 1000, "smoke", CELLS[cell])
    # the winning cell's two runs become A0 seeds 1-2 and continue to 8k
    for seed in (1, 2):
        launch("a0", seed, base / f"a0-{cell}-s{seed}", data, 8000, "a0", CELLS[cell])
    return decision


def chosen_cell(data):
    path = stage_dir(data) / "stage1a" / "decisions" / "calibration.json"
    if not path.exists():
        raise SystemExit("[stage] calibration has not been decided yet; run --phase calibration first")
    return json.loads(path.read_text())["cell"]


def spatial_phase(data, dry_run=False):
    from .decide import spatial

    base = stage_dir(data) / "stage1a"
    cell_name = "default" if dry_run and not (base / "decisions" / "calibration.json").exists() else chosen_cell(data)
    cell = CELLS[cell_name]
    # seed-major order: every arm's seed 1 first, so a partial stage is still balanced
    max_seeds = max(seeds for _, seeds, _, _ in SPATIAL)
    for seed in range(1, max_seeds + 1):
        for arm, seeds, retention, attribution in SPATIAL:
            if seed <= seeds:
                launch(arm, seed, base / f"{arm}-{cell_name}-s{seed}", data, 5000, retention, cell,
                       attribution=attribution and seed == 1, dry_run=dry_run)
    if dry_run:
        return None
    arms = {arm: {s: base / f"{arm}-{cell_name}-s{s}" for s in range(1, seeds + 1)}
            for arm, seeds, _, _ in SPATIAL}
    arms["a0"] = {s: base / f"a0-{cell_name}-s{s}" for s in (1, 2)}
    decision = spatial(arms, base / "decisions" / "spatial.json")
    print(f"[stage] S = {decision['S']}; continue pair = {decision['continue_pair']}", flush=True)
    return decision


def continue_phase(data, dry_run=False, confirm=False):
    base = stage_dir(data) / "stage1a"
    path = base / "decisions" / "spatial.json"
    if not path.exists():
        raise SystemExit("[stage] S(a) has not been read yet; run --phase spatial first")
    decision = json.loads(path.read_text())
    if decision.get("continue_pair") is None:
        raise SystemExit(f"[stage] stop (pre-registered human decision): {decision.get('stop')}")
    if not confirm:
        raise SystemExit("[stage] S(a) chose to continue " + "/".join(decision["continue_pair"]) +
                         " to 8k. Check decisions/spatial.json, then re-run with --confirm-continue.")
    cell_name = chosen_cell(data)
    for arm in decision["continue_pair"]:
        for seed in range(1, 5):
            launch(arm, seed, base / f"{arm}-{cell_name}-s{seed}", data, 8000, "pair", CELLS[cell_name],
                   attribution=seed == 1, dry_run=dry_run)


# ----------------------------------------------------------------------------
def stage0(data, smoke_steps=200, micro_candidates=(64, 32, 16, 8, 4), dry_run=False, skip_benchmark=False):
    """Unit tests, micro-batch benchmark, and a short smoke run of every arm."""
    base = stage_dir(data) / "stage0"
    base.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        code = subprocess.call([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT,
                               env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        if code != 0:
            raise SystemExit("[stage0] unit tests failed")
        if not skip_benchmark:
            # a subprocess, so its GPU memory is released before the smoke runs
            code = subprocess.call([sys.executable, "-m", "nbs.benchmark", "--data", data, "--candidates",
                                    ",".join(map(str, micro_candidates)), "--out", str(base / "benchmark.json")],
                                   cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
            if code != 0:
                raise SystemExit("[stage0] benchmark failed")
            result = json.loads((base / "benchmark.json").read_text())
            print(f"[stage0] micro_batch = {result['micro_batch']}; estimates {result.get('hours_per_5k')}",
                  flush=True)
    for arm in SMOKE_ARMS:
        extra = ["train.val_every=100", "train.log_every=10"]
        if arm in ("snp", "enp"):
            extra.append("train.attribution.enabled=true")
            extra.append("train.attribution.every=50")
        launch(arm, 1, base / f"smoke-{arm}", data, smoke_steps, "smoke", extra=extra, dry_run=dry_run)
    if not dry_run:
        report = {}
        for arm in SMOKE_ARMS:
            lines = (base / f"smoke-{arm}" / "metrics.jsonl").read_text().splitlines()
            first, last = json.loads(lines[0]), json.loads(lines[-1])
            report[arm] = {"loss_first": first["loss"], "loss_last": last["loss"], "tok_s": last["tok_s"],
                           "mem_gb": last["mem_gb"]}
        (base / "smoke.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))


def status(data):
    for stage in ("stage0", "stage1a"):
        directory = stage_dir(data) / stage
        if not directory.exists():
            continue
        for out in sorted(p for p in directory.iterdir() if p.is_dir() and p.name != "decisions"):
            state = "complete" if (out / "complete.json").exists() else (
                "running/interrupted" if (out / "last.pt").exists() or (out / "metrics.jsonl").exists() else "pending")
            update = None
            if (out / "metrics.jsonl").exists():
                lines = (out / "metrics.jsonl").read_text().splitlines()
                update = json.loads(lines[-1])["update"] if lines else None
            print(f"{stage:8s} {out.name:40s} {state:20s} update={update}")
        decisions = directory / "decisions"
        if decisions.exists():
            for path in sorted(decisions.glob("*.json")):
                d = json.loads(path.read_text())
                print(f"decision {path.name}: " + json.dumps({k: d.get(k) for k in ('cell', 'S', 'continue_pair', 'stop')
                                                             if k in d}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["stage0", "stage1a", "status"])
    parser.add_argument("--data", default="owt")
    parser.add_argument("--phase", default="all", choices=["calibration", "spatial", "continue", "all"])
    parser.add_argument("--smoke-steps", type=int, default=200)
    parser.add_argument("--confirm-continue", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--micro-candidates", default="64,32,16,8,4")
    parser.add_argument("--set", action="append", default=[], help="override for every run (smoke tests only)")
    args = parser.parse_args(argv)
    GLOBAL_SETS.extend(args.set)
    if args.stage == "status":
        return status(args.data)
    if args.stage == "stage0":
        return stage0(args.data, args.smoke_steps, tuple(int(m) for m in args.micro_candidates.split(",")),
                      dry_run=args.dry_run, skip_benchmark=args.skip_benchmark)
    if args.phase in ("calibration", "all"):
        calibration_phase(args.data, args.dry_run)
    if args.phase in ("spatial", "all"):
        spatial_phase(args.data, args.dry_run)
    if args.phase == "continue" or (args.phase == "all" and not args.dry_run):
        continue_phase(args.data, args.dry_run, args.confirm_continue)


if __name__ == "__main__":
    main()
