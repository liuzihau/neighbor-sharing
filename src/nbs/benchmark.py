"""Stage-0 benchmark: one micro-batch size for every Stage-1a arm, and measured costs.

The micro-batch size does not change the objective (times, masks and data are
keyed per update), but the dropout stream is keyed per micro-batch, so a stage
uses one size for all arms. It is the largest candidate at which the heaviest
arm (hollow BNP with the shadow-moment attribution) fits with 15% headroom.
"""
import gc
import json
import time

import torch

from .config import compose

HEAVY = ("hollow_bnp", ["train.attribution.enabled=true"])
TIMED = ["a0", "enp", "snp", "hollow_bnp", "s3", "t0"]


def _trainer(arm, data, micro, out, extra=()):
    from .train import Trainer
    cfg = compose(arm, data, [f"train.micro_batch={micro}", "train.loader_threads=0", *extra])
    return Trainer(cfg, out)


def fits(data, micro, out):
    arm, extra = HEAVY
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        trainer = _trainer(arm, data, micro, out, extra)
        trainer.cfg["train"]["global_batch"] = micro * 2      # two micro-batches are enough to measure memory
        trainer.train_cfg["global_batch"] = micro * 2
        trainer.stream.global_batch = micro * 2
        trainer.train_step()
        trainer.train_step()
        peak = torch.cuda.max_memory_allocated()
        total = torch.cuda.get_device_properties(0).total_memory
        del trainer
        torch.cuda.empty_cache()
        return peak < 0.85 * total, peak / 2**30
    except torch.cuda.OutOfMemoryError as error:
        print(f"[benchmark] micro {micro}: out of memory ({str(error).splitlines()[0][:160]})", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        return False, float("inf")


def time_arm(arm, data, micro, out, updates=3):
    trainer = _trainer(arm, data, micro, out)
    trainer.train_step()                         # warm-up (allocator, kernels)
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(updates):
        trainer.train_step()
    torch.cuda.synchronize()
    seconds = (time.time() - start) / updates
    del trainer
    torch.cuda.empty_cache()
    return seconds


def choose_micro_batch(data, candidates, base):
    base.mkdir(parents=True, exist_ok=True)
    memory = {}
    chosen = None
    for micro in sorted(candidates, reverse=True):
        if 512 % micro:
            continue
        ok, peak = fits(data, micro, base / "bench-tmp")
        memory[micro] = peak
        print(f"[benchmark] micro {micro}: peak {peak:.1f} GiB, fits={ok}", flush=True)
        if ok:
            chosen = micro
            break
    if chosen is None:
        raise SystemExit("[benchmark] no micro-batch size fits the heaviest arm")
    seconds = {arm: time_arm(arm, data, chosen, base / "bench-tmp") for arm in TIMED}
    return {"micro_batch": chosen, "peak_gib": memory, "seconds_per_update": seconds,
            "hours_per_5k": {arm: round(s * 5000 / 3600, 2) for arm, s in seconds.items()},
            "device": torch.cuda.get_device_name(0)}


def main(argv=None):
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="owt")
    parser.add_argument("--candidates", default="64,32,16,8,4")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    result = choose_micro_batch(args.data, [int(m) for m in args.candidates.split(",")], out.parent)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
