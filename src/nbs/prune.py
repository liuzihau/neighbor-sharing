"""Apply the checkpoint retention rule to existing runs. Dry run unless ``--apply``.

    python -m nbs.prune runs/owt            # list what would be deleted and the space it frees
    python -m nbs.prune runs/owt --apply

A run is any directory below the root holding a ``config.yaml``.
* Complete runs (``complete.json``) keep only their final checkpoint update (``--keep-final``, default 1;
  step and full files of one update count as one) and lose any leftover ``last.pt``.
* Unfinished runs keep ``last.pt`` (crash recovery) and the newest ``--keep`` (default 3) updates.
* Partial ``*.pt.tmp`` files (left by a failed save) are removed in both, unless modified in the last
  ``--tmp-min-age`` minutes (default 30), which could be a save in progress. Prune between queue runs.
"""
import argparse
from pathlib import Path

from .train import prune_checkpoints


def plan(root, keep, keep_final, tmp_min_age):
    for config in sorted(Path(root).rglob("config.yaml")):
        run = config.parent
        complete = (run / "complete.json").exists()
        removed = prune_checkpoints(run / "checkpoints", keep_final if complete else keep, dry_run=True,
                                    tmp_min_age=tmp_min_age)
        removed += prune_checkpoints(run, None, dry_run=True, tmp_min_age=tmp_min_age)   # last.pt.tmp
        if complete and (run / "last.pt").exists():
            removed.append(run / "last.pt")
        if removed:
            yield run, complete, removed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root")
    parser.add_argument("--keep", type=int, default=3)
    parser.add_argument("--keep-final", type=int, default=1)
    parser.add_argument("--tmp-min-age", type=float, default=30.0, help="minutes")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    total = 0
    for run, complete, removed in plan(args.root, args.keep, args.keep_final, args.tmp_min_age * 60):
        size = sum(p.stat().st_size for p in removed if p.exists())
        total += size
        print(f"{run} ({'complete' if complete else 'unfinished'}): {len(removed)} files, {size / 2**30:.1f} GiB")
        for path in removed:
            print(f"    {path.name}")
            if args.apply:
                path.unlink(missing_ok=True)
    print(f"{'freed' if args.apply else 'would free'} {total / 2**30:.1f} GiB"
          + ("" if args.apply else " (dry run; add --apply to delete)"))


if __name__ == "__main__":
    main()
