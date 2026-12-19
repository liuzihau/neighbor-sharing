"""Checkpoint retention: newest `keep` updates while training, `keep_final` after, no partial files."""
import json

import pytest
import torch

from conftest import tiny_cfg

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def touch(directory, *names):
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"x" * 10)


def test_prune_groups_step_and_full_of_one_update(tmp_path):
    from nbs.train import prune_checkpoints
    d = tmp_path / "checkpoints"
    touch(d, "step-0000100.pt", "full-0000100.pt", "step-0000200.pt", "full-0000300.pt", "step-0000300.pt",
          "step-0000400.pt", "step-0000400.pt.tmp", "notes.txt")
    planned = prune_checkpoints(d, 2, dry_run=True)
    assert len(list(d.iterdir())) == 8                                   # dry run deletes nothing
    removed = prune_checkpoints(d, 2)
    assert sorted(p.name for p in removed) == sorted(p.name for p in planned)
    assert sorted(p.name for p in d.iterdir()) == ["full-0000300.pt", "notes.txt", "step-0000300.pt",
                                                   "step-0000400.pt"]
    assert prune_checkpoints(d, 0) == [] and len(list(d.iterdir())) == 4  # keep <= 0 keeps all


def test_failed_save_leaves_no_partial_file(tmp_path, monkeypatch):
    from nbs import train
    target = tmp_path / "last.pt"
    target.write_bytes(b"previous")

    def broken_save(obj, path):
        with open(path, "wb") as f:
            f.write(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(train.torch, "save", broken_save)
    with pytest.raises(RuntimeError):
        train.atomic_save({"a": 1}, target)
    assert target.read_bytes() == b"previous"
    assert not (tmp_path / "last.pt.tmp").exists()


@cuda
def test_trainer_keeps_newest_while_training_and_final_after(tiny_data, tmp_path):
    from nbs.train import Trainer
    common = ["train.steps=5", "train.checkpoint.save=[1,2,3,4,5]", "train.checkpoint.ema=[5]",
              "train.checkpoint.full=[2,5]", "train.checkpoint.last_every=1", "train.checkpoint.keep=2"]
    during = Trainer(tiny_cfg("a0", tiny_data, common + ["train.checkpoint.keep_final=0"]), tmp_path / "during")
    during.run()
    names = sorted(p.name for p in (tmp_path / "during" / "checkpoints").iterdir())
    assert names == ["full-0000005.pt", "step-0000004.pt", "step-0000005.pt"]
    after = Trainer(tiny_cfg("a0", tiny_data, common), tmp_path / "after")
    after.run()
    names = sorted(p.name for p in (tmp_path / "after" / "checkpoints").iterdir())
    assert names == ["full-0000005.pt", "step-0000005.pt"]
    assert not (tmp_path / "after" / "last.pt").exists()
    state = torch.load(tmp_path / "after" / "checkpoints" / "step-0000005.pt", map_location="cpu",
                       weights_only=False)
    assert "ema" in state


@cuda
def test_continuation_resumes_from_the_kept_final_full(tiny_data, tmp_path):
    from nbs.train import Trainer
    sets = ["train.checkpoint.save=[2,4]", "train.checkpoint.full=[2,4]", "train.checkpoint.last_every=0"]
    Trainer(tiny_cfg("a0", tiny_data, sets + ["train.steps=2"]), tmp_path / "r").run()
    longer = Trainer(tiny_cfg("a0", tiny_data, sets + ["train.steps=4"]), tmp_path / "r")
    assert longer.resume() and longer.update == 2


def test_prune_cli(tmp_path, capsys):
    from nbs.prune import main
    done, live = tmp_path / "stage1a" / "a0-s1", tmp_path / "stage1a" / "a0-s2"
    for run in (done, live):
        touch(run, "config.yaml")
    (done / "complete.json").write_text(json.dumps({"update": 5000}))
    touch(done / "checkpoints", "step-0004000.pt", "step-0005000.pt", "full-0005000.pt")
    touch(done, "last.pt")
    touch(live / "checkpoints", *[f"step-000{u}000.pt" for u in range(1, 6)])
    touch(live, "last.pt", "last.pt.tmp")
    main([str(tmp_path), "--tmp-min-age", "0"])
    assert "dry run" in capsys.readouterr().out
    assert len(list((live / "checkpoints").iterdir())) == 5
    main([str(tmp_path), "--tmp-min-age", "0", "--apply"])
    assert sorted(p.name for p in (done / "checkpoints").iterdir()) == ["full-0005000.pt", "step-0005000.pt"]
    assert not (done / "last.pt").exists()
    assert sorted(p.name for p in (live / "checkpoints").iterdir()) == ["step-0003000.pt", "step-0004000.pt",
                                                                       "step-0005000.pt"]
    assert (live / "last.pt").exists() and not (live / "last.pt.tmp").exists()
