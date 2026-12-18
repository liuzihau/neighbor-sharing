import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

TINY = ["model.dim=64", "model.heads=4", "model.blocks=3", "model.cond_dim=16", "aux.layer=2",
        "train.global_batch=8", "train.micro_batch=4", "train.warmup=2", "train.val_examples=8",
        "train.val_batch=4", "train.loader_threads=0", "train.compile=false", "train.log_every=1", "train.val_every=0",
        "train.checkpoint.save=[]", "train.checkpoint.ema=[]", "train.checkpoint.full=[]",
        "train.checkpoint.last_every=0", "data.seq_len=32", "eval.examples=8", "eval.batch=4"]


@pytest.fixture
def tiny_data(tmp_path):
    """A tiny OWT-like token file (vocab 50259 ids, EOS 50256 every ~20 tokens)."""
    rng = np.random.default_rng(0)
    root = tmp_path / "data"
    root.mkdir()
    for split, rows in (("train", 64), ("valid", 16)):
        tokens = rng.integers(0, 1000, size=(rows, 32)).astype(np.uint16)
        tokens[rng.random(tokens.shape) < 0.05] = 50256
        tokens.tofile(root / f"{split}.bin")
    (root / "meta.json").write_text(json.dumps({"seq_len": 32, "vocab_size": 50259}))
    return root


def tiny_cfg(arm, data_root, extra=()):
    from nbs.config import compose
    return compose(arm, "owt", TINY + [f"data.root={data_root}"] + list(extra))
