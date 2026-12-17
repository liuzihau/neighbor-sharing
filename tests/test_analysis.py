import json

import numpy as np
import pytest
import torch

from conftest import tiny_cfg

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _trained(arm, tiny_data, tmp_path, extra=()):
    from nbs.train import Trainer
    out = tmp_path / arm
    cfg = tiny_cfg(arm, tiny_data, ["train.steps=3", "train.checkpoint.save=[3]", "train.checkpoint.ema=[3]",
                                    *extra])
    Trainer(cfg, out).run()
    return out / "checkpoints" / "step-0000003.pt", cfg


@cuda
def test_eval_probes_cuts_readouts(tiny_data, tmp_path):
    from nbs.data import validation_rows
    from nbs.evaluate import load_checkpoint, nelbo, nll_k
    from nbs.probes import attention_cuts, usable_fraction
    from nbs.readouts import gradient_landing, relay

    path, cfg = _trained("hollow_bnp", tiny_data, tmp_path)
    model, aux, cfg2, update = load_checkpoint(path, "ema", "cuda", with_aux=True)
    assert update == 3 and aux is not None
    rows = validation_rows(tiny_data / "valid.bin", 32, 8, 2026)
    assert np.isfinite(nelbo(model, rows, cfg2, batch=4)["nelbo"])
    r = nll_k(model, rows, cfg2, K=4, batch=4)
    assert np.isfinite(r["nll"]) and len(r["per_step"]) == 4
    # K = L-1 one token per step equals K large; just check it runs
    assert np.isfinite(nll_k(model, rows, cfg2, K=31, batch=4)["nll"])
    cuts = attention_cuts(model, rows, cfg2, blocks=(2, 3), far=4, batch=4)
    assert np.isfinite(cuts["cost_neighbor_minus_far"])
    unigram = np.ones(50259)
    g = usable_fraction(model, cfg2, rows, rows, unigram, [2], [0, 1], 0.5, seeds=(0,), width=16)
    assert g and all("rho" in x for x in g)
    land = gradient_landing(model, aux, rows[:2], cfg2, pairs_per_row=2)
    for offset, shares in land.items():
        if shares["pairs"]:
            assert shares["target"] < 1e-6       # the hollow mask: no gradient reaches the target's state
    rel = relay(model, aux, rows[:4], cfg2)
    assert set(rel) == {"-1", "1"}


@cuda
def test_t0_nll_k_uses_carry(tiny_data, tmp_path):
    from nbs.data import validation_rows
    from nbs.evaluate import load_checkpoint, nll_k
    path, cfg = _trained("t0", tiny_data, tmp_path)
    model, _, cfg2, _ = load_checkpoint(path, "raw", "cuda")
    with torch.no_grad():
        model.carry_norm.weight.fill_(1.0)       # make the carry matter
    rows = validation_rows(tiny_data / "valid.bin", 32, 8, 2026)
    warm = nll_k(model, rows, cfg2, K=4, batch=4)["nll"]
    cold = nll_k(model, rows, cfg2, K=4, batch=4, carry=False)["nll"]
    assert warm != cold


@cuda
def test_report_and_metrics(tiny_data, tmp_path, monkeypatch):
    import json as _json
    from nbs import report
    from nbs.train import Trainer
    out = tmp_path / "runs" / "x" / "stage1a" / "snp-default-s1"
    Trainer(tiny_cfg("snp", tiny_data, ["train.steps=4", "train.val_every=2"]), out).run()
    metrics = [_json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    assert all("clip_rate" in m and "update_rms_rel" in m for m in metrics)
    valid = [_json.loads(l) for l in (out / "valid.jsonl").read_text().splitlines()]
    assert [v["update"] for v in valid] == [0, 2, 4] and all(v["raw_mc_se"] > 0 for v in valid)
    row = report.summarize(out)
    assert row["arm"] == "snp" and row["seed"] == 1 and row["complete"]
