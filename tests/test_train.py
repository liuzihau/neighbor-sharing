import json
import copy

import pytest
import torch

from conftest import tiny_cfg

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
def test_noise_independent_of_micro_batch(tiny_data, tmp_path):
    from nbs.train import Trainer
    a = Trainer(tiny_cfg("a0", tiny_data, ["train.micro_batch=2"]), tmp_path / "a")
    b = Trainer(tiny_cfg("a0", tiny_data, ["train.micro_batch=8"]), tmp_path / "b")
    for u in (0, 7):
        ta, ma, _ = a.update_noise(u)
        tb, mb, _ = b.update_noise(u)
        assert torch.equal(ta, tb) and torch.equal(ma, mb)


@cuda
def test_same_seed_arms_share_initial_trunk(tiny_data, tmp_path):
    from nbs.train import Trainer
    a = Trainer(tiny_cfg("a0", tiny_data), tmp_path / "a")
    b = Trainer(tiny_cfg("hollow_bnp", tiny_data), tmp_path / "b")
    for (na, pa), (nb, pb) in zip(a.model.named_parameters(), b.model.named_parameters()):
        assert na == nb and torch.equal(pa, pb)


@cuda
@pytest.mark.parametrize("arm", ["a0", "enp", "snp", "s5", "enp_src", "s2_sg", "hollow_bnp", "hollow_s", "s3",
                                 "far_np", "enp_copy", "t0", "bnp"])
def test_every_arm_trains(arm, tiny_data, tmp_path):
    from nbs.train import Trainer
    extra = ["aux.offsets=[-4,4]"] if arm == "far_np" else []
    trainer = Trainer(tiny_cfg(arm, tiny_data, ["train.steps=3"] + extra), tmp_path / arm)
    result = trainer.run()
    assert result["update"] == 3
    lines = (tmp_path / arm / "metrics.jsonl").read_text().splitlines()
    assert len(lines) == 3


@cuda
def test_resume_is_exact(tiny_data, tmp_path):
    from nbs.train import Trainer
    torch.backends.cudnn.deterministic = True
    straight = Trainer(tiny_cfg("enp", tiny_data, ["train.steps=4", "model.dropout=0.0"]), tmp_path / "straight")
    straight.run()
    first = Trainer(tiny_cfg("enp", tiny_data, ["train.steps=2", "model.dropout=0.0", "train.checkpoint.full=[2]"]),
                    tmp_path / "resumed")
    first.run()
    second = Trainer(tiny_cfg("enp", tiny_data, ["train.steps=4", "model.dropout=0.0", "train.checkpoint.full=[2]"]),
                     tmp_path / "resumed")
    second.run()
    for p, q in zip(straight.model.parameters(), second.model.parameters()):
        assert torch.allclose(p, q, atol=1e-6)


@cuda
def test_attribution_runs_and_matches_plain_step(tiny_data, tmp_path):
    from nbs.train import Trainer
    plain = Trainer(tiny_cfg("snp", tiny_data, ["train.steps=2", "model.dropout=0.0"]), tmp_path / "plain")
    plain.run()
    attr = Trainer(tiny_cfg("snp", tiny_data, ["train.steps=2", "model.dropout=0.0",
                                               "train.attribution.enabled=true", "train.attribution.every=1",
                                               "train.attribution.batch=4"]), tmp_path / "attr")
    attr.run()
    for p, q in zip(plain.model.parameters(), attr.model.parameters()):
        assert torch.allclose(p, q, atol=1e-5)
    records = (tmp_path / "attr" / "attribution.jsonl").read_text().splitlines()
    assert len(records) == 2


@cuda
def test_compiled_blocks_with_attribution_match_eager(tiny_data, tmp_path):
    """Stage 1a runs compiled; the hollow block and the attribution's double backward must work."""
    from nbs.train import Trainer
    runs = {}
    for compiled in ("false", "true"):
        trainer = Trainer(tiny_cfg("hollow_bnp", tiny_data, [
            "train.steps=3", "model.dropout=0.0", f"train.compile={compiled}", "train.attribution.enabled=true",
            "train.attribution.every=1", "train.attribution.batch=4"]), tmp_path / compiled)
        trainer.run()
        runs[compiled] = trainer
    for p, q in zip(runs["false"].model.parameters(), runs["true"].model.parameters()):
        assert torch.allclose(p, q, atol=1e-4)
    record = json.loads((tmp_path / "true" / "code.jsonl").read_text().splitlines()[-1])
    assert record["compile"] is True and "torch" in record


@cuda
def test_interrupted_attribution_run_has_no_duplicate_records(tiny_data, tmp_path):
    from nbs.train import Trainer
    args = ["train.steps=4", "train.checkpoint.last_every=2", "train.attribution.enabled=true",
            "train.attribution.every=1", "train.attribution.batch=4"]
    first = Trainer(tiny_cfg("snp", tiny_data, args), tmp_path / "run")
    step = first.train_step

    def interrupted_step():
        if first.update == 3:
            first.attribution.flush(tmp_path / "run" / "attribution.jsonl")
            raise KeyboardInterrupt
        return step()
    first.train_step = interrupted_step
    with pytest.raises(KeyboardInterrupt):
        first.run()
    Trainer(tiny_cfg("snp", tiny_data, args), tmp_path / "run").run()
    updates = [json.loads(line)["update"] for line in (tmp_path / "run" / "attribution.jsonl").read_text().splitlines()]
    assert updates == [0, 1, 2, 3], updates


@cuda
def test_aux_gradient_routing(tiny_data, tmp_path):
    """S2-sg / ENP-src: no gradient reaches the trunk through the partner term."""
    from nbs.train import Trainer
    cfg = tiny_cfg("enp_src", tiny_data)
    trainer = Trainer(cfg, tmp_path / "r")
    ids = trainer.stream.batch(0)[:4].cuda()
    t, masked, _ = trainer.update_noise(0)
    torch.manual_seed(0)
    with torch.no_grad():   # make the partner path non-trivial
        for branch in trainer.aux.branches.values():
            branch.head.weight.normal_()
    h = torch.randn(4, 32, 64, device="cuda", requires_grad=True)
    c = trainer.model.condition(torch.device("cuda"))
    total, _ = trainer.aux.loss(h, c, ids, masked[:4], t[:4], 128, trainer.boundary, 50258)
    grad, = torch.autograd.grad(total, h)
    # with own=grad, partner=sg, the gradient lands only on selected sources
    from nbs.aux import pair_select
    allowed = torch.zeros(4, 32, dtype=torch.bool, device="cuda")
    for offset in (-1, 1):
        sel, start = pair_select(ids, masked[:4], trainer.boundary, offset)
        r, col = sel.nonzero(as_tuple=True)
        allowed[r, col + start] = True
    assert grad[~allowed].abs().max() == 0
