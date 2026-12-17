import json

import numpy as np

from nbs.decide import holm, pooled_sd, three_way


def test_three_way_pass_kill():
    sd, df = 0.005, 9
    big = three_way(np.array([0.03, 0.025, 0.035, 0.03]), sd, df)
    assert holm([big])[0]["status"] == "pass"
    null = three_way(np.array([0.001, -0.002, 0.0, 0.001]), sd, df)
    assert holm([null])[0]["status"] == "kill"


def test_pooled_sd():
    sd, df = pooled_sd([np.array([1.0, 2.0, 3.0]), np.array([5.0, 7.0])])
    assert df == 3 and abs(sd - np.sqrt((2 + 2) / 3)) < 1e-12


def test_calibration_and_spatial_end_to_end(tmp_path):
    from nbs.decide import calibration, spatial

    def run(name, value):
        d = tmp_path / name
        d.mkdir()
        (d / "valid.jsonl").write_text(json.dumps({"update": 5000, "raw": value, "ema": value}) + "\n")
        return d

    runs = {"default": {1: run("d1", 4.00), 2: run("d2", 4.01)}, "x": {1: run("x1", 3.98)},
            "rerun": {1: run("r1", 4.001)}}
    decision = calibration(runs, tmp_path / "cal.json")
    assert decision["needs"] == {"cell": "x", "seed": 2}
    runs["x"][2] = run("x2", 4.005)
    assert calibration(runs, tmp_path / "cal.json")["cell"] == "default"

    rng = np.random.default_rng(0)
    base = {s: 4.0 + rng.normal(0, 0.005) for s in range(1, 5)}
    arms = {}
    effects = {"snp": -0.03, "s5": 0.0, "enp_src": -0.002, "s2_sg": 0.0, "hollow_bnp": -0.001, "hollow_s": 0.0,
               "far_np": 0.0, "enp": -0.04, "a0": 0.0, "s3": -0.005}
    for arm, effect in effects.items():
        arms[arm] = {s: run(f"{arm}{s}", base[s] + effect + rng.normal(0, 0.002)) for s in range(1, 5)}
    decision = spatial(arms, tmp_path / "spatial.json")
    statuses = {r["arm"]: r["status"] for r in decision["families"]["S(a)"]}
    assert statuses["snp"] == "pass"
    assert decision["continue_pair"] == ["snp", "s5"]
    assert decision["S"] == "pass" and decision["S_arms"] == ["snp"]
    assert set(decision["families"]["S(b)"]) == {"snp", "enp"}
