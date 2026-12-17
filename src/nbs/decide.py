"""Pre-registered decisions (proposal Sec. 4, "Statistics").

Contrasts are paired per seed (shared data, times and masks). For a contrast
"arm beats control", the advantage per seed is NELBO(control) - NELBO(arm).
The SD is pooled within the metric over the paired differences of all decisive
contrasts available (centered within each contrast); the same-seed A0 rerun
does not enter the pool.

Three-way rule, per contrast:
  pass          one-sided interval excludes 0 (Holm-adjusted inside its family)
                and the estimate is >= 0.01 nats;
  kill          TOST equivalence at +-0.01, or the unadjusted one-sided 95%
                upper bound of the advantage is < 0.01;
  indeterminate otherwise.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

MARGIN = 0.01


def final_metric(run_dir, update, weights="ema"):
    """NELBO of ``run_dir`` at ``update`` from valid.jsonl (raw or EMA)."""
    path = Path(run_dir) / "valid.jsonl"
    if not path.exists():
        return None
    value = None
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record.get("update") == update:
            value = record[weights]
    return value


def paired(arm_values, control_values):
    """Advantages control - arm over the seeds both have."""
    seeds = sorted(set(arm_values) & set(control_values))
    return seeds, np.array([control_values[s] - arm_values[s] for s in seeds], dtype=float)


def pooled_sd(differences):
    """Pooled within-contrast SD over a list of paired-difference arrays."""
    ss, df = 0.0, 0
    for diff in differences:
        if len(diff) >= 2:
            ss += float(((diff - diff.mean()) ** 2).sum())
            df += len(diff) - 1
    return (math.sqrt(ss / df) if df else float("nan")), df


def three_way(diff, sd, df, holm_alpha=0.05):
    n = len(diff)
    estimate = float(diff.mean())
    if n == 0 or not math.isfinite(sd) or df == 0:
        return {"estimate": estimate, "n": n, "status": "insufficient"}
    se = sd / math.sqrt(n)
    t = estimate / se
    p_one_sided = float(1 - stats.t.cdf(t, df))
    upper = estimate + stats.t.ppf(0.95, df) * se
    lower = estimate - stats.t.ppf(0.95, df) * se
    tost = (lower > -MARGIN) and (upper < MARGIN)
    return {"estimate": estimate, "n": n, "se": se, "df": df, "p": p_one_sided, "upper95": upper,
            "lower95": lower, "tost_equivalent": bool(tost), "kill": bool(tost or upper < MARGIN),
            "holm_alpha": holm_alpha}


def holm(results, alpha=0.05):
    """Holm step-down on the 'p' of each result; sets 'status'."""
    order = sorted(range(len(results)), key=lambda k: results[k].get("p", 1.0))
    stopped = False
    for rank, k in enumerate(order):
        r = results[k]
        if r.get("status") == "insufficient":
            continue
        level = alpha / (len(results) - rank)
        r["holm_level"] = level
        significant = (not stopped) and r["p"] < level
        if not significant:
            stopped = True
        if significant and r["estimate"] >= MARGIN:
            r["status"] = "pass"
        elif r["kill"]:
            r["status"] = "kill"
        else:
            r["status"] = "indeterminate"
    return results


def calibration(runs, out, update=5000, weights="raw"):
    """A cell replaces the default only if it beats it by > 0.01 at 5k in two seeds.

    ``runs`` maps a cell name to {seed: run_dir}; 'default' must exist.
    Returns the decision dict (also written to ``out``)."""
    values = {cell: {s: final_metric(d, update, weights) for s, d in seeds.items()} for cell, seeds in runs.items()}
    default = values["default"]
    decision = {"update": update, "weights": weights, "values": values, "cell": "default", "needs": None}
    best, best_adv = None, MARGIN
    for cell, seeds in values.items():
        if cell == "default" or seeds.get(1) is None or default.get(1) is None:
            continue
        adv = default[1] - seeds[1]
        decision.setdefault("advantage_seed1", {})[cell] = adv
        if adv > best_adv:
            best, best_adv = cell, adv
    if best is not None:
        if values[best].get(2) is None:
            decision["needs"] = {"cell": best, "seed": 2}
        elif default.get(2) is not None and default[2] - values[best][2] > MARGIN:
            decision["cell"] = best
        decision["candidate"] = best
    if "rerun" in values and values["rerun"].get(1) is not None and default.get(1) is not None:
        decision["same_seed_rerun_gap"] = values["rerun"][1] - default[1]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(decision, indent=2))
    return decision


def spatial(arms, out, update=5000, weights="ema"):
    """S(a) (Holm over the label swaps), S(b), S(c) and the Far NP harm guard.

    ``arms`` maps an arm name to {seed: run_dir}."""
    values = {arm: {s: final_metric(d, update, weights) for s, d in seeds.items()} for arm, seeds in arms.items()}
    values = {arm: {s: v for s, v in seeds.items() if v is not None} for arm, seeds in values.items()}

    def contrast(arm, control):
        if arm not in values or control not in values:
            return [], np.zeros(0)
        return paired(values[arm], values[control])

    swaps = [("enp_src", "s2_sg"), ("snp", "s5"), ("hollow_bnp", "hollow_s")]
    support = [(arm, control) for arm in ("enp", "enp_src", "snp", "hollow_bnp") for control in ("a0", "s3")]
    families = {"S(a)": swaps, "S(c)": [("enp", "far_np")]}
    diffs = {pair: contrast(*pair) for pair in swaps + support + families["S(c)"]}
    guard = contrast("a0", "far_np")   # advantage of A0 over Far NP = Far NP's harm
    decisive = [diffs[pair][1] for pair in swaps + [("enp", "a0"), ("enp", "s3"), ("enp", "far_np")]]
    sd, df = pooled_sd(decisive)
    decision = {"update": update, "weights": weights, "pooled_sd": sd, "pooled_df": df, "values": values,
                "families": {}}
    # heterogeneity: a swap whose own SD exceeds 1.5x the pooled SD of the others is flagged and
    # also tested with its own SD (reported; the pre-registered rule is in the proposal)
    hetero = {}
    for k, pair in enumerate(swaps):
        own = diffs[pair][1]
        others = [d for j, d in enumerate(decisive) if j != k]
        other_sd, _ = pooled_sd(others)
        if len(own) >= 2 and math.isfinite(other_sd) and other_sd > 0:
            own_sd = float(own.std(ddof=1))
            hetero[f"{pair[0]}/{pair[1]}"] = {"own_sd": own_sd, "others_sd": other_sd,
                                             "flag": own_sd > 1.5 * other_sd,
                                             "own_sd_test": three_way(own, own_sd, len(own) - 1)}
    decision["heterogeneity"] = hetero

    def family(pairs):
        results = []
        for pair in pairs:
            seeds, diff = diffs[pair]
            r = three_way(diff, sd, df)
            r.update(arm=pair[0], control=pair[1], seeds=seeds)
            results.append(r)
        return holm(results)

    decision["families"]["S(a)"] = family(swaps)
    decision["families"]["S(c)"] = family(families["S(c)"])
    swap_status = {r["arm"]: r.get("status") for r in decision["families"]["S(a)"]}
    passing = [arm for arm, status in swap_status.items() if status == "pass"]
    # S(b) is tested for every arm whose swap passed (and for ENP, the record's arm, as a reference)
    decision["families"]["S(b)"] = {arm: family([(arm, "a0"), (arm, "s3")]) for arm in dict.fromkeys(passing + ["enp"])}
    seeds, harm = guard
    g = three_way(harm, sd, df)
    g["not_worse"] = bool(g.get("upper95", float("inf")) < MARGIN)
    decision["far_np_harm_guard"] = g
    supported = [arm for arm in passing
                 if all(r.get("status") == "pass" for r in decision["families"]["S(b)"][arm])]
    statuses = list(swap_status.values())
    if supported:
        decision["S"] = "pass"
        decision["S_arms"] = supported
    elif statuses and all(status == "kill" for status in statuses):
        decision["S"] = "kill"
    else:
        decision["S"] = "narrow"
    # T's pair (precondition and fallback). The hollow-only case is a pre-registered human decision.
    if swap_status.get("snp") == "pass":
        decision["continue_pair"] = ["snp", "s5"]
    elif swap_status.get("enp_src") == "pass":
        decision["continue_pair"] = ["enp_src", "s2_sg"]
    elif swap_status.get("hollow_bnp") == "pass":
        decision["continue_pair"] = None
        decision["stop"] = "only the hollow swap passed: T's pair is a human decision (proposal v5.1)"
    else:
        decision["continue_pair"] = None
        decision["stop"] = "no swap passed: T is not run as primary; budget goes to Stage 2 / Tier-2 seeds"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(decision, indent=2, default=float))
    return decision
