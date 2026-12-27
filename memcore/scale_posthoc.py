"""Post-hoc (NOT registered) analysis of the PR-2026-11-29-01 scale test, written after the verdict.

Reads the registered run files only and prints/writes numbers that the registration did not gate:
  * how much the 13x larger core changes each arm (large minus small, per budget, Welch two-sided);
  * what the neural core adds on top of the memory alone (hybrid minus memory-only);
  * the equal-token crossover budget at the large core (interpolated in log tokens);
  * per-token cost: analytic FLOPs and measured A100 throughput (contended: 6 processes shared one GPU);
  * how similar the small- and large-core MemCore training curves are;
  * the registered predictions next to the outcome.

    python -m memcore.scale_posthoc --out results/memcore_scale_PR-2026-11-29-01/colab
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from seq.stats import _welch, t_isf, t_sf

M = 1_000_000
BUDGETS = {"S": (2 * M, 8 * M, 32 * M), "L": (2 * M, 8 * M, 32 * M, 128 * M)}
PRED = {("tf", 2 * M): 2.05, ("tf", 8 * M): 1.75, ("tf", 32 * M): 1.55, ("tf", 128 * M): 1.43,
        ("hybrid", 2 * M): 1.63, ("hybrid", 8 * M): 1.57, ("hybrid", 32 * M): 1.50, ("hybrid", 128 * M): 1.44}


def run(out: Path, name: str) -> dict:
    return json.loads((out / "runs" / f"{name}.json").read_text(encoding="utf-8"))


def cell(out: Path, size: str, arm: str, tok: int) -> list:
    if arm == "memory":
        return [run(out, f"memory_only_s{s}")["test_bpc"] for s in (1, 2, 3)]
    return [run(out, f"{size}_{arm}_{tok // M}M_s{s}")["test_bpc"] for s in (1, 2, 3)]


def diff(a: list, b: list) -> dict:
    """mean(a) - mean(b) with a Welch 95% CI and a two-sided p-value."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = float(a.mean() - b.mean())
    t, df, se = _welch(a, b)
    half = float(t_isf(0.025, df) * se)
    return {"diff": d, "ci95": [d - half, d + half], "p_two_sided": float(min(1.0, 2 * t_sf(abs(t), df)))}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/memcore_scale_PR-2026-11-29-01/colab")
    a = ap.parse_args(argv)
    out = Path(a.out)
    mean = {(s, arm, t): float(np.mean(cell(out, s, arm, t))) for s in BUDGETS for arm in ("tf", "hybrid")
            for t in BUDGETS[s]}
    mem = cell(out, None, "memory", 0)
    res = {"note": "post-hoc, not registered; written after the verdict", "cell_means": {
        f"{s}/{arm}/{t // M}M": v for (s, arm, t), v in mean.items()}, "memory_only": float(np.mean(mem))}

    res["large_minus_small"] = {f"{arm}/{t // M}M": diff(cell(out, "L", arm, t), cell(out, "S", arm, t))
                                for arm in ("tf", "hybrid") for t in BUDGETS["S"]}
    res["hybrid_minus_memory_only"] = {f"{s}/{t // M}M": diff(cell(out, s, "hybrid", t), mem)
                                       for s in BUDGETS for t in BUDGETS[s]}

    # Equal-token crossover at the large core: gap(TF - MemCore) linear in log tokens between budgets.
    gaps = [(t, mean[("L", "tf", t)] - mean[("L", "hybrid", t)]) for t in BUDGETS["L"]]
    cross = None
    for (t0, g0), (t1, g1) in zip(gaps, gaps[1:]):
        if g0 > 0 >= g1:
            f = g0 / (g0 - g1)
            cross = math.exp(math.log(t0) + f * (math.log(t1) - math.log(t0)))
    res["equal_token_gap_L"] = {f"{t // M}M": g for t, g in gaps}
    res["equal_token_crossover_tokens_L"] = cross

    # Per-token cost.
    r_tf, r_h = run(out, "L_tf_128M_s1"), run(out, "L_hybrid_128M_s1")
    tput = {}
    for s in BUDGETS:
        for arm in ("tf", "hybrid"):
            v = [run(out, f"{s}_{arm}_{t // M}M_s{k}")["tok_per_s"] for t in BUDGETS[s] for k in (1, 2, 3)]
            tput[f"{s}/{arm}"] = float(np.mean(v))
    res["cost"] = {"flops_fwd_per_token": {"tf": r_tf["flops"]["total_fwd"], "hybrid": r_h["flops"]["total_fwd"]},
                   "flops_ratio_hybrid_over_tf": r_h["flops"]["total_fwd"] / r_tf["flops"]["total_fwd"],
                   "tok_per_s_mean_contended": tput,
                   "speed_ratio_hybrid_over_tf": {s: tput[f"{s}/hybrid"] / tput[f"{s}/tf"] for s in BUDGETS},
                   "train_seconds_128M_s1": {"tf": r_tf["train_seconds"], "hybrid": r_h["train_seconds"]}}

    # Small vs large MemCore curves at 32M (same eval steps): largest validation difference per seed.
    sim = {}
    for k in (1, 2, 3):
        cs, cl = run(out, f"S_hybrid_32M_s{k}")["curve"], run(out, f"L_hybrid_32M_s{k}")["curve"]
        assert [c["step"] for c in cs] == [c["step"] for c in cl]
        dv = [c2["val_bpc"] - c1["val_bpc"] for c1, c2 in zip(cs, cl)]
        sim[f"s{k}"] = {"max_abs_val_diff": float(max(map(abs, dv))), "final_val_diff_L_minus_S": float(dv[-1])}
    res["memcore_curves_32M_large_vs_small"] = sim

    # Learning-rate confound of large vs small MemCore (small ran at the registered 1e-3, large at the
    # tuned 2.5e-4): compare at the same rate on the last training-curve point (first 50,000 validation
    # characters, end of 8M tokens). Small: seeds 1-3 at 1e-3; large: the seed-0 tuning cells.
    small = [run(out, f"S_hybrid_8M_s{k}")["curve"][-1]["val_bpc"] for k in (1, 2, 3)]
    large = {f"{lr:g}": run(out, f"tune_L_hybrid_lr{lr:g}")["curve"][-1]["val_bpc"]
             for lr in (1.25e-4, 2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3)}
    res["same_rate_check_8M_val50k"] = {"small_lr1e-3_seeds1-3": small, "small_mean": float(np.mean(small)),
                                        "large_seed0_by_lr": large}

    res["predictions_vs_outcome"] = {f"L/{arm}/{t // M}M": {"predicted": p, "observed": mean[("L", arm, t)],
                                                            "error": mean[("L", arm, t)] - p}
                                     for (arm, t), p in PRED.items()}
    sm = {(arm, t): PRED[(arm, t)] for arm, t in PRED}
    res["predicted_gaps_implied_by_predicted_bpc"] = {
        "S1": sm[("tf", 8 * M)] - sm[("hybrid", 2 * M)], "S2": sm[("tf", 32 * M)] - sm[("hybrid", 8 * M)],
        "S3": sm[("tf", 128 * M)] - sm[("hybrid", 32 * M)]}
    res["predicted_gaps_as_written"] = {"S1": 0.12, "S2": 0.02, "S3": -0.01}
    (out / "scale_posthoc.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(main(), indent=1))
