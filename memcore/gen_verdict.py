"""Adjudicate PR-2026-11-14-01 (generation quality) from the per-sample metrics and the blind judgments.

    python -m memcore.gen_verdict --judgments results/memcore_gen_PR-2026-11-14-01/judge/judgments.json

Bars (frozen in docs/preregistry/2026-11-14-memcore-generation-quality.md):
  V   judge validity (precondition of G1/G2): the judge prefers the REAL continuation over TF@32M in
      >= 75% of decisive prompts, with >= 50% of the prompts decisive.
  G1  blind judges prefer MemCore@8M over TF@8M (equal gradient tokens).
  G2  blind judges prefer MemCore@8M over TF@32M (the Transformer had 4x the gradient tokens).
      G1/G2: one-sided exact binomial test of the win share among decisive prompts against 0.5,
      Holm over {G1, G2}, alpha 0.05.
  G3  no more verbatim copying than real text: share of MemCore@8M's word 8-grams found verbatim in the
      training split minus the same share for the real continuations; the upper end of a 95% paired
      bootstrap interval (over prompts) must be <= 0.05.
  G4  no more degeneration than real text: mean within-sample repeated word-3-gram rate, MemCore@8M
      minus real; upper end of the 95% paired bootstrap interval <= 0.05.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from memcore.gen_eval import COMPARISONS, OUT
from seq.stats import holm_correction


def binom_sf_half(k: int, n: int) -> float:
    """P(X >= k) for X ~ Binomial(n, 0.5), exact."""
    return float(sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n) if n > 0 else 1.0


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple:
    if n == 0:
        return (0.0, 1.0)

    def cdf(p, kk):                                    # P(X <= kk)
        return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(0, kk + 1))

    def solve(f, lo=0.0, hi=1.0):
        for _ in range(100):
            mid = (lo + hi) / 2
            if f(mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(lambda p: 1 - cdf(p, k - 1) >= alpha / 2)
    upper = 1.0 if k == n else solve(lambda p: cdf(p, k) <= alpha / 2)
    return (lower, upper)


def judged_outcomes(judgments: dict, key: dict) -> tuple:
    """Per comparison: list of (prompt, score) with score = sum over the two presentation orders of
    +1 (X preferred), -1 (Y preferred), 0 (tie or missing). Also the order-consistency statistics."""
    per = {}
    missing = [i for i in key if i not in judgments]
    for iid, k in key.items():
        c = judgments.get(iid, "tie")
        x_sys = next(x for (n, x, _) in COMPARISONS if n == k["comparison"])
        s = 0
        if c in ("A", "B"):
            chosen = k[c]
            s = 1 if chosen == x_sys else -1
        per.setdefault(k["comparison"], {}).setdefault(k["prompt"], []).append(s)
    out, consistency = {}, {}
    for cname, d in per.items():
        out[cname] = [(p, sum(v)) for p, v in sorted(d.items())]
        both = [v for v in d.values() if len(v) == 2 and 0 not in v]
        consistency[cname] = {"pairs_with_two_non_tie": len(both),
                              "same_system_both_orders": sum(1 for v in both if v[0] == v[1])}
    return out, consistency, missing


def bootstrap_upper(diff_fn, n: int, reps: int = 10000, seed: int = 7, q: float = 0.975) -> tuple:
    rng = np.random.default_rng(seed)
    vals = np.empty(reps)
    for r in range(reps):
        vals[r] = diff_fn(rng.integers(0, n, size=n))
    return float(np.quantile(vals, 1 - q)), float(np.quantile(vals, q))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--judgments", default=str(OUT / "judge" / "judgments.json"))
    ap.add_argument("--temp", default="0.8")
    a = ap.parse_args(argv)
    key = json.loads((OUT / "private" / "judge_key.json").read_text(encoding="utf-8"))
    jraw = json.loads(Path(a.judgments).read_text(encoding="utf-8"))
    judgments = {}
    duplicates = 0
    for batch in jraw:
        for j in batch.get("judgments", []):
            if j["id"] in judgments:
                duplicates += 1
            judgments[j["id"]] = j["choice"]
    unknown = [i for i in judgments if i not in key]
    outcomes, consistency, missing = judged_outcomes(judgments, key)

    res = {"registry_id": "PR-2026-11-14-01", "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "judge": {"items": len(key), "returned": len(judgments), "missing_treated_as_tie": len(missing),
                     "unknown_ids_ignored": len(unknown), "duplicate_ids": duplicates,
                     "order_consistency": consistency},
           "comparisons": {}, "bars": {}}
    for cname, x_sys, y_sys in COMPARISONS:
        sc = [s for _, s in outcomes.get(cname, [])]
        wins, losses = sum(1 for s in sc if s > 0), sum(1 for s in sc if s < 0)
        n = wins + losses
        res["comparisons"][cname] = {
            "x": x_sys, "y": y_sys, "prompts": len(sc), "x_wins": wins, "y_wins": losses, "ties": len(sc) - n,
            "decisive_share": n / len(sc) if sc else 0.0, "x_win_share": wins / n if n else None,
            "ci95": clopper_pearson(wins, n), "p_one_sided": binom_sf_half(wins, n)}
    v = res["comparisons"]["V"]
    v_pass = bool(v["x_win_share"] is not None and v["x_win_share"] >= 0.75 and v["decisive_share"] >= 0.5)
    res["bars"]["V_judge_valid"] = v_pass
    ps = [res["comparisons"][g]["p_one_sided"] for g in ("G1", "G2")]
    holm = holm_correction(ps)
    for g, h in zip(("G1", "G2"), holm):
        c = res["comparisons"][g]
        c["p_holm"] = h["p_adj"]
        res["bars"][g] = ("INCONCLUSIVE (judge invalid)" if not v_pass
                          else bool(h["reject"] and c["x_win_share"] is not None and c["x_win_share"] > 0.5))

    m = json.loads((OUT / "metrics_per_sample.json").read_text(encoding="utf-8"))
    mc, real = m[f"hybrid_8M_T{a.temp}"], m["real"]
    n = len(real)
    assert len(mc) == n

    def share(rows, idx, num, den):
        d = sum(rows[i][den] for i in idx)
        return sum(rows[i][num] for i in idx) / d if d else 0.0

    def mean_rate(rows, idx, num, den):
        return float(np.mean([rows[i][num] / rows[i][den] if rows[i][den] else 0.0 for i in idx]))

    allidx = np.arange(n)
    g3 = share(mc, allidx, "copied_8grams", "n_8grams") - share(real, allidx, "copied_8grams", "n_8grams")
    g3_ci = bootstrap_upper(lambda ix: share(mc, ix, "copied_8grams", "n_8grams")
                            - share(real, ix, "copied_8grams", "n_8grams"), n)
    g4 = mean_rate(mc, allidx, "repeated_3grams", "n_3grams") - mean_rate(real, allidx, "repeated_3grams", "n_3grams")
    g4_ci = bootstrap_upper(lambda ix: mean_rate(mc, ix, "repeated_3grams", "n_3grams")
                            - mean_rate(real, ix, "repeated_3grams", "n_3grams"), n, seed=8)
    res["bars"]["G3"] = bool(g3_ci[1] <= 0.05)
    res["bars"]["G4"] = bool(g4_ci[1] <= 0.05)
    res["objective_gated"] = {"G3_copy_share_diff": g3, "G3_ci95": g3_ci, "G4_repeat_rate_diff": g4, "G4_ci95": g4_ci}

    table = {}
    for name, rows in m.items():
        table[name] = {
            "word_validity": share(rows, allidx, "valid_words", "n_words"),
            "word_validity_first_half": share(rows, allidx, "valid_first_half", "n_first_half"),
            "word_validity_second_half": share(rows, allidx, "valid_second_half", "n_second_half"),
            "copied_8gram_share": share(rows, allidx, "copied_8grams", "n_8grams"),
            "median_longest_copied_words": float(np.median([r["longest_copied_words"] for r in rows])),
            "share_samples_copy_ge_16_words": float(np.mean([r["longest_copied_words"] >= 16 for r in rows])),
            "max_longest_copied_words": int(max(r["longest_copied_words"] for r in rows)),
            "repeated_3gram_rate": mean_rate(rows, allidx, "repeated_3grams", "n_3grams"),
            "words_per_sample": float(np.mean([r["n_words"] for r in rows]))}
    res["objective_table"] = table
    res["all_gated_bars_pass"] = bool(v_pass and res["bars"]["G1"] is True and res["bars"]["G2"] is True
                                      and res["bars"]["G3"] and res["bars"]["G4"])
    (OUT / "gen_verdict.json").write_text(json.dumps(res, indent=1), encoding="utf-8")

    for cname, c in res["comparisons"].items():
        ws = "-" if c["x_win_share"] is None else f"{c['x_win_share']:.3f}"
        print(f"{cname:3s} {c['x']:>10s} vs {c['y']:<10s} wins {c['x_wins']:3d}-{c['y_wins']:<3d} ties {c['ties']:3d} "
              f"share {ws} CI [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}] p {c['p_one_sided']:.2g}")
    print("judge order consistency:", consistency)
    print(f"G3 copy diff {g3:+.4f} CI {g3_ci[0]:+.4f}..{g3_ci[1]:+.4f} | G4 rep diff {g4:+.4f} CI {g4_ci[0]:+.4f}..{g4_ci[1]:+.4f}")
    for name, t in sorted(table.items()):
        print(f"{name:16s} valid {t['word_validity']:.3f} (1st {t['word_validity_first_half']:.3f} / 2nd "
              f"{t['word_validity_second_half']:.3f}) copy8 {t['copied_8gram_share']:.3f} "
              f"longest med {t['median_longest_copied_words']:.0f} max {t['max_longest_copied_words']} "
              f"rep3 {t['repeated_3gram_rate']:.3f}")
    print("BARS:", res["bars"], "| ALL PASS:", res["all_gated_bars_pass"])
    return res


if __name__ == "__main__":
    main()
