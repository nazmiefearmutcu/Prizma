"""EXPLORATORY (outside PR-2026-11-14-01): is the judges' preference just "MemCore uses more real words"?

Check 1 — validity-matched subsets: re-compute the G1/G2/R1 win shares only on prompts where the other
system's continuation uses at least as many valid words (share) as MemCore's. If the judges preferred
MemCore only for its vocabulary, its win share should collapse towards 0.5 on these prompts.
Check 2 (separate workflow, memcore/judge_workflow_coherence.js) re-judges the same blinded items with
instructions that ignore spelling and judge grammar and meaning only; `--judgments` points to its output.

    python -m memcore.gen_robustness [--judgments judge/judgments_coherence.json --tag coherence]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from memcore.gen_eval import COMPARISONS, OUT
from memcore.gen_verdict import binom_sf_half, clopper_pearson, judged_outcomes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--judgments", default=str(OUT / "judge" / "judgments.json"))
    ap.add_argument("--tag", default="primary")
    a = ap.parse_args(argv)
    key = json.loads((OUT / "private" / "judge_key.json").read_text(encoding="utf-8"))
    jraw = json.loads(Path(a.judgments).read_text(encoding="utf-8"))
    judgments = {j["id"]: j["choice"] for b in jraw for j in b.get("judgments", [])}
    outcomes, consistency, missing = judged_outcomes(judgments, key)
    m = json.loads((OUT / "metrics_per_sample.json").read_text(encoding="utf-8"))

    def validity(sys_name, p):
        rows = m["real"] if sys_name == "real" else m[f"{sys_name}_T0.8"]
        r = rows[p]
        return r["valid_words"] / r["n_words"] if r["n_words"] else 0.0

    res = {"tag": a.tag, "lane": "EXPLORATORY", "returned": len(judgments), "missing": len(missing),
           "order_consistency": consistency, "all_prompts": {}, "validity_matched": {}}
    for cname, x_sys, y_sys in COMPARISONS:
        sc = dict(outcomes.get(cname, []))
        for label, prompts in (("all_prompts", list(sc)),
                               ("validity_matched", [p for p in sc if validity(y_sys, p) >= validity(x_sys, p)])):
            w = sum(1 for p in prompts if sc[p] > 0)
            l = sum(1 for p in prompts if sc[p] < 0)
            res[label][cname] = {"x": x_sys, "y": y_sys, "prompts": len(prompts), "x_wins": w, "y_wins": l,
                                 "x_win_share": w / (w + l) if w + l else None,
                                 "ci95": clopper_pearson(w, w + l), "p_one_sided": binom_sf_half(w, w + l),
                                 "mean_validity_x": float(np.mean([validity(x_sys, p) for p in prompts])) if prompts else None,
                                 "mean_validity_y": float(np.mean([validity(y_sys, p) for p in prompts])) if prompts else None}
    out = OUT / "exploratory"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"robustness_{a.tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for label in ("all_prompts", "validity_matched"):
        print(f"--- {a.tag}: {label}")
        for cname, c in res[label].items():
            ws = "-" if c["x_win_share"] is None else f"{c['x_win_share']:.3f}"
            print(f"{cname:3s} {c['x']:>10s} vs {c['y']:<10s} n {c['prompts']:3d} wins {c['x_wins']:3d}-{c['y_wins']:<3d} "
                  f"share {ws} CI [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}] validity x {c['mean_validity_x']} y {c['mean_validity_y']}")
    print("order consistency:", consistency)


if __name__ == "__main__":
    main()
