"""EXPLORATORY (post-hoc, written AFTER the PR-2026-11-14-02 verdict; NOT part of it): how much do the
E1/E2 ratios depend on which thread count each arm is measured at?

The frozen rule picked the fastest configuration under 20 W per arm, which put MemCore at 4 threads and
the Transformer at 8 threads, where its incremental power was unexpectedly low (reproduced later by
memcore/exp_displacement.py, so not treated as an artifact). This script recomputes
the same two ratios (same least/most favourable rounds, same counting-pass energy) with
  * the frozen rule (reproduces the verdict),
  * every arm at the SAME thread count, for 1, 2, 4 and 8 threads,
  * the frozen rule restricted to <= 4 threads,
and, for each, with median rounds instead of extreme rounds.

    python -m memcore.energy_posthoc --calibration results/exploratory/energy_2026-11-14/calibration.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from memcore.energy_frontier import CAP_W
from memcore.energy_verdict import j_per_token

ARMS = ("hybrid_128x4", "tf_128x4", "memory_only")


def pick(cal: dict, arm: str, allowed: set, cap: bool = True) -> dict | None:
    cs = [c for c in cal["configs"] if c["arm"] == arm and c["threads"] in allowed and (not cap or c["inc_pkg_W"] <= CAP_W)]
    return max(cs, key=lambda c: c["steps_per_s"] * c["tokens_per_step"]) if cs else None


def ratios(c_h, c_t, c_m, build_J, extreme: bool) -> dict:
    hi, lo = ("max", "min") if extreme else ("median", "median")
    e_t = 8e6 * j_per_token(c_t, lo)
    e_h = 2e6 * j_per_token(c_h, hi) + build_J
    e_m = 3e6 * j_per_token(c_m, hi) + build_J
    return {"threads": {"hybrid_128x4": c_h["threads"], "tf_128x4": c_t["threads"], "memory_only": c_m["threads"]},
            "inc_W": {"hybrid_128x4": c_h["inc_pkg_W"], "tf_128x4": c_t["inc_pkg_W"], "memory_only": c_m["inc_pkg_W"]},
            "E_tf_8M_J": e_t, "E_memcore_2M_J": e_h, "E_memory_only_J": e_m,
            "E1_ratio": e_h / e_t, "E1_pass": e_h <= 0.5 * e_t, "E2_ratio": e_m / e_t, "E2_pass": e_m <= 0.1 * e_t}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", required=True)
    a = ap.parse_args(argv)
    cal = json.loads(Path(a.calibration).read_text(encoding="utf-8"))
    build_J = cal["memory_build"]["inc_J"]
    variants = {"frozen_rule": ({1, 2, 4, 8}, True), "le_4_threads": ({1, 2, 4}, True)}
    for t in (1, 2, 4, 8):
        variants[f"all_at_{t}_threads"] = ({t}, False)
    res = {"lane": "EXPLORATORY (post-hoc; not part of the PR-2026-11-14-02 verdict)", "memory_build_J": build_J,
           "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "variants": {}}
    for name, (allowed, cap) in variants.items():
        cs = [pick(cal, arm, allowed, cap) for arm in ARMS]
        if any(c is None for c in cs):
            continue
        v = {"extreme_rounds": ratios(*cs, build_J, True), "median_rounds": ratios(*cs, build_J, False)}
        v["any_config_over_20W"] = any(c["inc_pkg_W"] > CAP_W for c in cs)
        res["variants"][name] = v
    out = Path(a.calibration).with_name("posthoc_sensitivity.json")
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{'variant':20s} {'threads h/t/m':14s} {'E_tf8M':>8s} {'E1':>6s} {'E2':>6s} | median: {'E1':>6s} {'E2':>6s}")
    for name, v in res["variants"].items():
        x, m = v["extreme_rounds"], v["median_rounds"]
        th = "/".join(str(x["threads"][k]) for k in ARMS)
        flag = " (a config >20 W)" if v["any_config_over_20W"] else ""
        print(f"{name:20s} {th:14s} {x['E_tf_8M_J']:8.0f} {x['E1_ratio']:6.3f} {x['E2_ratio']:6.3f} | "
              f"{m['E1_ratio']:6.3f} {m['E2_ratio']:6.3f}{flag}")
    print("wrote", out)


if __name__ == "__main__":
    main()
