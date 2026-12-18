"""Bars of PR-2026-11-14-02 (docs/preregistry/2026-11-14-memcore-energy-20w.md).

    python -m memcore.energy_verdict --calibration results/exploratory/energy_2026-11-14/calibration.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from memcore.energy_frontier import CAP_W, OUT

REGISTERED_2M = {"hybrid_128x4": (1.6548, 0.012), "tf_128x4": (2.2903, 0.05)}
LIVE = {"hybrid_128x4": "e3_hybrid_128x4_2M_s4", "tf_128x4": "e3_tf_128x4_2M_s4"}


def config_20w(cal: dict, arm: str) -> dict | None:
    cs = [c for c in cal["configs"] if c["arm"] == arm and c["inc_pkg_W"] <= CAP_W]
    return max(cs, key=lambda c: c["steps_per_s"] * c["tokens_per_step"]) if cs else None


def j_per_token(c: dict, which: str) -> float:
    vals = [r["J_per_step_pkg"] for r in c["rounds"]]
    v = {"max": max(vals), "min": min(vals), "median": c["J_per_step_pkg"]}[which]
    return v / c["tokens_per_step"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", required=True)
    a = ap.parse_args(argv)
    cal = json.loads(Path(a.calibration).read_text(encoding="utf-8"))
    build_J = cal["memory_build"]["inc_J"]
    c_h, c_t, c_m = (config_20w(cal, arm) for arm in ("hybrid_128x4", "tf_128x4", "memory_only"))
    res = {"registry_id": "PR-2026-11-14-02", "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "cap_W": CAP_W, "memory_build_J": build_J, "bars": {}}
    for name, c in (("hybrid_128x4", c_h), ("tf_128x4", c_t), ("memory_only", c_m)):
        res[f"config_{name}"] = None if c is None else {k: c[k] for k in ("threads", "inc_pkg_W", "steps_per_s",
                                                                          "J_per_step_pkg", "tokens_per_step")}
    if c_h and c_t:
        e_h = 2e6 * j_per_token(c_h, "max") + build_J
        e_t = 8e6 * j_per_token(c_t, "min")
        res["E1"] = {"E_memcore_2M_J": e_h, "E_tf_8M_J": e_t, "ratio": e_h / e_t}
        res["bars"]["E1"] = bool(e_h <= 0.5 * e_t)
    if c_m and c_t:
        e_m = 3e6 * j_per_token(c_m, "max") + build_J
        e_t = 8e6 * j_per_token(c_t, "min")
        res["E2"] = {"E_memory_only_J": e_m, "E_tf_8M_J": e_t, "ratio": e_m / e_t}
        res["bars"]["E2"] = bool(e_m <= 0.1 * e_t)
    e3 = {}
    for arm, name in LIVE.items():
        p = OUT / "live" / f"{name}.energy.json"
        c = c_h if arm == "hybrid_128x4" else c_t
        if not p.exists() or c is None:
            e3[arm] = {"present": False, "pass": False}
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        pred = r["tokens"] * j_per_token(c, "median")
        mean, band = REGISTERED_2M[arm]
        checks = {"power_le_20W": r["incremental_pkg_W"] <= CAP_W,
                  "energy_within_30pct": abs(r["incremental_pkg_J"] - pred) <= 0.3 * pred,
                  "bpc_in_band": abs(r["test_bpc"] - mean) <= band}
        e3[arm] = {"present": True, "threads": r["threads"], "measured_J": r["incremental_pkg_J"], "predicted_J": pred,
                   "incremental_W": r["incremental_pkg_W"], "test_bpc": r["test_bpc"], "band": [mean - band, mean + band],
                   "checks": checks, "pass": all(checks.values())}
    res["E3"] = e3
    res["bars"]["E3"] = all(v["pass"] for v in e3.values())
    res["all_pass"] = all(res["bars"].get(k) for k in ("E1", "E2", "E3"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "energy_verdict.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("bars", "all_pass")}, indent=1))
    for k in ("E1", "E2"):
        if k in res:
            print(k, {kk: (round(v, 1) if isinstance(v, float) else v) for kk, v in res[k].items()})
    print("E3", json.dumps(e3, indent=1))
    return res


if __name__ == "__main__":
    main()
