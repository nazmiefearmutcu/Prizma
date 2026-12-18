"""Bars of PR-2026-11-14-03 (docs/preregistry/2026-11-14-memcore-energy-20w-fastport.md).

Operating point of every arm: among its calibrated thread counts whose median incremental package
power is <= 20 W, the lowest median energy per training token; every configuration within 5% of that
lowest value counts as tied, and among tied ones the highest throughput is chosen.
Calibration bars (E1, E2) use the least favourable calibration round for the memory arms and the most
favourable for the Transformer, plus the memory's counting pass for the memory arms, as in
PR-2026-11-14-02. Live bars (E1-live, E2-live) recompute the same ratios from the E3 runs' measured
training-phase energy per token. Status per claim: FAIL if any of its energy bars fails;
otherwise NOT-ESTABLISHED if any of its E3 checks fails or a live run is missing; otherwise CLAIMED.

    python -m memcore.energy_verdict_v3 --calibration results/exploratory/energy_2026-11-14/calibration_v3.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "memcore_energy_PR-2026-11-14-03"
CAP_W = 20.0
TIE = 0.05
# registered test-BPC means of PR-2026-11-13-01 and the E3 bands
REGISTERED = {"hybrid_128x4": (1.6548, 0.012), "tf_128x4": (2.2903, 0.05), "memory_only": (1.6783, 0.005)}
LIVE = {"hybrid_128x4": "e3_hybrid_128x4_2M_s5", "tf_128x4": "e3_tf_128x4_2M_s5", "memory_only": "e3_memory_only_3M_s5"}
PORT = {"hybrid_128x4": "FastSmoother", "memory_only": "Smoother", "tf_128x4": None}
N_TF, N_MEMCORE, N_MEMORY = 8e6, 2e6, 3e6


def jpt(c: dict, which: str) -> float:
    vals = [r["J_per_step_pkg"] for r in c["rounds"]]
    v = {"max": max(vals), "min": min(vals), "median": c["J_per_step_pkg"]}[which]
    return v / c["tokens_per_step"]


def thr(c: dict) -> float:
    return c["steps_per_s"] * c["tokens_per_step"]


def pick(cal: dict, arm: str, rule: str = "min_energy", threads: int | None = None) -> dict | None:
    cs = [c for c in cal["configs"] if c["arm"] == arm]
    if rule == "equal_threads":
        cs = [c for c in cs if c["threads"] == threads]
        return cs[0] if cs else None
    cs = [c for c in cs if c["inc_pkg_W"] <= CAP_W]
    if not cs:
        return None
    if rule == "fastest":
        return max(cs, key=thr)
    best = min(jpt(c, "median") for c in cs)
    tied = [c for c in cs if jpt(c, "median") <= (1 + TIE) * best]
    return max(tied, key=thr)


def bars(cal: dict, rule: str, threads: int | None = None) -> dict:
    build_J = cal["memory_build"]["inc_J"]
    cs = {a: pick(cal, a, rule, threads) for a in ("hybrid_128x4", "tf_128x4", "memory_only")}
    r = {"rule": rule, "threads": {a: (c["threads"] if c else None) for a, c in cs.items()},
         "median_J_per_Mtoken": {a: (jpt(c, "median") * 1e6 if c else None) for a, c in cs.items()},
         "inc_W": {a: (c["inc_pkg_W"] if c else None) for a, c in cs.items()},
         "any_over_20W": any(c is not None and c["inc_pkg_W"] > CAP_W for c in cs.values())}
    c_h, c_t, c_m = cs["hybrid_128x4"], cs["tf_128x4"], cs["memory_only"]
    if c_t:
        e_t = N_TF * jpt(c_t, "min")
        r["E_tf_8M_J"] = e_t
        if c_h:
            e_h = N_MEMCORE * jpt(c_h, "max") + build_J
            r["E1"] = {"E_memcore_2M_J": e_h, "ratio": e_h / e_t, "pass": e_h <= 0.5 * e_t}
        if c_m:
            e_m = N_MEMORY * jpt(c_m, "max") + build_J
            r["E2"] = {"E_memory_only_J": e_m, "ratio": e_m / e_t, "pass": e_m <= 0.1 * e_t}
    return r


def e3(cal: dict) -> dict:
    out = {}
    for arm, name in LIVE.items():
        c = pick(cal, arm, "min_energy")
        p = OUT / "live" / f"{name}.energy.json"
        if c is None or not p.exists():
            out[arm] = {"present": False, "pass": False}
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        fq = OUT / "live" / f"{name}.freq.json"
        ports = json.loads(fq.read_text(encoding="utf-8")).get("built", []) if fq.exists() else []
        pred = r["tokens"] * jpt(c, "median")
        mean, band = REGISTERED[arm]
        checks = {"threads_match_rule": r["threads"] == c["threads"],
                  "port_as_registered": PORT[arm] is None or (len(ports) >= 1 and all(b["port"] == PORT[arm] for b in ports)),
                  "power_le_20W": r["incremental_pkg_W"] <= CAP_W,
                  "energy_within_30pct": abs(r["incremental_pkg_J"] - pred) <= 0.3 * pred,
                  "bpc_in_band": abs(r["test_bpc"] - mean) <= band}
        out[arm] = {"present": True, "threads": r["threads"], "tokens": r["tokens"], "measured_J": r["incremental_pkg_J"],
                    "predicted_J": pred, "incremental_W": r["incremental_pkg_W"], "test_bpc": r["test_bpc"],
                    "band": [mean - band, mean + band], "built": ports,
                    "whole_run_incremental_J": r.get("whole_run_incremental_J"), "checks": checks,
                    "pass": all(checks.values())}
    return out


def live_bars(live: dict, build_J: float) -> dict:
    t, h, m = live["tf_128x4"], live["hybrid_128x4"], live["memory_only"]
    if not t["present"]:
        return {}
    e_t = N_TF * t["measured_J"] / t["tokens"]
    r = {"E_tf_8M_J_live": e_t}
    if h["present"]:
        e_h = N_MEMCORE * h["measured_J"] / h["tokens"] + build_J
        r["E1_live"] = {"E_memcore_2M_J_live": e_h, "ratio": e_h / e_t, "pass": e_h <= 0.5 * e_t}
    if m["present"]:
        e_m = N_MEMORY * m["measured_J"] / m["tokens"] + build_J
        r["E2_live"] = {"E_memory_only_J_live": e_m, "ratio": e_m / e_t, "pass": e_m <= 0.1 * e_t}
    return r


def status(bar_ok: list, e3_ok: list) -> str:
    if any(b is False for b in bar_ok):
        return "FAIL"
    if any(b is None for b in bar_ok) or not all(e3_ok):
        return "NOT-ESTABLISHED"
    return "CLAIMED"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", required=True)
    a = ap.parse_args(argv)
    cal = json.loads(Path(a.calibration).read_text(encoding="utf-8"))
    build_J = cal["memory_build"]["inc_J"]
    primary = bars(cal, "min_energy")
    live = e3(cal)
    lb = live_bars(live, build_J)
    g = lambda d, k: (d.get(k) or {}).get("pass")                  # noqa: E731  (None when not computable)
    claims = {
        "claim1_memcore_half_energy": status([g(primary, "E1"), g(lb, "E1_live")],
                                             [live["hybrid_128x4"]["pass"], live["tf_128x4"]["pass"]]),
        "claim2_memory_tenth_energy": status([g(primary, "E2"), g(lb, "E2_live")],
                                             [live["memory_only"]["pass"], live["tf_128x4"]["pass"]]),
    }
    reported = {"fastest_rule": bars(cal, "fastest")}
    for t in (1, 2, 4, 8):
        reported[f"all_at_{t}_threads"] = bars(cal, "equal_threads", t)
    res = {"registry_id": "PR-2026-11-14-03", "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "cap_W": CAP_W,
           "tie_margin": TIE, "memory_build_J": build_J, "primary_min_energy_rule": primary, "E3": live,
           "live_bars": lb, "claims": claims, "reported_not_gated": reported}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "energy_verdict.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"claims": claims, "primary": primary, "live_bars": lb}, indent=1))
    for arm, v in live.items():
        print(arm, json.dumps(v))
    for k, v in reported.items():
        print(k, v["threads"], {b: round(v[b]["ratio"], 3) for b in ("E1", "E2") if b in v}, "over20W" if v["any_over_20W"] else "")
    return res


if __name__ == "__main__":
    main()
