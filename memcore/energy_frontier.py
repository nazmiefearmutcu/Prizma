"""Quality versus TRAINING ENERGY under a 20 W cap (PR-2026-11-14-02).

Inputs: the energy calibration (memcore/energy_bench.py output) and the registered cells of
PR-2026-11-13-01 (quality depends on training tokens, not on how many cores ran them).

For every arm the "20 W configuration" is the thread count with the highest throughput whose
incremental package power (median over rounds) is <= 20 W. Training energy of a registered cell:
    E = tokens x J_per_token(arm, 20 W config)  [+ the memory's counting energy for memory arms]

    python -m memcore.energy_frontier --calibration results/exploratory/energy_2026-11-14/calibration.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "results" / "memcore_PR-2026-11-13-01" / "runs"
OUT = REPO / "results" / "memcore_energy_PR-2026-11-14-02"
CAP_W = 20.0


def arm_of(r: dict) -> str | None:
    c = r["config"]
    if r["arm"] == "memory":
        return "memory_only"
    if c.get("emb_orders") or c["batch"] != 8:
        return None
    if r["arm"] == "tf" and abs(c["lr"] - 2e-3) > 1e-12:
        return None
    return f"{r['arm']}_{c['d']}x{c['layers']}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", default=str(OUT / "frontier.json"))
    a = ap.parse_args(argv)
    cal = json.loads(Path(a.calibration).read_text(encoding="utf-8"))
    by_arm = defaultdict(list)
    for c in cal["configs"]:
        by_arm[c["arm"]].append(c)
    cfg20 = {}
    for arm, cs in by_arm.items():
        ok = [c for c in cs if c["inc_pkg_W"] <= CAP_W]
        if ok:
            best = max(ok, key=lambda c: c["steps_per_s"] * c["tokens_per_step"])
            cfg20[arm] = {"threads": best["threads"], "inc_pkg_W": best["inc_pkg_W"],
                          "J_per_token": best["J_per_step_pkg"] / best["tokens_per_step"],
                          "tokens_per_s": best["steps_per_s"] * best["tokens_per_step"]}
    build_J = cal.get("memory_build", {}).get("inc_J")

    cells = defaultdict(list)
    for p in sorted(RUNS.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        arm = arm_of(r)
        if arm is None or r.get("test_bpc") is None:
            continue
        cells[(arm, r["tokens"])].append(r["test_bpc"])
    rows = []
    for (arm, tokens), bpcs in sorted(cells.items()):
        if arm not in cfg20:
            continue
        f = cfg20[arm]
        train_J = tokens * f["J_per_token"]
        mem_J = 0.0 if arm.startswith("tf") else (build_J or 0.0)          # memory arms pay the counting pass
        rows.append({"arm": arm, "tokens": tokens, "n_seeds": len(bpcs), "test_bpc_mean": float(np.mean(bpcs)),
                     "test_bpc": bpcs, "threads_at_20W": f["threads"], "inc_pkg_W": f["inc_pkg_W"],
                     "train_J": train_J, "memory_build_J": mem_J, "total_J": train_J + mem_J,
                     "hours_at_20W_config": tokens / f["tokens_per_s"] / 3600,
                     "brain_seconds_equiv": (train_J + mem_J) / 20.0})
    rows.sort(key=lambda r: r["total_J"])
    res = {"cap_W": CAP_W, "config_at_20W": cfg20, "memory_build_J": build_J, "cells": rows,
           "calibration": a.calibration}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{'arm':14s} {'tokens':>9s} {'n':>2s} {'BPC':>7s} {'thr':>3s} {'+W':>5s} {'energy kJ':>10s} {'h@20W':>6s}")
    for r in rows:
        print(f"{r['arm']:14s} {r['tokens'] / 1e6:8.1f}M {r['n_seeds']:2d} {r['test_bpc_mean']:7.4f} {r['threads_at_20W']:3d} "
              f"{r['inc_pkg_W']:5.1f} {r['total_J'] / 1e3:10.2f} {r['hours_at_20W_config']:6.2f}")
    return res


if __name__ == "__main__":
    main()
