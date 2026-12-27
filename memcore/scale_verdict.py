"""Bars of PR-2026-11-29-01 (docs/preregistry/2026-11-29-memcore-scale-test.md).

Only the registered cell names (memcore.scale_jobs.ladder_cells) are read, each must have exactly the
seeds 1, 2, 3; anything else in runs/ is listed as unexpected and ignored.
Status order: SMOKE (manifest says smoke) > INCOMPLETE (any gate or bar cell missing) >
NOT-ESTABLISHED (gate G failed) > CLAIMED (S1, S2, S3 all pass) > FAIL (with the prefix that held).
G  small-core GPU means within fixed bands of PR-2026-11-13-01's registered means.
S1/S2/S3  MemCore@N beats Transformer@4N at the LARGE core for N = 2M, 8M, 32M: one-sided Welch
   t-test of mean(TF) > mean(MemCore) over seeds 1-3, Holm over the three bars at alpha 0.05.
   Each bar also reports the direction and a 95% CI of TF - MemCore, so "reversed" (TF better) and
   "not detected" (right direction, not significant at n = 3) can be told apart.

    python -m memcore.scale_verdict --out /content/drive/MyDrive/prizma_scale
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from memcore.scale_jobs import expected_names
from seq.stats import _welch, holm_correction, superiority_test, t_isf

M = 1_000_000
SEEDS = {1, 2, 3}
GATE = {  # (size, arm, tokens): (registered mean, band)
    ("S", "tf", 2 * M): (2.2903, 0.05), ("S", "tf", 8 * M): (1.9766, 0.04),
    ("S", "hybrid", 2 * M): (1.6548, 0.012), ("S", "hybrid", 8 * M): (1.6385, 0.012),
    ("memory", "memory", 3 * M): (1.6783, 0.005),
}
PR01_SINGLE_SEED_32M = {"tf": 1.8242, "hybrid": 1.6079}
S_BARS = [("S1", 2 * M, 8 * M), ("S2", 8 * M, 32 * M), ("S3", 32 * M, 128 * M)]


def budgets(size: str) -> list:
    return [2 * M, 8 * M, 32 * M] + ([128 * M] if size == "L" else [])


def key_of(name: str, r: dict) -> tuple:
    size = "memory" if r["arm"] == "memory" else name.split("_")[0]
    return size, r["arm"], int(round(r["tokens"] / M)) * M


def load(out: Path) -> tuple:
    names = expected_names()
    cells, runs, unexpected = defaultdict(dict), {}, []
    for p in sorted((out / "runs").glob("*.json")):
        if p.stem.startswith(("tune_", "X_")):
            continue
        if p.stem not in names:
            unexpected.append(p.name)
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("test_bpc") is None:
            unexpected.append(p.name + " (no test BPC)")
            continue
        cells[key_of(p.stem, r)][r["seed"]] = r["test_bpc"]
        runs[p.stem] = r
    return cells, runs, unexpected


def vals(cells, key) -> list:
    d = cells.get(key, {})
    return [d[s] for s in sorted(d)] if set(d) == SEEDS else []


def ci95(tf: list, mc: list) -> list:
    diff = float(np.mean(tf) - np.mean(mc))
    _, df, se = _welch(tf, mc)
    h = t_isf(0.025, df) * se if df > 0 else 0.0
    return [diff - h, diff + h]


def _cross(pts: list, target: float, n: int) -> dict:
    for (t0, b0), (t1, b1) in zip(pts, pts[1:]):
        if b0 >= target >= b1 and b0 != b1:
            lt = math.log2(t0) + (b0 - target) / (b0 - b1) * (math.log2(t1) - math.log2(t0))
            return {"value": 2 ** lt / n, "bound": "estimate"}
    if pts[-1][1] > target:
        return {"value": pts[-1][0] / n, "bound": "lower (Transformer never reached it)"}
    return {"value": pts[0][0] / n, "bound": "upper (Transformer already better at its smallest budget)"}


def multiplier(cells, size: str, n: int) -> dict:
    """Tokens the Transformer needs to match MemCore@n, divided by n (piecewise-linear in log2 tokens
    on the Transformer's mean curve); plus the range over seeds (seed s of TF against seed s of MemCore)."""
    mc = vals(cells, (size, "hybrid", n))
    curves = [(t, vals(cells, (size, "tf", t))) for t in budgets(size)]
    curves = [(t, v) for t, v in curves if v]
    if not mc or len(curves) < 2:
        return {"value": None}
    res = _cross([(t, float(np.mean(v))) for t, v in curves], float(np.mean(mc)), n)
    per_seed = [_cross([(t, v[i]) for t, v in curves], mc[i], n)["value"] for i in range(3)]
    res["per_seed"] = per_seed
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("SCALE_OUT", "results/memcore_scale_PR-2026-11-29-01"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8")) if (out / "manifest.json").exists() else {}
    cells, runs, unexpected = load(out)
    gate = {}
    for key, (mean, band) in GATE.items():
        v = vals(cells, key)
        gate["/".join(map(str, key))] = {"n": len(v), "mean": float(np.mean(v)) if v else None, "registered": mean,
                                         "band": band, "pass": bool(v) and bool(abs(np.mean(v) - mean) <= band)}
    gate_complete = all(g["n"] == 3 for g in gate.values())
    g_ok = gate_complete and all(g["pass"] for g in gate.values())
    bars, pv = [], []
    for name, n_mc, n_tf in S_BARS:
        mc, tf = vals(cells, ("L", "hybrid", n_mc)), vals(cells, ("L", "tf", n_tf))
        b = {"bar": name, "memcore_tokens": n_mc, "tf_tokens": n_tf, "memcore": mc, "tf": tf,
             "complete": bool(mc) and bool(tf)}
        if b["complete"]:
            t = superiority_test(tf, mc)                       # H1: mean(TF BPC) > mean(MemCore BPC)
            b.update({"tf_minus_memcore": t["delta"], "ci95": ci95(tf, mc), "p": t["p_value"],
                      "direction": "MemCore better" if t["delta"] > 0 else "Transformer better or equal"})
            pv.append(t["p_value"])
        bars.append(b)
    holm = iter(holm_correction(pv)) if pv else iter([])
    for b in bars:
        if b["complete"]:
            h = next(holm)
            b["p_holm"] = h["p_adj"]
            b["pass"] = bool(h["reject"] and b["tf_minus_memcore"] > 0)
            b["reading"] = ("pass" if b["pass"] else
                            "reversed" if b["tf_minus_memcore"] <= 0 else "right direction, not significant at n = 3")
        else:
            b["pass"] = None
    if manifest.get("smoke"):
        status = "SMOKE (not a result)"
    elif not gate_complete or any(b["pass"] is None for b in bars):
        status = "INCOMPLETE"
    elif not g_ok:
        status = "NOT-ESTABLISHED (GPU replication gate failed)"
    elif all(b["pass"] for b in bars):
        status = "CLAIMED"
    else:
        last = 0
        for i, b in enumerate(bars):
            if not b["pass"]:
                break
            last = i + 1
        status = "FAIL" + (f" (holds through {bars[last - 1]['bar']} only)" if last else "")
    gaps = {f"{s}/{n // M}M": float(np.mean(vals(cells, (s, "tf", n))) - np.mean(vals(cells, (s, "hybrid", n))))
            for s in ("S", "L") for n in budgets(s) if vals(cells, (s, "tf", n)) and vals(cells, (s, "hybrid", n))}
    mult = {f"{s}/{n // M}M": multiplier(cells, s, n) for s in ("S", "L") for n in budgets(s)}
    means = {"/".join(map(str, k)): {"seeds": sorted(v), "mean": float(np.mean(list(v.values()))),
                                     "sd": float(np.std(list(v.values()), ddof=1)) if len(v) > 1 else None}
             for k, v in sorted(cells.items())}
    tput = defaultdict(list)
    for name, r in runs.items():
        tput["/".join(map(str, key_of(name, r)))].append(r["tok_per_s"])
    sens = {}
    for p in sorted((out / "runs").glob("X_*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        sens[p.stem] = {"test_bpc": r.get("test_bpc"), "lr": r["config"]["lr"], "batch": r["config"]["batch"],
                        "tokens": r["tokens"]}
    small32 = {arm: {"gpu_mean": float(np.mean(vals(cells, ("S", arm, 32 * M)))) if vals(cells, ("S", arm, 32 * M)) else None,
                     "pr01_single_seed": v} for arm, v in PR01_SINGLE_SEED_32M.items()}
    tune = out / "tune_choice.json"
    res = {"registry_id": "PR-2026-11-29-01", "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "smoke": bool(manifest.get("smoke")), "gate": gate, "gate_pass": g_ok, "bars": bars, "claim_status": status,
           "unexpected_files_ignored": unexpected,
           "reported": {"equal_token_gap_tf_minus_memcore": gaps, "token_multiplier": mult, "cell_means": means,
                        "throughput_tok_per_s_mean": {k: float(np.mean(v)) for k, v in sorted(tput.items())},
                        "gpus": sorted({str(r.get("gpu")) for r in runs.values()}),
                        "small_core_32M_vs_PR01": small32, "sensitivity_cells": sens,
                        "tune_choice": json.loads(tune.read_text(encoding="utf-8")) if tune.exists() else None}}
    (out / "scale_verdict.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"claim_status": status, "gate_pass": g_ok,
                      "bars": [{k: b.get(k) for k in ("bar", "tf_minus_memcore", "ci95", "p_holm", "reading")} for b in bars],
                      "gaps": gaps, "multiplier": {k: v.get("value") for k, v in mult.items()},
                      "unexpected": unexpected}, indent=1))
    return res


if __name__ == "__main__":
    main()
