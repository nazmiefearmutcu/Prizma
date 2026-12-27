"""Adjudicate the MemCore equal-compute bar from the raw per-run JSONs (raw first, verdict second).

    python -m memcore.verdict --runs results/memcore_PR-2026-11-13-01/runs --out results/memcore_PR-2026-11-13-01

Bars (frozen in docs/preregistry/2026-11-13-memcore-equal-compute.md):
  B1  equal gradient-token budget: TF - HYBRID test BPC >= margin (Welch one-sided, Holm over budgets)
  B2  compute multiplier: HYBRID at the smallest budget beats TF at the next budget(s)
  B3  the core adds value: MEMORY-ONLY - HYBRID(mid budget) >= margin
Statistics come from seq/stats.py (the repo's audited Welch / Holm implementation).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from seq.stats import _welch, holm_correction, margin_superiority, t_isf


def load_runs(runs_dir: Path) -> list:
    out = []
    for p in sorted(runs_dir.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("test_bpc") is None:
            continue
        r["_file"] = p.name
        out.append(r)
    return out


def welch_ci(base, cand, alpha=0.05):
    """CI of mean(base) - mean(cand) (positive = candidate better, lower BPC)."""
    base, cand = np.asarray(base, float), np.asarray(cand, float)
    diff = float(base.mean() - cand.mean())
    if len(base) < 2 or len(cand) < 2:
        return diff, None
    _, df, se = _welch(base, cand)
    h = t_isf(alpha / 2, df) * se
    return diff, (diff - h, diff + h)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budgets", default="2000000,8000000,32000000")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--b1_margin", type=float, default=0.20)
    ap.add_argument("--b3_margin", type=float, default=0.02)
    ap.add_argument("--core", default="128x4")
    ap.add_argument("--tf_lr", type=float, default=2e-3, help="the registered baseline lr")
    ap.add_argument("--bench", default=None, help="bench JSON for the interleaved step-time ratio")
    a = ap.parse_args(argv)
    budgets = [int(b) for b in a.budgets.split(",")]
    seeds = {int(s) for s in a.seeds.split(",")}
    d_core, l_core = (int(v) for v in a.core.split("x"))
    runs = load_runs(Path(a.runs))

    cell = defaultdict(dict)                                   # (arm label, budget) -> {seed: run}
    for r in runs:
        c = r["config"]
        if r["seed"] not in seeds:
            continue
        if r["arm"] == "memory":
            cell[("memory", 0)][r["seed"]] = r
            continue
        label = r["arm"]
        if r["arm"] == "tf" and abs(c["lr"] - a.tf_lr) > 1e-12:
            label += f"-lr{c['lr']:g}"                         # baseline lr sensitivity cell (reported only)
        if (c["d"], c["layers"]) != (d_core, l_core):
            label += f"-{c['d']}x{c['layers']}"                # e.g. hybrid-64x2 (reported, not gated)
        if c.get("emb_orders"):
            label += "+emb"                                    # learned sparse memory (reported, not gated)
        cell[(label, c["tokens"])][r["seed"]] = r

    def test(arm, b):
        return [cell[(arm, b)][s]["test_bpc"] for s in sorted(cell[(arm, b)])]

    table = []
    for (arm, b), by_seed in sorted(cell.items()):
        xs = [by_seed[s]["test_bpc"] for s in sorted(by_seed)]
        vs = [by_seed[s]["val_bpc"] for s in sorted(by_seed)]
        r0 = by_seed[sorted(by_seed)[0]]
        table.append({
            "arm": arm, "budget_tokens": b, "seeds": sorted(by_seed), "n": len(xs),
            "test_bpc_mean": float(np.mean(xs)), "test_bpc_sd": float(np.std(xs, ddof=1)) if len(xs) > 1 else None,
            "test_bpc": xs, "val_bpc_mean": float(np.mean(vs)),
            "train_seconds_mean": float(np.mean([by_seed[s]["train_seconds"] for s in by_seed])),
            "cpu_seconds_mean": float(np.mean([by_seed[s]["cpu_seconds"] for s in by_seed])),
            "tok_per_s_mean": float(np.mean([by_seed[s]["tok_per_s"] for s in by_seed])),
            "n_params": r0["n_params"],
            "memory_build_seconds": (r0.get("memory") or {}).get("build_seconds"),
            "memory_ram_mb": ((r0.get("memory") or {}).get("ram_bytes") or 0) / 2**20 or None,
            "files": [by_seed[s]["_file"] for s in sorted(by_seed)],
        })

    verdict = {"table": table, "bars": {}, "params": vars(a)}

    # ---- B1: equal gradient-token gap, budgets with n >= 2 in both arms -> Welch + Holm
    b1, pv, keys = {}, [], []
    for b in budgets:
        tf, hy = test("tf", b), test("hybrid", b)
        if not tf or not hy:
            continue
        diff, ci = welch_ci(tf, hy)
        e = {"tf": tf, "hybrid": hy, "delta_tf_minus_hybrid": diff, "ci95": ci, "margin": a.b1_margin}
        if len(tf) >= 2 and len(hy) >= 2:
            ms = margin_superiority(hy, tf, a.b1_margin)
            e.update({"p_raw": ms["p_value"], "t": ms["t"], "df": ms["df"]})
            pv.append(ms["p_value"])
            keys.append(b)
        else:
            e["descriptive_only"] = True
            e["pass_descriptive"] = bool(diff >= a.b1_margin)
        b1[str(b)] = e
    for b, h in zip(keys, holm_correction(pv) if pv else []):
        e = b1[str(b)]
        e["p_holm"] = h["p_adj"]
        e["pass"] = bool(h["reject"] and e["ci95"][0] > a.b1_margin)
    verdict["bars"]["B1"] = b1
    verdict["bars"]["B1_pass"] = bool(keys) and all(b1[str(b)]["pass"] for b in keys)

    # ---- B2: compute multiplier (hybrid at the smallest budget vs TF at larger budgets)
    b2 = {}
    lo = budgets[0]
    hy_lo = test("hybrid", lo)
    for b in budgets[1:]:
        tf = test("tf", b)
        if not tf or not hy_lo:
            continue
        diff, ci = welch_ci(tf, hy_lo)
        e = {"tf_budget": b, "hybrid_budget": lo, "token_multiplier": b / lo, "tf": tf, "hybrid": hy_lo,
             "delta_tf_minus_hybrid": diff, "ci95": ci}
        if len(tf) >= 2 and len(hy_lo) >= 2:
            ms = margin_superiority(hy_lo, tf, 0.0)
            e.update({"p_raw": ms["p_value"], "pass": bool(ms["significant"] and diff > 0)})
        else:
            e.update({"descriptive_only": True, "pass_descriptive": bool(diff > 0)})
        b2[str(b)] = e
    verdict["bars"]["B2"] = b2
    powered = [e for e in b2.values() if "pass" in e]
    verdict["bars"]["B2_pass"] = bool(powered) and all(e["pass"] for e in powered)
    # descriptive only: the hybrid at an even smaller budget vs the baseline's largest budget
    ext = {}
    for hb in sorted({b for (lab, b) in cell if lab == "hybrid" and b < lo}):
        hy_x = test("hybrid", hb)
        for b in budgets:
            tf = test("tf", b)
            if tf and hy_x:
                ext[f"hybrid@{hb} vs tf@{b}"] = {"token_multiplier": b / hb, "tf_mean": float(np.mean(tf)),
                                                "hybrid_mean": float(np.mean(hy_x)),
                                                "hybrid_better": bool(np.mean(hy_x) < np.mean(tf))}
    verdict["bars"]["B2_descriptive_extensions"] = ext

    # ---- B3: the neural core adds value over memory-only
    mid = budgets[1] if len(budgets) > 1 else budgets[0]
    mem, hy_mid = test("memory", 0), test("hybrid", mid)
    if mem and hy_mid:
        diff, ci = welch_ci(mem, hy_mid)
        e = {"memory": mem, "hybrid": hy_mid, "hybrid_budget": mid, "delta_memory_minus_hybrid": diff,
             "ci95": ci, "margin": a.b3_margin}
        if len(mem) >= 2 and len(hy_mid) >= 2:
            ms = margin_superiority(hy_mid, mem, a.b3_margin)
            e.update({"p_raw": ms["p_value"], "pass": bool(ms["significant"])})
        verdict["bars"]["B3"] = e
        verdict["bars"]["B3_pass"] = bool(e.get("pass", False))

    # ---- wall-clock accounting (descriptive): build + train seconds, and the interleaved step ratio
    acct = {}
    row = {(t["arm"], t["budget_tokens"]): t for t in table}
    for b in budgets:
        if ("hybrid", b) in row:
            h = row[("hybrid", b)]
            acct[str(b)] = {"hybrid_total_s": h["train_seconds_mean"] + (h["memory_build_seconds"] or 0.0),
                            "hybrid_train_s": h["train_seconds_mean"], "memory_build_s": h["memory_build_seconds"],
                            "tf_train_s": row[("tf", b)]["train_seconds_mean"] if ("tf", b) in row else None}
    verdict["compute_accounting"] = acct
    if a.bench and Path(a.bench).exists():
        bj = json.loads(Path(a.bench).read_text(encoding="utf-8"))
        verdict["bench"] = {k: bj[k] for k in ("train_ms_per_step", "train_step_ratio_hybrid_over_tf",
                                               "hybrid_mem_lookup_share", "eval_tok_per_s",
                                               "eval_ratio_hybrid_over_tf") if k in bj}
    verdict["all_gated_bars_pass"] = bool(verdict["bars"].get("B1_pass") and verdict["bars"].get("B2_pass")
                                          and verdict["bars"].get("B3_pass"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")

    print(f"{'arm':8s} {'tokens':>10s} {'n':>2s} {'test BPC':>9s} {'sd':>7s} {'val':>7s} {'train s':>8s} {'tok/s':>7s}")
    for t in table:
        sd = "" if t["test_bpc_sd"] is None else f"{t['test_bpc_sd']:.4f}"
        print(f"{t['arm']:8s} {t['budget_tokens']:>10d} {t['n']:>2d} {t['test_bpc_mean']:>9.4f} {sd:>7s} "
              f"{t['val_bpc_mean']:>7.4f} {t['train_seconds_mean']:>8.0f} {t['tok_per_s_mean']:>7.0f}")
    for k in ("B1_pass", "B2_pass", "B3_pass"):
        print(k, verdict["bars"].get(k))
    print("ALL GATED BARS PASS:", verdict["all_gated_bars_pass"])
    return verdict


if __name__ == "__main__":
    main()
