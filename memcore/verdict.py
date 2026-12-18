"""Adjudicate the MemCore equal-gradient-token bar from the raw per-run JSONs (raw first, verdict second).

    python -m memcore.verdict --runs results/memcore_PR-2026-11-13-01/runs --out results/memcore_PR-2026-11-13-01

Bars (frozen in docs/preregistry/2026-11-13-memcore-equal-compute.md, section 4):
  B1  TF - HYBRID test BPC >= 0.20 at BOTH 2M and 8M (Welch one-sided, Holm over the two budgets, and
      the 95% CI lower bound > 0.20)
  B2  HYBRID at 2M beats TF at 8M (Welch one-sided, margin 0) -> compute multiplier > 4x (a lower bound)
  B3  MEMORY-ONLY - HYBRID(8M) >= 0.02 (Welch one-sided)
Statistics come from seq/stats.py (the repo's audited Welch / Holm implementation).

REVISION 2026-11-13 23:3x (before any verdict was computed; see the pre-registration ADDENDUM and
results/memcore_PR-2026-11-13-01/audits/): an independent audit found that the registered version of
this script could report a gated bar as PASS when one of its required cells was missing or had fewer
seeds than registered. This version makes the script conform to the frozen text:
  * a gated bar passes only if EVERY cell it needs has exactly the registered seeds;
  * only result files named in the frozen jobs.json are used; duplicates / unexpected files are
    listed and never pooled;
  * B2 gates exactly (HYBRID@2M, TF@8M); every other budget pair is descriptive;
  * the baseline lr-sensitivity comparison required by section 2 is written to the verdict.
No bar, margin, test or cell was changed.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from seq.stats import _welch, holm_correction, margin_superiority, t_isf


def load_runs(runs_dir: Path, expected: set | None) -> tuple:
    """Returns (runs, integrity). Only files whose stem is a registered cell name are used."""
    runs, unexpected, no_test = [], [], []
    for p in sorted(runs_dir.glob("*.json")):
        if expected is not None and p.stem not in expected:
            unexpected.append(p.name)                         # e.g. '<cell>.r1.json' from a re-run
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("test_bpc") is None:
            no_test.append(p.name)
            continue
        r["_file"] = p.name
        runs.append(r)
    missing = sorted(expected - {Path(r["_file"]).stem for r in runs}) if expected is not None else []
    return runs, {"unexpected_or_duplicate_files": unexpected, "files_without_test_bpc": no_test,
                  "missing_cells": missing, "jobs_json_used": expected is not None}


def welch_ci(base, cand, alpha=0.05):
    """CI of mean(base) - mean(cand) (positive = candidate better, lower BPC)."""
    base, cand = np.asarray(base, float), np.asarray(cand, float)
    diff = float(base.mean() - cand.mean())
    if len(base) < 2 or len(cand) < 2:
        return diff, None
    _, df, se = _welch(base, cand)
    if df <= 0:                                               # zero variance in both arms
        return diff, (diff, diff)
    h = t_isf(alpha / 2, df) * se
    return diff, (diff - h, diff + h)


def one_sided(cand, base, margin):
    """margin_superiority with a guard for the degenerate zero-variance case."""
    try:
        ms = margin_superiority(cand, base, margin)
        return {"p_raw": ms["p_value"], "t": ms["t"], "df": ms["df"], "significant": bool(ms["significant"])}
    except ZeroDivisionError:
        diff = float(np.mean(base) - np.mean(cand))
        return {"p_raw": 0.0 if diff > margin else 1.0, "t": None, "df": 0.0, "significant": bool(diff > margin),
                "degenerate_zero_variance": True}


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
    ap.add_argument("--hy_lr", type=float, default=1e-3, help="the registered hybrid lr")
    ap.add_argument("--batch", type=int, default=8, help="the registered batch of the neural arms")
    ap.add_argument("--bench", default=None, help="bench JSON for the interleaved step-time ratio")
    a = ap.parse_args(argv)
    budgets = [int(b) for b in a.budgets.split(",")]
    seeds = sorted(int(s) for s in a.seeds.split(","))
    d_core, l_core = (int(v) for v in a.core.split("x"))
    out = Path(a.out)
    jobs_file = out / "jobs.json"
    expected = {j["name"] for j in json.loads(jobs_file.read_text(encoding="utf-8"))} if jobs_file.exists() else None
    runs, integrity = load_runs(Path(a.runs), expected)

    cell = defaultdict(dict)                                   # (arm label, budget) -> {seed: run}
    duplicates = []
    for r in runs:
        c = r["config"]
        if r["arm"] == "memory":
            key = ("memory", 0)
        else:
            label = r["arm"]
            reg_lr = a.tf_lr if r["arm"] == "tf" else a.hy_lr
            if abs(c["lr"] - reg_lr) > 1e-12:
                label += f"-lr{c['lr']:g}"                     # lr sensitivity cell (reported only)
            if c["batch"] != a.batch:
                label += f"-b{c['batch']}"
            if (c["d"], c["layers"]) != (d_core, l_core):
                label += f"-{c['d']}x{c['layers']}"            # e.g. hybrid-64x2 (reported only)
            if c.get("emb_orders"):
                label += "+emb"                                # learned sparse memory (reported only)
            key = (label, c["tokens"])
        if r["seed"] in cell[key]:
            duplicates.append([cell[key][r["seed"]]["_file"], r["_file"]])
            continue                                           # never pool, never replace
        cell[key][r["seed"]] = r
    integrity["duplicate_cells"] = duplicates

    cell = dict(cell)                                          # no accidental empty cells from lookups

    def test(arm, b):
        c = cell.get((arm, b), {})
        return [c[s]["test_bpc"] for s in sorted(c)]

    def full(arm, b):
        """True iff the cell holds exactly the registered seeds."""
        return sorted(cell.get((arm, b), {})) == seeds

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

    verdict = {"registry_id": "PR-2026-11-13-01",
               "protocol": "docs/preregistry/2026-11-13-memcore-equal-compute.md",
               "computed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "table": table, "bars": {}, "params": vars(a), "integrity": integrity,
               "registered_seeds": seeds}
    lo, mid = budgets[0], budgets[1]

    # ---- B1: equal gradient-token gap; BOTH required budgets, each with the full registered seeds
    b1, pv, gated = {}, [], []
    for b in budgets:
        tf, hy = test("tf", b), test("hybrid", b)
        if not tf or not hy:
            continue
        diff, ci = welch_ci(tf, hy)
        e = {"tf": tf, "hybrid": hy, "delta_tf_minus_hybrid": diff, "ci95": ci, "margin": a.b1_margin,
             "required": b in (lo, mid), "complete": full("tf", b) and full("hybrid", b)}
        if e["required"] and e["complete"]:
            e.update(one_sided(hy, tf, a.b1_margin))
            pv.append(e["p_raw"])
            gated.append(b)
        elif not e["required"]:
            e["descriptive_only"] = True
            e["pass_descriptive"] = bool(diff >= a.b1_margin)
        b1[str(b)] = e
    for b, h in zip(gated, holm_correction(pv) if pv else []):
        e = b1[str(b)]
        e["p_holm"] = h["p_adj"]
        e["pass"] = bool(h["reject"] and e["ci95"] is not None and e["ci95"][0] > a.b1_margin)
    b1_missing = [b for b in (lo, mid) if b not in gated]
    verdict["bars"]["B1"] = b1
    verdict["bars"]["B1_incomplete_budgets"] = b1_missing
    verdict["bars"]["B1_pass"] = (not b1_missing) and all(b1[str(b)]["pass"] for b in (lo, mid))

    # ---- B2: gated = exactly (HYBRID at the smallest budget, TF at the next one); the rest descriptive
    b2 = {}
    hy_lo = test("hybrid", lo)
    for b in budgets[1:]:
        tf = test("tf", b)
        if not tf or not hy_lo:
            continue
        diff, ci = welch_ci(tf, hy_lo)
        e = {"tf_budget": b, "hybrid_budget": lo, "token_multiplier": b / lo, "tf": tf, "hybrid": hy_lo,
             "delta_tf_minus_hybrid": diff, "ci95": ci, "gated": b == mid}
        if b == mid:
            e["complete"] = full("tf", b) and full("hybrid", lo)
            if e["complete"]:
                st = one_sided(hy_lo, tf, 0.0)
                e.update(st)
                e["pass"] = bool(st["significant"] and diff > 0)
        else:
            e.update({"descriptive_only": True, "pass_descriptive": bool(diff > 0)})
        b2[str(b)] = e
    verdict["bars"]["B2"] = b2
    verdict["bars"]["B2_pass"] = bool(b2.get(str(mid), {}).get("pass", False))
    ext = {}                                                   # descriptive: the hybrid at an even smaller budget
    for hb in sorted({b for (lab, b) in cell if lab == "hybrid" and b < lo}):
        hy_x = test("hybrid", hb)
        for b in budgets:
            tf = test("tf", b)
            if tf and hy_x:
                ext[f"hybrid@{hb} vs tf@{b}"] = {"token_multiplier": b / hb, "tf_mean": float(np.mean(tf)),
                                                "hybrid_mean": float(np.mean(hy_x)), "n_tf": len(tf),
                                                "n_hybrid": len(hy_x),
                                                "hybrid_better": bool(np.mean(hy_x) < np.mean(tf))}
    verdict["bars"]["B2_descriptive_extensions"] = ext

    # ---- B3: the neural core adds value over memory-only
    mem, hy_mid = test("memory", 0), test("hybrid", mid)
    if mem and hy_mid:
        diff, ci = welch_ci(mem, hy_mid)
        e = {"memory": mem, "hybrid": hy_mid, "hybrid_budget": mid, "delta_memory_minus_hybrid": diff,
             "ci95": ci, "margin": a.b3_margin, "complete": full("memory", 0) and full("hybrid", mid)}
        if e["complete"]:
            st = one_sided(hy_mid, mem, a.b3_margin)
            e.update(st)
            e["pass"] = bool(st["significant"])
        verdict["bars"]["B3"] = e
    verdict["bars"]["B3_pass"] = bool(verdict["bars"].get("B3", {}).get("pass", False))

    # ---- section 2: baseline lr-sensitivity cell (reported next to B1/B2, not gated)
    sens = {}
    for (lab, b), by_seed in cell.items():
        if lab.startswith("tf-lr") and "+" not in lab and "x" not in lab.split("-lr")[1]:
            tf_main = test("tf", b)
            if tf_main:
                s_mean = float(np.mean([r["test_bpc"] for r in by_seed.values()]))
                hy_b = test("hybrid", b)
                sens[f"{lab}@{b}"] = {
                    "sensitivity_test_bpc": s_mean, "n": len(by_seed), "tf_registered_mean": float(np.mean(tf_main)),
                    "sensitivity_beats_registered_baseline": bool(s_mean < np.mean(tf_main)),
                    "gap_to_hybrid_same_budget": (s_mean - float(np.mean(hy_b))) if hy_b else None,
                    "gap_to_hybrid_smallest_budget": (s_mean - float(np.mean(hy_lo))) if hy_lo else None}
    verdict["baseline_lr_sensitivity"] = sens

    # ---- wall-clock accounting (descriptive): build + train seconds, and the interleaved step ratio
    acct = {}
    row = {(t["arm"], t["budget_tokens"]): t for t in table}
    for b in sorted({bb for (lab, bb) in cell if lab == "hybrid"}):
        h = row[("hybrid", b)]
        acct[str(b)] = {"hybrid_total_s": h["train_seconds_mean"] + (h["memory_build_seconds"] or 0.0),
                        "hybrid_train_s": h["train_seconds_mean"], "memory_build_s": h["memory_build_seconds"],
                        "tf_train_s": row[("tf", b)]["train_seconds_mean"] if ("tf", b) in row else None,
                        "note": "train-loop seconds measured while 5+ jobs shared the CPU; see bench for clean ratios"}
    verdict["compute_accounting"] = acct
    if a.bench and Path(a.bench).exists():
        bj = json.loads(Path(a.bench).read_text(encoding="utf-8"))
        verdict["bench"] = {k: bj[k] for k in ("train_ms_per_step", "train_tok_per_s", "train_step_ratio_hybrid_over_tf",
                                               "hybrid_mem_lookup_ms", "hybrid_mem_lookup_share", "eval_tok_per_s",
                                               "eval_ratio_hybrid_over_tf") if k in bj}
    clean = not (integrity["unexpected_or_duplicate_files"] or integrity["duplicate_cells"])
    verdict["complete"] = bool(expected is not None and not integrity["missing_cells"])
    verdict["all_gated_bars_pass"] = bool(verdict["bars"]["B1_pass"] and verdict["bars"]["B2_pass"]
                                          and verdict["bars"]["B3_pass"])
    verdict["integrity_clean"] = clean
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")

    print(f"{'arm':14s} {'tokens':>10s} {'n':>2s} {'test BPC':>9s} {'sd':>7s} {'val':>7s} {'train s':>8s} {'tok/s':>7s}")
    for t in table:
        sd = "" if t["test_bpc_sd"] is None else f"{t['test_bpc_sd']:.4f}"
        print(f"{t['arm']:14s} {t['budget_tokens']:>10d} {t['n']:>2d} {t['test_bpc_mean']:>9.4f} {sd:>7s} "
              f"{t['val_bpc_mean']:>7.4f} {t['train_seconds_mean']:>8.0f} {t['tok_per_s_mean']:>7.0f}")
    for k in ("B1_pass", "B2_pass", "B3_pass"):
        print(k, verdict["bars"].get(k))
    print("missing cells:", integrity["missing_cells"])
    print("unexpected/duplicate files:", integrity["unexpected_or_duplicate_files"], integrity["duplicate_cells"])
    print("ALL GATED BARS PASS:", verdict["all_gated_bars_pass"], "| complete:", verdict["complete"])
    return verdict


if __name__ == "__main__":
    main()
