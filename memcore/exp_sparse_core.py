"""EXPLORATORY: "think only when needed" — how often can the neural core be skipped?

At each validation position the count memory alone gives a prediction (memory-only model) and MemCore
gives one (memory + core). Gate: if the memory's top probability >= tau, use the memory's prediction and
skip the core; otherwise use MemCore. Reports bits/char and the fraction of positions that needed the core.

This is an UPPER BOUND on savings: a Transformer core still needs context from skipped positions; an
architecture whose core can truly skip positions (recurrent, word-rate or event-driven) is not built here.

    python -m memcore.exp_sparse_core --hybrid hybrid_128x4_8M_s1 --chars 500000
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from memcore.data import N_TRAIN, load_text8
from memcore.evalckpt import load as load_ckpt
from memcore.gen_eval import CKPT
from memcore.train import LANE_DIR, eval_starts

LN2 = math.log(2.0)


@torch.no_grad()
def per_position(model, mem, x, lo, n_chars, T=256, batch=64):
    """log2-prob of the true target and the top probability, for every scored target (order of eval_starts)."""
    model.eval()
    S = T // 2
    starts = eval_starts(lo, n_chars, T)
    ar = np.arange(T, dtype=np.int64)
    lps, tops = [], []
    for i in range(0, len(starts), batch):
        tpos = starts[i:i + batch][:, None] + 1 + ar[None, :]
        idx = torch.from_numpy(x[tpos - 1].astype(np.int64))
        y = torch.from_numpy(x[tpos[:, T - S:]].astype(np.int64))
        counts = torch.from_numpy(mem.counts_at(x, tpos)) if mem is not None else None
        logits = model(idx, counts) if mem is not None else model(idx)
        lp = F.log_softmax(logits[:, T - S:, :].double(), -1)
        lps.append((lp.gather(-1, y.unsqueeze(-1)).squeeze(-1) / LN2).reshape(-1).numpy())
        tops.append(lp.exp().max(-1).values.reshape(-1).numpy())
    return np.concatenate(lps), np.concatenate(tops)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", default="hybrid_128x4_8M_s1")
    ap.add_argument("--memory", default="memory_only_s1")
    ap.add_argument("--chars", type=int, default=500_000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--offset", type=int, default=0, help="start this many characters into the validation split")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    x = load_text8()
    mm, mmem, _, _ = load_ckpt(str(CKPT / f"{a.memory}.pt"), x)
    hm, hmem, _, _ = load_ckpt(str(CKPT / f"{a.hybrid}.pt"), x)
    lp_m, top_m = per_position(mm, mmem, x, N_TRAIN + a.offset, a.chars)
    lp_h, _ = per_position(hm, hmem, x, N_TRAIN + a.offset, a.chars)
    rows = []
    for tau in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 1.01):
        use_mem = top_m >= tau
        bpc = float(-np.where(use_mem, lp_m, lp_h).mean())
        rows.append({"tau": tau, "core_used_share": float(1 - use_mem.mean()), "bpc": bpc})
    res = {"lane": "EXPLORATORY", "split": "validation", "offset": a.offset, "chars": int(len(lp_m)), "hybrid": a.hybrid,
           "memory": a.memory, "bpc_memory_only": float(-lp_m.mean()), "bpc_hybrid": float(-lp_h.mean()),
           "share_memory_at_least_as_good": float((lp_m >= lp_h).mean()), "gate": rows,
           "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out = LANE_DIR.parent / "energy_2026-11-14"
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_off{a.offset}" if a.offset else ""
    (out / f"sparse_core_{a.hybrid}{suffix}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"memory-only {res['bpc_memory_only']:.4f} | MemCore {res['bpc_hybrid']:.4f} | memory at least as good at "
          f"{res['share_memory_at_least_as_good']:.1%} of positions")
    for r in rows:
        print(f"tau {r['tau']:.2f}: core used at {r['core_used_share']:.1%} of positions -> {r['bpc']:.4f} bpc")


if __name__ == "__main__":
    main()
