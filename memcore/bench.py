"""Interleaved A/B step-time benchmark (train step and eval forward) for the tf and hybrid arms.

This machine is a shared box with ~2x timing noise, so single runs are meaningless: the two arms are
alternated in short blocks and medians are reported.

    python -m memcore.bench --d 128 --layers 4 --rounds 6 --steps 12 --threads 8
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from memcore.data import N_TRAIN, V_TEXT8, load_text8
from memcore.model import MemCoreLM, TFConfig
from memcore.train import LANE_DIR, get_memory, parse_orders


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--T", type=int, default=256)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--eval_batch", type=int, default=128)
    p.add_argument("--orders", default="1-8")
    p.add_argument("--bits", type=int, default=22)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--name", default=None)
    p.add_argument("--out_dir", default=str(LANE_DIR / "bench"))
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    x = load_text8()
    mem = get_memory(x, parse_orders(a.orders), a.bits)
    cfg = TFConfig(vocab=V_TEXT8, d_model=a.d, n_layers=a.layers, n_heads=a.heads, max_len=a.T, rope=True)
    arms = {"tf": MemCoreLM(cfg, K=0), "hybrid": MemCoreLM(cfg, K=mem.K)}
    opts = {k: torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.95)) for k, m in arms.items()}
    rng = np.random.default_rng(0)
    ar = np.arange(a.T, dtype=np.int64)

    def train_step(arm):
        model, opt = arms[arm], opts[arm]
        t0 = time.perf_counter()
        pos0 = rng.integers(0, N_TRAIN - a.T - 1, size=a.batch)
        tpos = pos0[:, None] + 1 + ar[None, :]
        idx = torch.from_numpy(x[tpos - 1].astype(np.int64))
        y = torch.from_numpy(x[tpos].astype(np.int64))
        t_mem = 0.0
        if arm == "hybrid":
            tm = time.perf_counter()
            counts = torch.from_numpy(mem.counts_at(x, tpos, loo=True))
            t_mem = time.perf_counter() - tm
            logits = model(idx, counts)
        else:
            logits = model(idx)
        loss = F.cross_entropy(logits.view(-1, V_TEXT8), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return time.perf_counter() - t0, t_mem

    @torch.no_grad()
    def eval_step(arm):
        model = arms[arm]
        t0 = time.perf_counter()
        pos0 = rng.integers(N_TRAIN, N_TRAIN + 4_000_000, size=a.eval_batch)
        tpos = pos0[:, None] + 1 + ar[None, :]
        idx = torch.from_numpy(x[tpos - 1].astype(np.int64))
        if arm == "hybrid":
            model(idx, torch.from_numpy(mem.counts_at(x, tpos, loo=False)))
        else:
            model(idx)
        return time.perf_counter() - t0

    for arm in arms:                                    # warm-up (page cache, allocator, threads)
        for _ in range(3):
            train_step(arm)
        eval_step(arm)
    tr = {k: [] for k in arms}
    tm = []
    ev = {k: [] for k in arms}
    for r in range(a.rounds):
        order = ["tf", "hybrid"] if r % 2 == 0 else ["hybrid", "tf"]
        for arm in order:
            for _ in range(a.steps):
                dt, dm = train_step(arm)
                tr[arm].append(dt)
                if arm == "hybrid":
                    tm.append(dm)
        for arm in order:
            for _ in range(3):
                ev[arm].append(eval_step(arm))
    ntok, etok = a.batch * a.T, a.eval_batch * a.T
    med = {k: statistics.median(v) for k, v in tr.items()}
    emed = {k: statistics.median(v) for k, v in ev.items()}
    out = {
        "config": vars(a), "torch": torch.__version__,
        "train_ms_per_step": {k: 1e3 * v for k, v in med.items()},
        "train_tok_per_s": {k: ntok / v for k, v in med.items()},
        "train_step_ratio_hybrid_over_tf": med["hybrid"] / med["tf"],
        "hybrid_mem_lookup_ms": 1e3 * statistics.median(tm),
        "hybrid_mem_lookup_share": statistics.median(tm) / med["hybrid"],
        "eval_ms_per_batch": {k: 1e3 * v for k, v in emed.items()},
        "eval_tok_per_s": {k: etok / v for k, v in emed.items()},
        "eval_ratio_hybrid_over_tf": emed["hybrid"] / emed["tf"],
        "raw_train_s": tr, "raw_eval_s": ev, "memory": mem.meta(),
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    name = a.name or f"bench_d{a.d}L{a.layers}_b{a.batch}_thr{a.threads}"
    d = Path(a.out_dir)
    d.mkdir(parents=True, exist_ok=True)
    pth = d / f"{name}.json"
    i = 1
    while pth.exists():
        pth = d / f"{name}.r{i}.json"
        i += 1
    pth.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("raw") and k != "memory"}, indent=1))


if __name__ == "__main__":
    main()
