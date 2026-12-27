"""EXPLORATORY (LANE-EXPLORATORY): do the levers stack? Word-aware count memory (v2) + the Transformer core.

MEMORY-ONLY improved from 1.650 to 1.628 (validation) when two word-aware count tables were added, and
to 1.600 with an attention-free mixer. This probe puts the SAME Transformer core and port used in the
registered HYBRID arm on top of the word-aware memory (K = 10 tables instead of 8) — same optimiser
recipe, same budget as the 2M pilot — to see whether the core's contribution adds to the better memory
or is absorbed by it. Validation split only; nothing in the registered files is modified.

    python -m memcore.exp_v2core --tokens 2000000
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from memcore.data import N_TRAIN, N_VAL, V_TEXT8, load_text8
from memcore.exp_wordctx import W1, W2, WordCountMemory, word_rows
from memcore.model import MemCoreLM, TFConfig
from memcore.train import CACHE_DIR, LANE_DIR, LN2, eval_starts, lr_at, parse_orders


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=2_000_000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr_mem", type=float, default=0.03)
    ap.add_argument("--orders", default="1-8")
    ap.add_argument("--bits", type=int, default=22)
    ap.add_argument("--val_chars", type=int, default=500_000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nice", action="store_true")
    a = ap.parse_args(argv)
    if a.nice:
        from memcore.lowprio import be_nice
        be_nice()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed * 1000 + 7)
    x = load_text8()
    cache = CACHE_DIR / f"wordrows_text8_b{a.bits}.npz"
    if cache.exists():
        z = np.load(cache)
        extra = {W1: z["w1"], W2: z["w2"]}
    else:
        extra = word_rows(x, a.bits)
        np.savez(cache, w1=extra[W1], w2=extra[W2])
    mem = WordCountMemory(V_TEXT8, parse_orders(a.orders), extra, bits=a.bits)
    mem.add_stream(x, 0, N_TRAIN)
    assert mem.ranges == [(0, N_TRAIN)] and not mem.covers(N_TRAIN, 10 ** 9)
    cfg = TFConfig(vocab=V_TEXT8, d_model=a.d, n_layers=a.layers, n_heads=a.heads, max_len=a.T, rope=True)
    model = MemCoreLM(cfg, K=mem.K)
    memp = [p for n_, p in model.named_parameters() if n_.startswith("smooth.")]
    skip = {id(p) for p in memp}
    decay = [p for p in model.parameters() if p.ndim >= 2 and id(p) not in skip]
    no_decay = [p for p in model.parameters() if p.ndim < 2 and id(p) not in skip]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1, "base_lr": a.lr},
                             {"params": no_decay, "weight_decay": 0.0, "base_lr": a.lr},
                             {"params": memp, "weight_decay": 0.0, "base_lr": a.lr_mem}], lr=a.lr, betas=(0.9, 0.95))
    B, T = a.batch, a.T
    S = T // 2
    n_steps = a.tokens // (B * T)
    warmup = max(1, min(100, n_steps // 5))
    ar = np.arange(T, dtype=np.int64)
    t_train = 0.0
    model.train()
    for step in range(n_steps):
        t0 = time.perf_counter()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, n_steps, g["base_lr"], warmup)
        pos0 = rng.integers(0, N_TRAIN - T - 1, size=B)
        tpos = pos0[:, None] + 1 + ar[None, :]
        idx = torch.from_numpy(x[tpos - 1].astype(np.int64))
        y = torch.from_numpy(x[tpos].astype(np.int64))
        counts = torch.from_numpy(mem.counts_at(x, tpos, loo=True))
        loss = F.cross_entropy(model(idx, counts).view(-1, V_TEXT8), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        t_train += time.perf_counter() - t0
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        starts = eval_starts(N_TRAIN, a.val_chars, T)
        assert starts[-1] + T < N_TRAIN + N_VAL
        for i in range(0, len(starts), 128):
            tpos = starts[i:i + 128][:, None] + 1 + ar[None, :]
            idx = torch.from_numpy(x[tpos - 1].astype(np.int64))
            y = torch.from_numpy(x[tpos[:, T - S:]].astype(np.int64))
            counts = torch.from_numpy(mem.counts_at(x, tpos, loo=False))
            lp = F.log_softmax(model(idx, counts)[:, T - S:, :].double(), -1)
            tot += float(-lp.gather(-1, y.unsqueeze(-1)).sum())
            cnt += y.numel()
    res = {"lane": "EXPLORATORY", "what": "word-aware count memory (v2) + the registered Transformer core and port",
           "orders": list(mem.orders), "bits": a.bits, "core": f"{a.d}x{a.layers}", "batch": B, "lr": a.lr,
           "lr_mem": a.lr_mem, "tokens": n_steps * B * T, "n_params": sum(p.numel() for p in set(model.parameters())),
           "val_bpc": tot / cnt / LN2, "val_chars": a.val_chars, "train_seconds": t_train,
           "memory_build_seconds": mem.build_seconds, "ram_mb": mem.ram_bytes() / 2**20, "threads": a.threads,
           "seed": a.seed, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out = LANE_DIR / "v2core"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"v2core_{a.d}x{a.layers}_tok{a.tokens // 1000}k_s{a.seed}.json"
    i = 1
    while p.exists():
        p = out / f"v2core_{a.d}x{a.layers}_tok{a.tokens // 1000}k_s{a.seed}.r{i}.json"
        i += 1
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
