"""EXPLORATORY (LANE-EXPLORATORY): "MemCore v2" probe — NO attention, NO sequence model.

    count memory (char orders 1-8)  +  word-aware count tables (W1, W2)  +  an attention-free mixer
    (tiny MLP over the count profile, weight tables keyed by the order-1/2 context, optional
    order-2-keyed logit bias).

Question: how far does "memory + cheap mixing" get before any Transformer core is added, and at what
compute? One memory build, then each mixer kind is fit in turn. Validation split only.

    python -m memcore.exp_v2 --kinds scalar,profile,ctx,bias --tokens 3000000
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from memcore.data import N_TRAIN, V_TEXT8, load_text8
from memcore.exp_mixer import MixerLM, batch
from memcore.exp_wordctx import W1, W2, WordCountMemory, word_rows
from memcore.train import CACHE_DIR, LANE_DIR, LN2, eval_starts, lr_at, parse_orders


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="scalar,profile,ctx,bias")
    ap.add_argument("--orders", default="1-8")
    ap.add_argument("--bits", type=int, default=22)
    ap.add_argument("--tokens", type=int, default=3_000_000)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--lr_mem", type=float, default=0.03)
    ap.add_argument("--val_chars", type=int, default=500_000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    x = load_text8()
    t0 = time.perf_counter()
    cache = CACHE_DIR / f"wordrows_text8_b{a.bits}.npz"
    if cache.exists():
        z = np.load(cache)
        extra = {W1: z["w1"], W2: z["w2"]}
    else:
        extra = word_rows(x, a.bits)
        np.savez(cache, w1=extra[W1], w2=extra[W2])
    t_rows = time.perf_counter() - t0
    mem = WordCountMemory(V_TEXT8, parse_orders(a.orders), extra, bits=a.bits)
    mem.add_stream(x, 0, N_TRAIN)
    assert mem.ranges == [(0, N_TRAIN)] and not mem.covers(N_TRAIN, 10 ** 9)
    B, T = 32, 256
    S = T // 2
    n_steps = a.tokens // (B * T)
    ar = np.arange(T, dtype=np.int64)
    out = LANE_DIR / "v2"
    out.mkdir(parents=True, exist_ok=True)
    for kind in a.kinds.split(","):
        torch.manual_seed(a.seed)
        rng = np.random.default_rng(a.seed * 1000 + 7)
        model = MixerLM(mem.K, V_TEXT8, kind)
        memp = [p for n_, p in model.named_parameters() if n_.startswith("smooth.") or n_ == "b"]
        rest = [p for n_, p in model.named_parameters() if not (n_.startswith("smooth.") or n_ == "b")]
        groups = [{"params": memp, "base_lr": a.lr_mem}] + ([{"params": rest, "base_lr": a.lr}] if rest else [])
        opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
        t1 = time.perf_counter()
        for step in range(n_steps):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, n_steps, g["base_lr"], 20)
            pos0 = rng.integers(0, N_TRAIN - T - 1, size=B)
            tpos = pos0[:, None] + 1 + ar[None, :]
            y = torch.from_numpy(x[tpos].astype(np.int64))
            loss = F.cross_entropy(model(*batch(mem, x, tpos, True)).view(-1, V_TEXT8), y.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        t_train = time.perf_counter() - t1
        model.eval()
        tot, cnt = 0.0, 0
        with torch.no_grad():
            starts = eval_starts(N_TRAIN, a.val_chars, T)
            for i in range(0, len(starts), 128):
                tpos = starts[i:i + 128][:, None] + 1 + ar[None, :]
                y = torch.from_numpy(x[tpos[:, T - S:]].astype(np.int64))
                lp = F.log_softmax(model(*batch(mem, x, tpos, False))[:, T - S:, :].double(), -1)
                tot += float(-lp.gather(-1, y.unsqueeze(-1)).sum())
                cnt += y.numel()
        res = {"lane": "EXPLORATORY", "what": "MemCore v2 probe: word-aware count memory + attention-free mixer",
               "kind": kind, "orders": list(mem.orders), "bits": a.bits, "n_params": sum(p.numel() for p in model.parameters()),
               "tokens": n_steps * B * T, "val_bpc": tot / cnt / LN2, "val_chars": a.val_chars,
               "fit_seconds": t_train, "memory_build_seconds": mem.build_seconds, "word_rows_seconds": t_rows,
               "ram_mb": mem.ram_bytes() / 2**20, "seed": a.seed, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
        p = out / f"v2_{kind}_tok{a.tokens // 1000}k_s{a.seed}.json"
        i = 1
        while p.exists():
            p = out / f"v2_{kind}_tok{a.tokens // 1000}k_s{a.seed}.r{i}.json"
            i += 1
        p.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
