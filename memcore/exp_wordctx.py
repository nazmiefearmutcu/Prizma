"""EXPLORATORY (LANE-EXPLORATORY): word-aware contexts for the count memory.

Char n-grams of order <= 8 see about one and a half words. Two extra context families, still plain
counting, reach further at word alignment:
    W1 = (previous word, current word prefix)            -> next symbol counts
    W2 = (two previous words, current word prefix)       -> next symbol counts
They are appended to the smoothing chain after the char orders. Validation split only.

    python -m memcore.exp_wordctx --bits 22 --tokens 3000000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from memcore.data import N_TRAIN, N_VAL, V_TEXT8, load_text8
from memcore.memory import _M, CountMemory, _pow_table
from memcore.model import MemoryOnlyLM
from memcore.train import CACHE_DIR, LANE_DIR, LN2, evaluate, lr_at

W1, W2 = 101, 102                     # pseudo-orders (sorted after every char order)
_A = np.uint64(0xC2B2AE3D27D4EB4F)
_B = np.uint64(0x165667B19E3779F9)


def word_rows(x: np.ndarray, bits: int, chunk: int = 1 << 23) -> dict:
    """{W1: uint32[N], W2: uint32[N]} bucket of every EVENT t (target x[t]); uses symbols < t only.

    Per position i: ls[i] = last space at or before i (-1 if none); wh[i] = hash of the word
    characters after that space up to i (0 at a space). Both are computed in one chunked pass with
    two carries, then gathered per event.
    """
    N = len(x)
    pw = _pow_table(63)
    ls = np.empty(N, dtype=np.int32)
    wh = np.empty(N, dtype=np.uint32)
    last_sp, cs_run, cs_at_sp = -1, np.uint64(0), np.uint64(0)
    with np.errstate(over="ignore"):
        for a in range(0, N, chunk):
            b = min(N, a + chunk)
            xs = x[a:b]
            sp = xs == 0
            pos = np.arange(a, b, dtype=np.int64)
            l = np.maximum.accumulate(np.where(sp, pos, -1))
            l = np.where(l < 0, last_sp, l)                       # before the chunk's first space: carry
            off = np.minimum(pos - l, 63)
            term = (xs.astype(np.uint64) + np.uint64(1)) * pw[off]
            term[sp] = 0
            cs = np.cumsum(term, dtype=np.uint64) + cs_run
            inside = l >= a
            base = np.where(inside, cs[np.where(inside, l - a, 0)], cs_at_sp)
            base = np.where(l < 0, np.uint64(0), base)
            w = cs - base
            wh[a:b] = (w ^ (w >> np.uint64(32))).astype(np.uint32)
            ls[a:b] = l
            cs_run = cs[-1]
            if sp.any():
                last_sp = int(pos[sp][-1])
                cs_at_sp = cs[last_sp - a]
        out = {W1: np.empty(N, dtype=np.uint32), W2: np.empty(N, dtype=np.uint32)}
        sh = np.uint64(64 - bits)
        for a in range(0, N, chunk):
            b = min(N, a + chunk)
            t = np.arange(a, b, dtype=np.int64)
            p1 = t - 1                                             # last known symbol
            ok1 = p1 >= 0
            cur = np.where(ok1, wh[np.maximum(p1, 0)], 0).astype(np.uint64)     # current word prefix
            s1 = np.where(ok1, ls[np.maximum(p1, 0)], -1).astype(np.int64)      # space before the prefix
            ok2 = s1 >= 1
            w1 = np.where(ok2, wh[np.maximum(s1 - 1, 0)], 0).astype(np.uint64)  # previous word
            s2 = np.where(ok2, ls[np.maximum(s1 - 1, 0)], -1).astype(np.int64)
            ok3 = s2 >= 1
            w2 = np.where(ok3, wh[np.maximum(s2 - 1, 0)], 0).astype(np.uint64)  # the word before it
            for key, z in ((W1, cur * _A + w1 * _B + np.uint64(1)),
                           (W2, cur * _A + w1 * _B + w2 * _M + np.uint64(2))):
                z = z ^ (z >> np.uint64(29))
                z = z * _M
                z = z ^ (z >> np.uint64(32))
                out[key][a:b] = (z >> sh).astype(np.uint32)
    return out


def word_parts(x: np.ndarray, bits: int, chunk: int = 1 << 23) -> np.ndarray:
    """uint32 [N, 3] buckets of every EVENT t for (current word prefix, previous word, the word
    before it), each hashed separately into 2**bits buckets. Uses symbols < t only. These index
    learned embeddings (a hashed, tokenizer-free word vocabulary), not count tables."""
    N = len(x)
    pw = _pow_table(63)
    ls = np.empty(N, dtype=np.int32)
    wh = np.empty(N, dtype=np.uint32)
    last_sp, cs_run, cs_at_sp = -1, np.uint64(0), np.uint64(0)
    out = np.empty((N, 3), dtype=np.uint32)
    sh = np.uint64(64 - bits)
    with np.errstate(over="ignore"):
        for a in range(0, N, chunk):                              # same pass 1 as word_rows
            b = min(N, a + chunk)
            xs = x[a:b]
            sp = xs == 0
            pos = np.arange(a, b, dtype=np.int64)
            l = np.maximum.accumulate(np.where(sp, pos, -1))
            l = np.where(l < 0, last_sp, l)
            off = np.minimum(pos - l, 63)
            term = (xs.astype(np.uint64) + np.uint64(1)) * pw[off]
            term[sp] = 0
            cs = np.cumsum(term, dtype=np.uint64) + cs_run
            inside = l >= a
            base = np.where(inside, cs[np.where(inside, l - a, 0)], cs_at_sp)
            base = np.where(l < 0, np.uint64(0), base)
            w = cs - base
            wh[a:b] = (w ^ (w >> np.uint64(32))).astype(np.uint32)
            ls[a:b] = l
            cs_run = cs[-1]
            if sp.any():
                last_sp = int(pos[sp][-1])
                cs_at_sp = cs[last_sp - a]
        for a in range(0, N, chunk):
            b = min(N, a + chunk)
            t = np.arange(a, b, dtype=np.int64)
            p1 = t - 1
            ok1 = p1 >= 0
            cur = np.where(ok1, wh[np.maximum(p1, 0)], 0).astype(np.uint64)
            s1 = np.where(ok1, ls[np.maximum(p1, 0)], -1).astype(np.int64)
            ok2 = s1 >= 1
            w1 = np.where(ok2, wh[np.maximum(s1 - 1, 0)], 0).astype(np.uint64)
            s2 = np.where(ok2, ls[np.maximum(s1 - 1, 0)], -1).astype(np.int64)
            ok3 = s2 >= 1
            w2 = np.where(ok3, wh[np.maximum(s2 - 1, 0)], 0).astype(np.uint64)
            for j, (h, salt) in enumerate(((cur, 11), (w1, 12), (w2, 13))):
                z = h * _A + np.uint64(salt)
                z = z ^ (z >> np.uint64(29))
                z = z * _M
                z = z ^ (z >> np.uint64(32))
                out[a:b, j] = (z >> sh).astype(np.uint32)
    return out


class WordCountMemory(CountMemory):
    """CountMemory whose order list is char orders + pseudo-orders W1/W2 backed by precomputed
    per-position bucket arrays (valid for ONE stream, the one they were computed from)."""

    def __init__(self, V, char_orders, extra: dict, direct_max=4, bits=22, count_dtype="uint16"):
        super().__init__(V, tuple(char_orders) + tuple(sorted(extra)), direct_max, bits, count_dtype)
        self._chars = CountMemory(V, char_orders, direct_max, bits, count_dtype)
        self.extra = extra

    def rows_stream(self, x, lo, hi):
        rows = self._chars.rows_stream(x, lo, hi)
        for k, arr in self.extra.items():
            rows[k] = arr[lo:hi].astype(np.int64)
        return rows

    def rows_at(self, x, pos):
        pos = np.asarray(pos, dtype=np.int64)
        rows = self._chars.rows_at(x, pos)
        for k, arr in self.extra.items():
            rows[k] = arr[pos].astype(np.int64)
        return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=22)
    ap.add_argument("--orders", default="1-8")
    ap.add_argument("--tokens", type=int, default=3_000_000)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--val_chars", type=int, default=500_000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--no_w2", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed * 1000 + 7)
    from memcore.train import parse_orders
    x = load_text8()
    t0 = time.perf_counter()
    cache = CACHE_DIR / f"wordrows_text8_b{a.bits}.npz"
    if cache.exists():
        z = np.load(cache)
        extra = {W1: z["w1"], W2: z["w2"]}
    else:
        extra = word_rows(x, a.bits)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, w1=extra[W1], w2=extra[W2])
    t_rows = time.perf_counter() - t0
    if a.no_w2:
        extra = {W1: extra[W1]}
    mem = WordCountMemory(V_TEXT8, parse_orders(a.orders), extra, bits=a.bits)
    mem.add_stream(x, 0, N_TRAIN)
    assert mem.ranges == [(0, N_TRAIN)] and not mem.covers(N_TRAIN, 10 ** 9)
    model = MemoryOnlyLM(mem.K, V_TEXT8)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    B, T = 32, 256
    n_steps = a.tokens // (B * T)
    ar = np.arange(T, dtype=np.int64)
    for step in range(n_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, n_steps, a.lr, 20)
        pos0 = rng.integers(0, N_TRAIN - T - 1, size=B)
        tpos = pos0[:, None] + 1 + ar[None, :]
        y = torch.from_numpy(x[tpos].astype(np.int64))
        logits = model(None, torch.from_numpy(mem.counts_at(x, tpos, loo=True)))
        loss = F.cross_entropy(logits.view(-1, V_TEXT8), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    val = evaluate(model, mem, x, N_TRAIN, a.val_chars, T)
    res = {"lane": "EXPLORATORY", "what": "memory-only with word-aware contexts", "orders": list(mem.orders),
           "bits": a.bits, "tokens": n_steps * B * T, "val_bpc": val, "val_chars": a.val_chars,
           "word_rows_seconds": t_rows, "build_seconds": mem.build_seconds, "ram_mb": mem.ram_bytes() / 2**20,
           "mix_w": F.softplus(model.w_raw).tolist(), "train_loss_bpc": loss.item() / LN2,
           "seed": a.seed, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out = LANE_DIR / "wordctx"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"wordctx_o{a.orders}_b{a.bits}{'_now2' if a.no_w2 else ''}_s{a.seed}"
    p = out / f"{tag}.json"
    i = 1
    while p.exists():
        p = out / f"{tag}.r{i}.json"
        i += 1
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
