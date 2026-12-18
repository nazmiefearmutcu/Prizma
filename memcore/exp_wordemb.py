"""EXPLORATORY (LANE-EXPLORATORY): a tokenizer-free, FLOP-free WORD vocabulary for the neural core.

The learned sparse memory of train.py (hashed char n-gram embeddings, orders 2-6) made the plain
Transformer far more token-efficient. This probe adds three more embedding lookups per position,
keyed by hashed WORDS: the current word prefix, the previous word, and the word before it. The core
keeps reading characters, but every position now also carries word-level identity — what a BPE
tokenizer buys a standard LLM, obtained with table reads instead of a vocabulary and extra FLOPs.

    python -m memcore.exp_wordemb --arm tf --tokens 2000000            # TF + char-ngram emb + word emb
    python -m memcore.exp_wordemb --arm tf --tokens 2000000 --no_words # parity check with train.py's TF+EMB

Validation split only. Same optimiser recipe as memcore.train (frozen file; nothing there is modified).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from memcore.data import N_TRAIN, N_VAL, V_TEXT8, load_text8
from memcore.exp_wordctx import word_parts
from memcore.memory import CountMemory
from memcore.model import MemCoreLM, TFConfig
from memcore.train import CACHE_DIR, LANE_DIR, LN2, eval_starts, get_memory, lr_at, parse_orders


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["tf", "hybrid"], default="tf")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=2_000_000)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lr_mem", type=float, default=0.03)
    ap.add_argument("--emb_lr", type=float, default=1e-2)
    ap.add_argument("--emb_orders", default="2-6")
    ap.add_argument("--emb_bits", type=int, default=16)
    ap.add_argument("--no_words", action="store_true")
    ap.add_argument("--val_chars", type=int, default=500_000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.lr is None:
        a.lr = 2e-3 if a.arm == "tf" else 1e-3
    from memcore.lowprio import be_nice
    be_nice()                                                    # never slow the registered cells
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed * 1000 + 7)
    x = load_text8()
    e_orders = parse_orders(a.emb_orders)
    mem = get_memory(x, tuple(range(1, 9)), 22, verbose=False) if a.arm == "hybrid" else None
    hasher = mem if mem is not None else CountMemory(V_TEXT8, e_orders, direct_max=4, bits=22)
    parts = None
    if not a.no_words:
        cache = CACHE_DIR / f"wordparts_text8_b{a.emb_bits}.npy"
        if not cache.exists():
            np.save(cache, word_parts(x, a.emb_bits))
        parts = np.load(cache, mmap_mode="r")
    n_emb = len(e_orders) + (0 if a.no_words else 3)
    cfg = TFConfig(vocab=V_TEXT8, d_model=a.d, n_layers=a.layers, n_heads=a.heads, max_len=a.T, rope=True)
    model = MemCoreLM(cfg, K=mem.K if mem is not None else 0, n_emb=n_emb, emb_bits=a.emb_bits)

    def inputs(tpos, loo):
        rows = hasher.rows_at(x, tpos)
        counts = torch.from_numpy(mem.counts_at(x, tpos, loo=loo, rows=rows)) if mem is not None else None
        e = hasher.emb_index(rows, e_orders, a.emb_bits)
        if parts is not None:
            e = np.concatenate([e, parts[tpos].astype(np.int64)], axis=-1)
        return counts, torch.from_numpy(e)

    sparse = [p for n_, p in model.named_parameters() if n_.startswith("ctx_emb.")]
    memp = [p for n_, p in model.named_parameters() if n_.startswith("smooth.")]
    skip = {id(p) for p in sparse} | {id(p) for p in memp}
    decay = [p for p in model.parameters() if p.ndim >= 2 and id(p) not in skip]
    no_decay = [p for p in model.parameters() if p.ndim < 2 and id(p) not in skip]
    groups = [{"params": decay, "weight_decay": 0.1, "base_lr": a.lr},
              {"params": no_decay, "weight_decay": 0.0, "base_lr": a.lr}]
    if memp:
        groups.append({"params": memp, "weight_decay": 0.0, "base_lr": a.lr_mem})
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95))
    dense = [p for g in groups for p in g["params"]]
    opt_s = torch.optim.SparseAdam(sparse, lr=a.emb_lr, betas=(0.9, 0.95))
    opt_s.param_groups[0]["base_lr"] = a.emb_lr
    B, T = a.batch, a.T
    S = T // 2
    n_steps = a.tokens // (B * T)
    warmup = max(1, min(100, n_steps // 5))
    ar = np.arange(T, dtype=np.int64)
    t_train = 0.0
    model.train()
    for step in range(n_steps):
        t0 = time.perf_counter()
        for g in opt.param_groups + opt_s.param_groups:
            g["lr"] = lr_at(step, n_steps, g["base_lr"], warmup)
        pos0 = rng.integers(0, N_TRAIN - T - 1, size=B)
        tpos = pos0[:, None] + 1 + ar[None, :]
        idx = torch.from_numpy(x[tpos - 1].astype(np.int64))
        y = torch.from_numpy(x[tpos].astype(np.int64))
        counts, e = inputs(tpos, True)
        loss = F.cross_entropy(model(idx, counts, e).view(-1, V_TEXT8), y.view(-1))
        opt.zero_grad(set_to_none=True)
        opt_s.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense, 1.0)
        opt.step()
        opt_s.step()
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
            counts, e = inputs(tpos, False)
            lp = F.log_softmax(model(idx, counts, e)[:, T - S:, :].double(), -1)
            tot += float(-lp.gather(-1, y.unsqueeze(-1)).sum())
            cnt += y.numel()
    res = {"lane": "EXPLORATORY", "what": "hashed word-vocabulary embeddings for the core", "arm": a.arm,
           "words": not a.no_words, "emb_orders": list(e_orders), "emb_bits": a.emb_bits, "n_emb_tables": n_emb,
           "core": f"{a.d}x{a.layers}", "batch": B, "lr": a.lr, "emb_lr": a.emb_lr, "tokens": n_steps * B * T,
           "val_bpc": tot / cnt / LN2, "val_chars": a.val_chars, "train_seconds": t_train,
           "tok_per_s": n_steps * B * T / t_train, "seed": a.seed, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out = LANE_DIR / "wordemb"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"wordemb_{a.arm}{'_nowords' if a.no_words else ''}_tok{a.tokens // 1000}k_s{a.seed}"
    p = out / f"{tag}.json"
    i = 1
    while p.exists():
        p = out / f"{tag}.r{i}.json"
        i += 1
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
