"""Token-budgeted training + held-out evaluation for the MemCore arms.

Arms
  tf      : the repo's standing Transformer baseline (no memory).
  hybrid  : the same core + count-memory port (input feature + logit prior).
  memory  : no neural core; smoothed counts with 5*K learned scalars.

Compute is budgeted in TRAINING TOKENS (deterministic); wall/CPU seconds of the train loop are
recorded too (batch construction and memory lookups are inside the timed region; evaluation is not).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from memcore.data import N_TEST, N_TRAIN, N_VAL, V_TEXT8, load_text8
from memcore.memory import CountMemory
from memcore.model import MemCoreLM, MemoryOnlyLM, TFConfig, analytic_flops_per_token

REPO = Path(__file__).resolve().parent.parent
LANE_DIR = REPO / "results" / "exploratory" / "memcore_2026-11-13"
CACHE_DIR = Path(os.environ.get("MEMCORE_CACHE", r"D:\prizma-cache\memcore"))
LN2 = math.log(2.0)


def parse_orders(s: str) -> tuple:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return tuple(sorted(set(out)))


def get_memory(x: np.ndarray, orders, bits: int, dtype: str = "uint16", direct_max: int = 4,
               n_train: int = N_TRAIN, mmap: bool = True, verbose: bool = True) -> CountMemory:
    """Build (or load the cached) memory over TRAIN events [0, n_train) only."""
    tag = f"text8v2_n{n_train}_o{'-'.join(map(str, orders))}_d{direct_max}_b{bits}_{dtype}"
    d = CACHE_DIR / tag
    if (d / "meta.json").exists():
        mem = CountMemory.load(d, mmap=mmap)
    else:
        mem = CountMemory(V_TEXT8, orders, direct_max=direct_max, bits=bits, count_dtype=dtype)
        mem.add_stream(x, 0, n_train)
        mem.save(d)
        if verbose:
            print(f"[memory] built {tag}: {mem.build_seconds:.1f}s, {mem.ram_bytes() / 2**20:.0f} MB", flush=True)
        if mmap:
            mem = CountMemory.load(d, mmap=True)
    assert mem.ranges == [(0, n_train)], f"memory must hold TRAIN events only, got {mem.ranges}"
    assert not mem.covers(N_TRAIN, N_TRAIN + N_VAL + N_TEST), "held-out events found in the memory"
    return mem


def eval_starts(lo: int, n_chars: int, T: int) -> np.ndarray:
    """First INPUT position of each evaluation window. Window w has inputs x[s .. s+T-1], targets
    x[s+1 .. s+T], and scores its last S = T//2 targets, which are exactly [lo + w*S, lo + (w+1)*S)."""
    S = T // 2
    n_win = n_chars // S
    starts = lo + np.arange(n_win, dtype=np.int64) * S - T + S - 1
    assert n_win > 0 and starts.min() >= 0
    return starts


def model_inputs(mem, emb, x: np.ndarray, tpos: np.ndarray, loo=False) -> tuple:
    """(counts, emb_idx) tensors for target events `tpos` (either may be None). `emb` is None or
    (hasher, emb_orders, emb_bits); the context rows are hashed once and shared by both ports."""
    rows = None
    counts = emb_idx = None
    if mem is not None:
        rows = mem.rows_at(x, tpos)
        counts = torch.from_numpy(mem.counts_at(x, tpos, loo=loo, rows=rows))
    if emb is not None:
        hasher, e_orders, e_bits = emb
        if rows is None or hasher is not mem:
            rows = hasher.rows_at(x, tpos)
        emb_idx = torch.from_numpy(hasher.emb_index(rows, e_orders, e_bits))
    return counts, emb_idx


@torch.no_grad()
def evaluate(model, mem, x: np.ndarray, lo: int, n_chars: int, T: int, batch: int = 128, emb=None) -> float:
    """Mean bits/char over targets [lo, lo+n_chars). Overlapping windows (stride T/2); only the last
    T/2 targets of each window are scored, so every scored target has >= T/2 symbols of context in
    BOTH arms (no short-context advantage for the memory arm)."""
    model.eval()
    S = T // 2
    starts = eval_starts(lo, n_chars, T)
    n_win = len(starts)
    tot, cnt = 0.0, 0
    ar = np.arange(T, dtype=np.int64)
    for i in range(0, n_win, batch):
        st = starts[i:i + batch]
        tpos = st[:, None] + 1 + ar[None, :]
        idx = torch.from_numpy(x[tpos - 1].astype(np.int64))
        y = torch.from_numpy(x[tpos[:, T - S:]].astype(np.int64))
        counts, emb_idx = model_inputs(mem, emb, x, tpos, loo=False)
        if emb_idx is not None:
            logits = model(idx, counts, emb_idx)
        else:
            logits = model(idx, counts) if mem is not None else model(idx)
        lp = F.log_softmax(logits[:, T - S:, :].double(), dim=-1)
        tot += float(-lp.gather(-1, y.unsqueeze(-1)).sum())
        cnt += y.numel()
    model.train()
    return tot / cnt / LN2


def lr_at(step: int, n_steps: int, base: float, warmup: int) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    prog = (step - warmup) / max(1, n_steps - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def run(a: argparse.Namespace, x: np.ndarray | None = None, mem: CountMemory | None = None) -> dict:
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed * 1000 + 7)
    if x is None:
        x = load_text8()
    orders = parse_orders(a.orders)
    use_mem = a.arm in ("hybrid", "memory")
    if use_mem and mem is None:
        mem = get_memory(x, orders, a.bits, a.count_dtype)
    if not use_mem:
        mem = None
    if use_mem:                                                # also guards a caller-supplied memory
        assert not mem.covers(N_TRAIN, N_TRAIN + N_VAL + N_TEST), "held-out events found in the memory"
    K = mem.K if use_mem else 0
    # optional learned sparse memory (hashed context embeddings); off by default
    emb_orders = parse_orders(a.emb_orders) if (a.emb_orders and a.arm != "memory") else ()
    emb = None
    if emb_orders:
        hasher = mem if use_mem else CountMemory(V_TEXT8, emb_orders, direct_max=4, bits=22)
        assert set(emb_orders) <= set(hasher.orders), "emb_orders must be a subset of the memory orders"
        emb = (hasher, emb_orders, a.emb_bits)

    cfg = TFConfig(vocab=V_TEXT8, d_model=a.d, n_layers=a.layers, n_heads=a.heads, max_len=a.T, rope=True)
    if a.arm == "memory":
        model = MemoryOnlyLM(K, V_TEXT8)
    else:
        model = MemCoreLM(cfg, K=K, n_emb=len(emb_orders), emb_bits=a.emb_bits)
    n_params = sum(p.numel() for p in set(model.parameters()))
    sparse_params = [p for n_, p in model.named_parameters() if n_.startswith("ctx_emb.")]
    # memory-calibration scalars (smoother + context-free mixing weights): own LR, never weight-decayed
    mem_params = [p for n_, p in model.named_parameters() if n_.startswith("smooth.") or n_ == "w_raw"]
    mem_ids = {id(p) for p in mem_params} | {id(p) for p in sparse_params}
    decay = [p for n_, p in model.named_parameters() if p.ndim >= 2 and id(p) not in mem_ids]
    no_decay = [p for n_, p in model.named_parameters() if p.ndim < 2 and id(p) not in mem_ids]
    groups = [{"params": decay, "weight_decay": a.wd, "base_lr": a.lr},
              {"params": no_decay, "weight_decay": 0.0, "base_lr": a.lr}]
    if mem_params:
        groups.append({"params": mem_params, "weight_decay": 0.0, "base_lr": a.lr_mem if a.lr_mem else a.lr})
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95))
    dense_params = [p for g in groups for p in g["params"]]
    opt_sparse = None
    if sparse_params:                                          # only the rows that were read get updated
        opt_sparse = torch.optim.SparseAdam(sparse_params, lr=a.emb_lr or a.lr, betas=(0.9, 0.95))
        opt_sparse.param_groups[0]["base_lr"] = a.emb_lr or a.lr
    B, T = a.batch, a.T
    n_steps = max(1, a.tokens // (B * T))
    warmup = max(1, min(a.warmup, n_steps // 5)) if a.warmup else 0
    eval_at = sorted({max(1, int(round(n_steps * f))) for f in (0.0625, 0.125, 0.25, 0.5, 0.75, 1.0)})
    ar = np.arange(T, dtype=np.int64)
    val_lo, test_lo = N_TRAIN, N_TRAIN + N_VAL

    res = {"name": a.name, "arm": a.arm, "seed": a.seed, "config": vars(a).copy(), "n_params": int(n_params),
           "n_steps": int(n_steps), "tokens": int(n_steps * B * T), "orders": list(orders) if use_mem else [],
           "flops": analytic_flops_per_token(cfg, T, K) if a.arm != "memory" else None,
           "memory": mem.meta() if use_mem else None, "curve": [], "torch": torch.__version__,
           "threads": a.threads, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t_train, c_train, t_mem = 0.0, 0.0, 0.0
    model.train()
    for step in range(n_steps):
        t0, c0 = time.perf_counter(), time.process_time()
        for g in opt.param_groups + (opt_sparse.param_groups if opt_sparse else []):
            g["lr"] = lr_at(step, n_steps, g["base_lr"], warmup)
        pos0 = rng.integers(0, N_TRAIN - T - 1, size=B)
        tpos = pos0[:, None] + 1 + ar[None, :]                 # target events, all < N_TRAIN
        idx = torch.from_numpy(x[tpos - 1].astype(np.int64))
        y = torch.from_numpy(x[tpos].astype(np.int64))
        if use_mem or emb is not None:
            tm = time.perf_counter()
            counts, emb_idx = model_inputs(mem, emb, x, tpos, loo=True)
            t_mem += time.perf_counter() - tm
            logits = model(idx, counts, emb_idx) if emb is not None else model(idx, counts)
        else:
            logits = model(idx)
        loss = F.cross_entropy(logits.view(-1, V_TEXT8), y.view(-1))
        opt.zero_grad(set_to_none=True)
        if opt_sparse:
            opt_sparse.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip > 0:
            torch.nn.utils.clip_grad_norm_(dense_params, a.clip)
        opt.step()
        if opt_sparse:
            opt_sparse.step()
        t_train += time.perf_counter() - t0
        c_train += time.process_time() - c0
        if (step + 1) in eval_at:
            vb = evaluate(model, mem, x, val_lo, a.val_chars, T, emb=emb)
            tl = loss.item() / LN2
            res["curve"].append({"step": step + 1, "tokens": (step + 1) * B * T, "train_s": round(t_train, 2),
                                 "cpu_s": round(c_train, 2), "train_loss_bpc": tl, "val_bpc": vb})
            if not a.quiet:
                print(f"[{a.name}] step {step + 1}/{n_steps} tok {(step + 1) * B * T / 1e6:.2f}M "
                      f"train {tl:.4f} val {vb:.4f} t {t_train:.0f}s", flush=True)
    S = T // 2
    res.update({"train_seconds": t_train, "cpu_seconds": c_train, "mem_lookup_seconds": t_mem,
                "tok_per_s": n_steps * B * T / max(t_train, 1e-9),
                "val_bpc": evaluate(model, mem, x, val_lo, a.final_val_chars, T, emb=emb),
                "test_bpc": (evaluate(model, mem, x, test_lo, a.test_chars, T, emb=emb)
                             if a.test_chars > 0 else None),
                "val_chars": a.final_val_chars, "test_chars": a.test_chars,
                "val_scored": (a.final_val_chars // S) * S, "test_scored": (a.test_chars // S) * S,
                "val_range": [val_lo, val_lo + (a.final_val_chars // S) * S],
                "test_range": [test_lo, test_lo + (a.test_chars // S) * S],
                "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
    if a.arm == "memory" or use_mem:
        sm = model.smooth
        res["smoother"] = {"d": torch.sigmoid(sm.d_raw).tolist(), "lam": (F.softplus(sm.lam_raw) + 1e-3).tolist()}
    if not a.no_save:
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"{a.name}.json"
        i = 1
        while p.exists():                                      # results are append-only: never overwrite
            p = out / f"{a.name}.r{i}.json"
            i += 1
        if a.save_ckpt:
            ck = out.parent / "ckpt"
            ck.mkdir(parents=True, exist_ok=True)
            torch.save({"arm": a.arm, "state_dict": model.state_dict(), "orders": list(orders), "bits": a.bits,
                        "count_dtype": a.count_dtype,
                        "cfg": {"d": a.d, "layers": a.layers, "heads": a.heads, "T": a.T}}, ck / f"{p.stem}.pt")
            res["ckpt"] = str(ck / f"{p.stem}.pt")
        tmp = p.with_suffix(".json.tmp")                       # write-then-rename: no half-written result
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        os.replace(tmp, p)
        res["path"] = str(p)
    if not a.quiet:
        tb = "skipped" if res["test_bpc"] is None else f"{res['test_bpc']:.4f}"
        print(f"[{a.name}] DONE params {n_params} tokens {res['tokens'] / 1e6:.2f}M train {t_train:.0f}s "
              f"({res['tok_per_s']:.0f} tok/s) val {res['val_bpc']:.4f} test {tb}", flush=True)
    return res


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=["tf", "hybrid", "memory"], required=True)
    p.add_argument("--name", default=None)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--T", type=int, default=256)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--tokens", type=int, default=2_000_000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lr_mem", type=float, default=None, help="LR of the memory-calibration scalars (default: --lr)")
    p.add_argument("--save_ckpt", action="store_true")
    p.add_argument("--emb_orders", default="", help="learned hashed-context embeddings for these orders (off if empty)")
    p.add_argument("--emb_bits", type=int, default=16)
    p.add_argument("--emb_lr", type=float, default=None)
    p.add_argument("--wd", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--orders", default="1-8")
    p.add_argument("--bits", type=int, default=22)
    p.add_argument("--count_dtype", default="uint16")
    p.add_argument("--val_chars", type=int, default=200_000)
    p.add_argument("--final_val_chars", type=int, default=500_000)
    p.add_argument("--test_chars", type=int, default=1_000_000)
    p.add_argument("--out_dir", default=str(LANE_DIR / "runs"))
    p.add_argument("--no_save", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv=None):
    a = make_parser().parse_args(argv)
    if a.name is None:
        a.name = f"{a.arm}_d{a.d}L{a.layers}_tok{a.tokens // 1000}k_lr{a.lr:g}_s{a.seed}"
    return run(a)


if __name__ == "__main__":
    main()
