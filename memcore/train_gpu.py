"""Device-agnostic (CUDA or CPU) twin of memcore/train.py, for the scale test (PR-2026-11-29-01).

Same recipe as memcore.train.run — same batch positions (numpy RNG seeded seed*1000+7), learning-rate
schedule (memcore.train.lr_at), parameter groups, AdamW(0.9, 0.95), clipping, evaluation schedule and
evaluation windows (memcore.train.eval_starts) — with three changes:
  * the model and the text live on --device (the model is initialised on the CPU, then moved, so the
    initial weights equal memcore.train's for the same seed),
  * memory lookups run on the device (DeviceMemory): the count tables become int32 device tensors and
    the context rows of EVERY stream position are precomputed once on the CPU with the registered
    hashing code (CountMemory.rows_stream), so a lookup is two gathers plus the leave-one-out
    subtraction — tested equal to CountMemory.counts_at (tests/test_memcore_gpu.py),
  * the MemCore arm uses the fused port (memcore/fastport.py; same function, tested).
The learned-embedding option of train.py is not supported here.

    python -m memcore.train_gpu --arm hybrid --d 384 --layers 6 --heads 6 --tokens 8000000 --device cuda ...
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

import memcore.fastport as fastport
from memcore.data import N_TEST, N_TRAIN, N_VAL, V_TEXT8, load_text8
from memcore.memory import CountMemory
from memcore.model import MemCoreLM, MemoryOnlyLM, TFConfig, analytic_flops_per_token
from memcore.train import CACHE_DIR, eval_starts, get_memory, lr_at, make_parser as _base_parser, parse_orders

LN2 = math.log(2.0)


def rows_path(mem: CountMemory) -> Path:
    return CACHE_DIR / f"rows_text8v2_o{'-'.join(map(str, mem.orders))}_d{mem.direct_max}_b{mem.bits}"


def build_rows(mem: CountMemory, x: np.ndarray, chunk: int = 1 << 24) -> dict:
    """int32 context-row index of every event t in [0, len(x)) for every order (cached as .npy)."""
    d = rows_path(mem)
    n = len(x)
    if all((d / f"order{k}.npy").exists() for k in mem.orders):
        cached = {k: np.load(d / f"order{k}.npy", mmap_mode="r") for k in mem.orders}
        if all(v.shape == (n,) and v.dtype == np.int32 for v in cached.values()):
            return cached
    d.mkdir(parents=True, exist_ok=True)
    out = {k: np.empty(n, dtype=np.int32) for k in mem.orders}
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        r = mem.rows_stream(x, a, b)
        for k in mem.orders:
            assert r[k].max() < 2 ** 31
            out[k][a:b] = r[k]
    for k in mem.orders:                                       # write-then-rename: never a half-written cache
        tmp = d / f"order{k}.tmp.npy"
        np.save(tmp, out[k])
        os.replace(tmp, d / f"order{k}.npy")
    return out


class DeviceMemory:
    """Device-resident view of a CountMemory: same counts as CountMemory.counts_at, computed by gathers."""

    def __init__(self, mem: CountMemory, rows: dict, x: np.ndarray, device):
        self.K, self.V, self.orders = mem.K, mem.V, mem.orders
        self.device = torch.device(device)
        self.tables = [torch.from_numpy(np.asarray(mem.tables[k]).astype(np.int32)).to(self.device)
                       for k in self.orders]
        self.rows = [torch.from_numpy(np.ascontiguousarray(rows[k])).to(self.device) for k in self.orders]
        self.x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.uint8)).to(self.device)   # uint8: 0.1 GB

    def counts_at(self, tpos: torch.Tensor, loo: bool = False) -> torch.Tensor:
        """float32 [*tpos.shape, K, V]; loo=True subtracts each event's own count (train events only)."""
        out = torch.stack([tab[r[tpos].long()] for tab, r in zip(self.tables, self.rows)], dim=-2).float()
        if loo:
            y = self.x[tpos].long()
            idx = y[..., None, None].expand(*tpos.shape, self.K, 1)
            out.scatter_add_(-1, idx, torch.full(idx.shape, -1.0, device=out.device))
            out.clamp_min_(0.0)
        return out


@torch.no_grad()
def evaluate(model, dmem, xd: torch.Tensor, lo: int, n_chars: int, T: int, device, batch: int = 128) -> float:
    """Same windows and scoring as memcore.train.evaluate (last T/2 targets of each window)."""
    model.eval()
    S = T // 2
    starts = eval_starts(lo, n_chars, T)
    tot, cnt = 0.0, 0
    ar = torch.arange(T, dtype=torch.int64, device=device)
    for i in range(0, len(starts), batch):
        st = torch.from_numpy(starts[i:i + batch]).to(device)
        tpos = st[:, None] + 1 + ar[None, :]
        idx = xd[tpos - 1].long()
        y = xd[tpos[:, T - S:]].long()
        logits = model(idx, dmem.counts_at(tpos, loo=False)) if dmem is not None else model(idx)
        lp = F.log_softmax(logits[:, T - S:, :].double(), dim=-1)
        tot += float(-lp.gather(-1, y.unsqueeze(-1)).sum())
        cnt += y.numel()
    model.train()
    return tot / cnt / LN2


def run(a: argparse.Namespace, x: np.ndarray | None = None, mem: CountMemory | None = None,
        dmem: DeviceMemory | None = None) -> dict:
    device = torch.device(a.device)
    torch.set_num_threads(a.threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False          # fp32 throughout, as on the CPU
        torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed * 1000 + 7)
    if x is None:
        x = load_text8()
    orders = parse_orders(a.orders)
    use_mem = a.arm in ("hybrid", "memory")
    if use_mem and dmem is None:
        if mem is None:
            mem = get_memory(x, orders, a.bits, a.count_dtype)
        assert not mem.covers(N_TRAIN, N_TRAIN + N_VAL + N_TEST), "held-out events found in the memory"
        dmem = DeviceMemory(mem, build_rows(mem, x), x, device)
    if not use_mem:
        dmem = None
    K = dmem.K if use_mem else 0
    xd = dmem.x if dmem is not None else torch.from_numpy(np.ascontiguousarray(x, dtype=np.uint8)).to(device)

    cfg = TFConfig(vocab=V_TEXT8, d_model=a.d, n_layers=a.layers, n_heads=a.heads, max_len=a.T, rope=True)
    if a.arm == "hybrid":
        fastport.install()
    try:
        model = MemoryOnlyLM(K, V_TEXT8) if a.arm == "memory" else MemCoreLM(cfg, K=K)
    finally:
        fastport.uninstall()
    port = type(model.smooth).__name__ if hasattr(model, "smooth") else None
    model.to(device)
    n_params = sum(p.numel() for p in set(model.parameters()))
    mem_params = [p for n_, p in model.named_parameters() if n_.startswith("smooth.") or n_ == "w_raw"]
    mem_ids = {id(p) for p in mem_params}
    decay = [p for n_, p in model.named_parameters() if p.ndim >= 2 and id(p) not in mem_ids]
    no_decay = [p for n_, p in model.named_parameters() if p.ndim < 2 and id(p) not in mem_ids]
    groups = [{"params": decay, "weight_decay": a.wd, "base_lr": a.lr},
              {"params": no_decay, "weight_decay": 0.0, "base_lr": a.lr}]
    if mem_params:
        groups.append({"params": mem_params, "weight_decay": 0.0, "base_lr": a.lr_mem if a.lr_mem else a.lr})
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95))
    dense_params = [p for g in groups for p in g["params"]]
    B, T = a.batch, a.T
    n_steps = max(1, a.tokens // (B * T))
    warmup = max(1, min(a.warmup, n_steps // 5)) if a.warmup else 0
    eval_at = sorted({max(1, int(round(n_steps * f))) for f in (0.0625, 0.125, 0.25, 0.5, 0.75, 1.0)})
    ar = torch.arange(T, dtype=torch.int64, device=device)
    val_lo, test_lo = N_TRAIN, N_TRAIN + N_VAL
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    res = {"name": a.name, "arm": a.arm, "seed": a.seed, "config": vars(a).copy(), "n_params": int(n_params),
           "n_steps": int(n_steps), "tokens": int(n_steps * B * T), "orders": list(orders) if use_mem else [],
           "flops": analytic_flops_per_token(cfg, T, K) if a.arm != "memory" else None,
           "port": port, "device": str(device), "gpu": gpu, "curve": [], "torch": torch.__version__,
           "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    t_train = 0.0
    model.train()
    sync()
    t0 = time.perf_counter()
    for step in range(n_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, n_steps, g["base_lr"], warmup)
        pos0 = rng.integers(0, N_TRAIN - T - 1, size=B)        # same draws as memcore.train
        tpos = torch.from_numpy(pos0).to(device)[:, None] + 1 + ar[None, :]
        idx = xd[tpos - 1].long()
        y = xd[tpos].long()
        logits = model(idx, dmem.counts_at(tpos, loo=True)) if use_mem else model(idx)
        loss = F.cross_entropy(logits.view(-1, V_TEXT8), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip > 0:
            torch.nn.utils.clip_grad_norm_(dense_params, a.clip)
        opt.step()
        if (step + 1) in eval_at:
            sync()
            t_train += time.perf_counter() - t0
            vb = evaluate(model, dmem, xd, val_lo, a.val_chars, T, device)
            tl = loss.item() / LN2
            res["curve"].append({"step": step + 1, "tokens": (step + 1) * B * T, "train_s": round(t_train, 2),
                                 "train_loss_bpc": tl, "val_bpc": vb})
            if not a.quiet:
                print(f"[{a.name}] step {step + 1}/{n_steps} tok {(step + 1) * B * T / 1e6:.2f}M "
                      f"train {tl:.4f} val {vb:.4f} t {t_train:.0f}s", flush=True)
            sync()
            t0 = time.perf_counter()
    S = T // 2
    res.update({"train_seconds": t_train, "tok_per_s": n_steps * B * T / max(t_train, 1e-9),
                "val_bpc": evaluate(model, dmem, xd, val_lo, a.final_val_chars, T, device),
                "test_bpc": (evaluate(model, dmem, xd, test_lo, a.test_chars, T, device)
                             if a.test_chars > 0 else None),
                "val_chars": a.final_val_chars, "test_chars": a.test_chars,
                "val_scored": (a.final_val_chars // S) * S, "test_scored": (a.test_chars // S) * S,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%S")})
    if hasattr(model, "smooth"):
        sm = model.smooth
        res["smoother"] = {"d": torch.sigmoid(sm.d_raw).tolist(), "lam": (F.softplus(sm.lam_raw) + 1e-3).tolist()}
    if not a.no_save:
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        p = out / f"{a.name}.json"
        i = 1
        while p.exists():                                      # append-only: never overwrite a result
            p = out / f"{a.name}.r{i}.json"
            i += 1
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(res, indent=1), encoding="utf-8")
        os.replace(tmp, p)
        res["path"] = str(p)
    if not a.quiet:
        tb = "skipped" if res["test_bpc"] is None else f"{res['test_bpc']:.4f}"
        print(f"[{a.name}] DONE params {n_params} tokens {res['tokens'] / 1e6:.2f}M train {t_train:.0f}s "
              f"({res['tok_per_s']:.0f} tok/s) val {res['val_bpc']:.4f} test {tb}", flush=True)
    return res


def make_parser() -> argparse.ArgumentParser:
    p = _base_parser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def main(argv=None):
    a = make_parser().parse_args(argv)
    if a.emb_orders:
        raise SystemExit("learned context embeddings are not supported by train_gpu")
    if a.name is None:
        a.name = f"{a.arm}_d{a.d}L{a.layers}_tok{a.tokens // 1000}k_lr{a.lr:g}_s{a.seed}"
    return run(a)


if __name__ == "__main__":
    main()
