"""EXPLORATORY (LANE-EXPLORATORY): how much of the hybrid's gain over MEMORY-ONLY is just better MIXING?

MEMORY-ONLY mixes the K smoothed order-predictions with K context-free weights. The hybrid lets a
Transformer choose the weights per position (and add a residual). This probe replaces the Transformer
with mixers that cost ~nothing:
  profile : weights from a tiny MLP over the count profile [log(1+n_k), u_k]      (~1k FLOPs/token)
  ctx     : + weight tables looked up by the order-1 and order-2 context          (two table reads)
  bias    : + a per-symbol logit bias looked up by the order-2 context            (one table read)
No attention, no sequence model. Validation split only.

    python -m memcore.exp_mixer --kind profile --tokens 3000000
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from memcore.data import N_TRAIN, V_TEXT8, load_text8
from memcore.model import Smoother, _softplus_inv
from memcore.train import LANE_DIR, LN2, eval_starts, get_memory, lr_at, parse_orders


class MixerLM(nn.Module):
    def __init__(self, K: int, V: int, kind: str, hidden: int = 32):
        super().__init__()
        self.K, self.V, self.kind = K, V, kind
        self.smooth = Smoother(K, V)
        self.b = nn.Parameter(torch.full((K,), -5.0))
        with torch.no_grad():
            self.b[-1] = _softplus_inv(1.0)
        if kind in ("profile", "ctx", "bias"):
            self.mlp = nn.Sequential(nn.Linear(2 * K, hidden), nn.SiLU(), nn.Linear(hidden, K))
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)
        if kind in ("ctx", "bias"):
            self.w1 = nn.Embedding(V, K)
            self.w2 = nn.Embedding(V * V, K)
            nn.init.zeros_(self.w1.weight)
            nn.init.zeros_(self.w2.weight)
        if kind == "bias":
            self.bias2 = nn.Embedding(V * V, V)
            nn.init.zeros_(self.bias2.weight)

    def forward(self, counts, c1, c2):
        logp, n, u = self.smooth(counts)
        z = self.b
        if self.kind != "scalar":
            z = z + self.mlp(torch.cat([torch.log1p(n) * 0.25, u / self.V], -1))
        if self.kind in ("ctx", "bias"):
            z = z + self.w1(c1) + self.w2(c2)
        logits = (F.softplus(z).unsqueeze(-1) * logp).sum(-2)
        if self.kind == "bias":
            logits = logits + self.bias2(c2)
        return logits


def batch(mem, x, tpos, loo):
    counts = torch.from_numpy(mem.counts_at(x, tpos, loo=loo))
    p1 = x[tpos - 1].astype(np.int64)
    p2 = x[np.maximum(tpos - 2, 0)].astype(np.int64)
    return counts, torch.from_numpy(p1), torch.from_numpy(p1 + V_TEXT8 * p2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["scalar", "profile", "ctx", "bias"], default="profile")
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
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed * 1000 + 7)
    x = load_text8()
    mem = get_memory(x, parse_orders(a.orders), a.bits, verbose=False)
    model = MixerLM(mem.K, V_TEXT8, a.kind)
    memp = [p for n_, p in model.named_parameters() if n_.startswith("smooth.") or n_ == "b"]
    rest = [p for n_, p in model.named_parameters() if not (n_.startswith("smooth.") or n_ == "b")]
    groups = [{"params": memp, "base_lr": a.lr_mem}] + ([{"params": rest, "base_lr": a.lr}] if rest else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    B, T = 32, 256
    n_steps = a.tokens // (B * T)
    ar = np.arange(T, dtype=np.int64)
    t0 = time.perf_counter()
    for step in range(n_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, n_steps, g["base_lr"], 20)
        pos0 = rng.integers(0, N_TRAIN - T - 1, size=B)
        tpos = pos0[:, None] + 1 + ar[None, :]
        y = torch.from_numpy(x[tpos].astype(np.int64))
        logits = model(*batch(mem, x, tpos, True))
        loss = F.cross_entropy(logits.view(-1, V_TEXT8), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    t_train = time.perf_counter() - t0
    model.eval()
    S = T // 2
    tot, cnt = 0.0, 0
    with torch.no_grad():
        starts = eval_starts(N_TRAIN, a.val_chars, T)
        for i in range(0, len(starts), 128):
            tpos = starts[i:i + 128][:, None] + 1 + ar[None, :]
            y = torch.from_numpy(x[tpos[:, T - S:]].astype(np.int64))
            lp = F.log_softmax(model(*batch(mem, x, tpos, False))[:, T - S:, :].double(), -1)
            tot += float(-lp.gather(-1, y.unsqueeze(-1)).sum())
            cnt += y.numel()
    val = tot / cnt / LN2
    n_par = sum(p.numel() for p in model.parameters())
    res = {"lane": "EXPLORATORY", "what": "attention-free mixers over the count memory", "kind": a.kind,
           "n_params": n_par, "tokens": n_steps * B * T, "val_bpc": val, "val_chars": a.val_chars,
           "train_seconds": t_train, "seed": a.seed, "lr": a.lr, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out = LANE_DIR / "mixer"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"mixer_{a.kind}_tok{a.tokens // 1000}k_s{a.seed}.json"
    i = 1
    while p.exists():
        p = out / f"mixer_{a.kind}_tok{a.tokens // 1000}k_s{a.seed}.r{i}.json"
        i += 1
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
