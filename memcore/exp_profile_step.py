"""EXPLORATORY: where does a training step's time go, at 4 vs 8 threads? (timing only, no energy)

Splits one step of the energy-benchmark recipe (memcore/energy_bench.py) into: context hashing
(rows_at), table gather + leave-one-out (counts_at with precomputed rows), forward, backward, optimizer.
An arm name ending in "+fast" uses the fused memory port (memcore/fastport.py). Arms are interleaved
within each round (alternating order) so that the shared machine's load drift hits all arms alike;
the medians over rounds are reported.

    python -m memcore.exp_profile_step --arms hybrid_128x4,hybrid_128x4+fast,tf_128x4 --threads 4,8 --rounds 3
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

import memcore.fastport as fastport
from memcore.data import N_TRAIN, V_TEXT8, load_text8
from memcore.energy_bench import OUT, make_arm, pin
from memcore.train import get_memory

PARTS = ("rows", "gather", "fwd", "bwd", "opt")


class Prof:
    def __init__(self, model, mem, B, lr, x, seed=0):
        self.model, self.mem, self.B, self.x = model, mem, B, x
        self.rng = np.random.default_rng(seed)
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95))
        self.ar = np.arange(256, dtype=np.int64)

    def run(self, steps):
        acc = dict.fromkeys(PARTS, 0.0)
        x, mem = self.x, self.mem
        for _ in range(steps):
            tpos = self.rng.integers(0, N_TRAIN - 257, size=self.B)[:, None] + 1 + self.ar[None, :]
            idx = torch.from_numpy(x[tpos - 1].astype(np.int64))
            y = torch.from_numpy(x[tpos].astype(np.int64))
            t0 = time.perf_counter()
            rows = mem.rows_at(x, tpos) if mem is not None else None
            t1 = time.perf_counter()
            counts = torch.from_numpy(mem.counts_at(x, tpos, loo=True, rows=rows)) if mem is not None else None
            t2 = time.perf_counter()
            logits = self.model(idx, counts) if mem is not None else self.model(idx)
            loss = F.cross_entropy(logits.view(-1, V_TEXT8), y.view(-1))
            t3 = time.perf_counter()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            t4 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            t5 = time.perf_counter()
            for k, v in zip(PARTS, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
                acc[k] += v
        return {k: 1000 * v / steps for k, v in acc.items()}


def build(arm, mem, x):
    base, fast = (arm[:-5], True) if arm.endswith("+fast") else (arm, False)
    if fast:
        fastport.install()
    try:
        m, mm, B, lr = make_arm(base, mem)
    finally:
        fastport.uninstall()
    return Prof(m, mm, B, lr, x)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="hybrid_128x4,hybrid_128x4+fast,memory_only,memory_only+fast,tf_128x4")
    ap.add_argument("--threads", default="4,8")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", default="profile_step")
    a = ap.parse_args(argv)
    x = load_text8()
    mem = get_memory(x, tuple(range(1, 9)), 22, verbose=False)
    arms = a.arms.split(",")
    res = {"lane": "EXPLORATORY", "unit": "ms per step (median over rounds)", "rows": [], "raw": []}
    for th in (int(t) for t in a.threads.split(",")):
        pin(th)
        profs = {arm: build(arm, mem, x) for arm in arms}
        for p in profs.values():
            p.run(3)                                               # warm-up
        raw = {arm: [] for arm in arms}
        for r in range(a.rounds):
            for arm in (arms if r % 2 == 0 else arms[::-1]):
                raw[arm].append(profs[arm].run(a.steps))
        for arm in arms:
            med = {k: statistics.median(d[k] for d in raw[arm]) for k in PARTS}
            med["total"] = statistics.median(sum(d.values()) for d in raw[arm])
            med.update(arm=arm, threads=th)
            res["rows"].append(med)
            res["raw"].append({"arm": arm, "threads": th, "rounds": raw[arm]})
            print(f"thr {th} {arm:18s} " + " ".join(f"{k} {med[k]:6.1f}" for k in PARTS + ("total",)), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.out}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
