"""Online (prequential) evaluation: the memory keeps LEARNING during evaluation — by counting.

Protocol: the held-out stream is processed in order. Each batch of targets is first PREDICTED with the
memory as it stands, then those events are counted into the memory (no gradients, no forgetting).
So every prediction uses only the training split plus held-out symbols strictly before it — the
standard prequential / dynamic-evaluation setting, here at zero gradient cost.

    python -m memcore.online --ckpt <hybrid-or-memory ckpt> --split test --chars 1000000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from memcore.data import N_TEST, N_TRAIN, N_VAL, V_TEXT8, load_text8
from memcore.memory import CountMemory
from memcore.model import MemCoreLM, MemoryOnlyLM, TFConfig
from memcore.train import LANE_DIR, LN2, eval_starts, evaluate, get_memory


@torch.no_grad()
def evaluate_online(model, mem: CountMemory, x: np.ndarray, lo: int, n_chars: int, T: int, batch: int = 16):
    """Returns (bpc, seconds spent counting). `mem` must be a private, writable memory holding the
    train split only on entry; on exit it additionally holds the events [lo, lo + scored)."""
    assert mem.ranges == [(0, N_TRAIN)], "online evaluation must start from a train-only memory"
    model.eval()
    S = T // 2
    starts = eval_starts(lo, n_chars, T)
    n_win = len(starts)
    ar = np.arange(T, dtype=np.int64)
    tot, cnt, t_count = 0.0, 0, 0.0
    for i in range(0, n_win, batch):
        st = starts[i:i + batch]
        a_, b_ = lo + i * S, lo + min(n_win, i + batch) * S          # targets scored by this batch
        assert not mem.covers(a_, 10 ** 12), "a target at or after the current batch is already in the memory"
        tpos = st[:, None] + 1 + ar[None, :]
        counted = (tpos < N_TRAIN) | ((tpos >= lo) & (tpos < a_))   # events already in the memory -> LOO
        idx = torch.from_numpy(x[tpos - 1].astype(np.int64))
        y = torch.from_numpy(x[tpos[:, T - S:]].astype(np.int64))
        counts = torch.from_numpy(mem.counts_at(x, tpos, loo=counted))
        logits = model(idx, counts)
        lp = F.log_softmax(logits[:, T - S:, :].double(), dim=-1)
        tot += float(-lp.gather(-1, y.unsqueeze(-1)).sum())
        cnt += y.numel()
        t0 = time.perf_counter()
        mem.add_stream(x, a_, b_)                                    # learn what was just predicted
        t_count += time.perf_counter() - t0
    return tot / cnt / LN2, t_count


def load_any(path: str, x: np.ndarray, private: bool):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["arm"] in ("hybrid", "memory"), "online evaluation needs a memory arm"
    mem = get_memory(x, tuple(ck["orders"]), ck["bits"], ck["count_dtype"], mmap=not private, verbose=False)
    if private:                                                       # writable private copy in RAM
        for k in mem.orders:
            mem.tables[k] = np.array(mem.tables[k])
    c = ck["cfg"]
    if ck["arm"] == "memory":
        model = MemoryOnlyLM(mem.K, V_TEXT8)
    else:
        cfg = TFConfig(vocab=V_TEXT8, d_model=c["d"], n_layers=c["layers"], n_heads=c["heads"], max_len=c["T"], rope=True)
        model = MemCoreLM(cfg, K=mem.K)
    model.load_state_dict(ck["state_dict"])
    return model, mem, c["T"], ck["arm"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--chars", type=int, default=1_000_000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out_dir", default=str(LANE_DIR / "online"))
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    x = load_text8()
    lo = N_TRAIN if a.split == "val" else N_TRAIN + N_VAL
    assert lo + a.chars <= N_TRAIN + N_VAL + N_TEST
    model, mem, T, arm = load_any(a.ckpt, x, private=True)
    static = evaluate(model, mem, x, lo, a.chars, T)
    t0 = time.perf_counter()
    online, t_count = evaluate_online(model, mem, x, lo, a.chars, T, a.batch)
    res = {"ckpt": a.ckpt, "arm": arm, "split": a.split, "chars": a.chars, "update_every_chars": a.batch * (T // 2),
           "static_bpc": static, "online_bpc": online, "gain_bpc": static - online,
           "online_eval_seconds": time.perf_counter() - t0, "counting_seconds": t_count,
           "gradient_steps_used_for_adaptation": 0,
           "events_counted_online": int(sum(b - a for a, b in mem.ranges[1:])),
           "online_updates": len(mem.ranges) - 1,
           "memory_ranges_first3_and_last": [list(r) for r in mem.ranges][:3] + [list(mem.ranges[-1])],
           "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"online_{Path(a.ckpt).stem}_{a.split}{a.chars}.json"
    i = 1
    while p.exists():
        p = out / f"online_{Path(a.ckpt).stem}_{a.split}{a.chars}.r{i}.json"
        i += 1
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
