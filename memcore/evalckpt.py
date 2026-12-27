"""Re-evaluate saved checkpoints on a larger held-out range (robustness of the registered 1M-char metric).

    python -m memcore.evalckpt --ckpt a.pt b.pt --split test --chars 5000000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from memcore.data import N_TEST, N_TRAIN, N_VAL, V_TEXT8, load_text8
from memcore.model import MemCoreLM, MemoryOnlyLM, TFConfig
from memcore.train import LANE_DIR, evaluate, get_memory


def load(path: str, x):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mem = None
    if ck["arm"] in ("hybrid", "memory"):
        mem = get_memory(x, tuple(ck["orders"]), ck["bits"], ck["count_dtype"], verbose=False)
    c = ck["cfg"]
    if ck["arm"] == "memory":
        model = MemoryOnlyLM(mem.K, V_TEXT8)
    else:
        cfg = TFConfig(vocab=V_TEXT8, d_model=c["d"], n_layers=c["layers"], n_heads=c["heads"], max_len=c["T"], rope=True)
        model = MemCoreLM(cfg, K=mem.K if mem is not None else 0)
    model.load_state_dict(ck["state_dict"])
    return model, mem, c["T"], ck["arm"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--chars", type=int, default=N_TEST)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(LANE_DIR / "fulltest"))
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    x = load_text8()
    lo = N_TRAIN if a.split == "val" else N_TRAIN + N_VAL
    assert lo + a.chars <= N_TRAIN + N_VAL + N_TEST
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in a.ckpt:
        model, mem, T, arm = load(path, x)
        t0 = time.perf_counter()
        bpc = evaluate(model, mem, x, lo, a.chars, T)
        res = {"ckpt": path, "arm": arm, "split": a.split, "chars": a.chars, "scored": (a.chars // (T // 2)) * (T // 2),
               "bpc": bpc, "eval_seconds": time.perf_counter() - t0, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
        p = out / f"{Path(path).stem}_{a.split}{a.chars}.json"
        i = 1
        while p.exists():
            p = out / f"{Path(path).stem}_{a.split}{a.chars}.r{i}.json"
            i += 1
        p.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps(res))


if __name__ == "__main__":
    main()
