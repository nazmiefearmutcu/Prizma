"""Generate text from a saved MemCore checkpoint (tf or hybrid arm) so the difference is visible.

    python -m memcore.sample --ckpt results/exploratory/memcore_2026-11-13/ckpt/<name>.pt --prompt "the history of " --n 400
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from memcore.data import V_TEXT8, decode, load_text8
from memcore.model import MemCoreLM, TFConfig
from memcore.train import get_memory


def encode(s: str) -> np.ndarray:
    out = []
    for ch in s.lower():
        if ch == " ":
            out.append(0)
        elif "a" <= ch <= "z":
            out.append(ord(ch) - 96)
    return np.asarray(out, dtype=np.uint8)


def load_ckpt(path: str, x: np.ndarray | None = None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ck["cfg"]
    cfg = TFConfig(vocab=V_TEXT8, d_model=c["d"], n_layers=c["layers"], n_heads=c["heads"], max_len=c["T"], rope=True)
    mem = None
    if ck["arm"] == "hybrid":
        if x is None:
            x = load_text8()
        mem = get_memory(x, tuple(ck["orders"]), ck["bits"], ck["count_dtype"], verbose=False)
    model = MemCoreLM(cfg, K=mem.K if mem is not None else 0)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, mem, c["T"]


@torch.no_grad()
def generate(model, mem, prompt: np.ndarray, n_new: int, T: int, temperature: float = 0.8, seed: int = 0) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    stream = np.zeros(len(prompt) + n_new, dtype=np.uint8)
    stream[: len(prompt)] = prompt
    for i in range(len(prompt), len(prompt) + n_new):
        lo = max(0, i - T)
        tpos = np.arange(lo + 1, i + 1, dtype=np.int64)[None, :]      # target events for inputs stream[lo .. i-1]
        idx = torch.from_numpy(stream[tpos - 1].astype(np.int64))
        if mem is not None:
            logits = model(idx, torch.from_numpy(mem.counts_at(stream, tpos, loo=False)))
        else:
            logits = model(idx)
        p = torch.softmax(logits[0, -1].double() / temperature, dim=-1)
        stream[i] = int(torch.multinomial(p, 1, generator=g))
    return stream


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default="the history of ")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    model, mem, T = load_ckpt(a.ckpt)
    out = generate(model, mem, encode(a.prompt), a.n, T, a.temperature, a.seed)
    sys.stdout.write(decode(out) + "\n")


if __name__ == "__main__":
    main()
