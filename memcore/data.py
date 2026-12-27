"""text8 loading with the standard 90M / 5M / 5M character split."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

V_TEXT8 = 27                      # ' ' -> 0, 'a'..'z' -> 1..26
N_TRAIN = 90_000_000
N_VAL = 5_000_000
N_TEST = 5_000_000

_REPO = Path(__file__).resolve().parent.parent
_DEFAULT_TEXT8 = _REPO / "results" / "blockdrift_PR-2026-09-03-07" / "corpora" / "text8"


def text8_path() -> Path:
    p = os.environ.get("MEMCORE_TEXT8")
    return Path(p) if p else _DEFAULT_TEXT8


def load_text8(path: str | os.PathLike | None = None) -> np.ndarray:
    """Return the full 100M-symbol stream as uint8 in [0, 27)."""
    path = Path(path) if path is not None else text8_path()
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size != 100_000_000:
        raise ValueError(f"text8 must be exactly 100,000,000 bytes, got {raw.size} at {path}")
    x = np.where(raw == 32, 0, raw - 96).astype(np.uint8)
    if x.max() >= V_TEXT8 or (raw != 32).sum() != ((raw >= 97) & (raw <= 122)).sum():
        raise ValueError("text8 contains bytes outside [a-z ]")
    return x


def splits() -> dict:
    """Half-open [lo, hi) TARGET-position ranges of the standard split."""
    return {
        "train": (0, N_TRAIN),
        "val": (N_TRAIN, N_TRAIN + N_VAL),
        "test": (N_TRAIN + N_VAL, N_TRAIN + N_VAL + N_TEST),
    }


def decode(x) -> str:
    return "".join(" " if int(c) == 0 else chr(int(c) + 96) for c in x)
