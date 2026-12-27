"""Generation-quality evaluation for MemCore (pre-registration PR-2026-11-14-01).

Pipeline (each step writes files; nothing is overwritten):

    python -m memcore.gen_eval prompts                      # fixed test-split prompts + real continuations
    python -m memcore.gen_eval generate --models tf_8M,hybrid_8M --temps 0.8
    python -m memcore.gen_eval metrics                      # objective metrics for every generation file
    python -m memcore.gen_eval judge-items                  # blinded, order-swapped pairs for the judges
    python -m memcore.gen_verdict                           # (separate module) bars from metrics + judgments

Prompts come from the TEST split (never trained on). Each prompt is P=128 characters starting at a word
boundary; the real text that follows it (G=320 characters) is the human reference. Every model continues
every prompt for G characters with the same sampler (temperature, seed). The reference continuation is
never shown to any model.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from memcore.data import N_TEST, N_TRAIN, N_VAL, decode, load_text8, text8_path
from memcore.train import CACHE_DIR

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "memcore_gen_PR-2026-11-14-01"
CKPT = REPO / "results" / "memcore_PR-2026-11-13-01" / "ckpt"

P_LEN, G_LEN, N_PROMPTS = 128, 320, 160
SAMPLER_SEED = 20261114
MODELS = {                                           # name -> checkpoint (all seed 1 of the registered ladder)
    "tf_2M": "tf_128x4_2M_s1.pt", "tf_8M": "tf_128x4_8M_s1.pt", "tf_32M": "tf_128x4_32M_s1.pt",
    "memory": "memory_only_s1.pt",
    "hybrid_2M": "hybrid_128x4_2M_s1.pt", "hybrid_8M": "hybrid_128x4_8M_s1.pt",
    "hybrid_32M": "hybrid_128x4_32M_s1.pt",
}
# judged comparisons: (key, system X, system Y). X is the system the bar is about.
COMPARISONS = [("G1", "hybrid_8M", "tf_8M"), ("G2", "hybrid_8M", "tf_32M"), ("R1", "hybrid_8M", "memory"),
               ("V", "real", "tf_32M"), ("R2", "real", "hybrid_8M")]
N_AGENTS = 10                                         # 5 agents per presentation order
TAIL = 96                                             # prompt characters shown to the judge


# ------------------------------------------------------------------ prompts
def select_prompts(x: np.ndarray, n: int = N_PROMPTS, p_len: int = P_LEN, g_len: int = G_LEN):
    lo = N_TRAIN + N_VAL
    hi = N_TRAIN + N_VAL + N_TEST - p_len - g_len - 256
    starts = []
    for s in np.linspace(lo, hi, n).astype(np.int64):
        j = int(s)
        while x[j] != 0:                              # move to the next space ...
            j += 1
        starts.append(j + 1)                          # ... the prompt starts at a word
    starts = np.asarray(starts, dtype=np.int64)
    assert starts.min() >= lo and (starts + p_len + g_len).max() <= N_TRAIN + N_VAL + N_TEST
    prompts = np.stack([x[s:s + p_len] for s in starts])
    refs = np.stack([x[s + p_len:s + p_len + g_len] for s in starts])
    return starts, prompts, refs


# --------------------------------------------------------------- generation
def window_inputs(buf: np.ndarray, base: np.ndarray, i: int, T: int):
    """Target-event positions and input ids for predicting stream index i of every row.
    Same windowing as memcore.sample.generate: targets (i-w+1 .. i), inputs one step earlier, w=min(i,T)."""
    w = min(i, T)
    tpos = base[:, None] + np.arange(i - w + 1, i + 1, dtype=np.int64)[None, :]
    return tpos, torch.from_numpy(buf[tpos - 1].astype(np.int64))


@torch.inference_mode()
def next_logits(model, mem, buf, base, i, T):
    tpos, idx = window_inputs(buf, base, i, T)
    if mem is not None:
        return model(idx, torch.from_numpy(mem.counts_at(buf, tpos)))[:, -1]
    return model(idx)[:, -1]


@torch.inference_mode()
def generate(model, mem, prompts: np.ndarray, g_len: int, T: int, temperature: float, seed: int,
             chunk: int = 40) -> np.ndarray:
    """Continue every prompt for g_len symbols. Rows live in one flat buffer separated by 8 zero
    symbols, so a row's order-<=8 contexts never read another row: they read zeros, exactly like the
    start of a single stream (memcore.memory.rows_at maps positions < 0 to symbol 0)."""
    model.eval()
    n_all, p_len = prompts.shape
    L = p_len + g_len
    stride = L + 8
    out = np.zeros((n_all, g_len), dtype=np.uint8)
    # One uniform per (prompt, step), drawn up front: a row's samples do not depend on batching, and
    # every model sees the same random numbers for the same prompt (common random numbers).
    U = np.random.default_rng(seed).random((n_all, g_len))
    for c0 in range(0, n_all, chunk):
        pr = prompts[c0:c0 + chunk]
        n = len(pr)
        buf = np.zeros(n * stride, dtype=np.uint8)
        base = np.arange(n, dtype=np.int64) * stride + 8
        for b in range(n):
            buf[base[b]:base[b] + p_len] = pr[b]
        for i in range(p_len, L):
            logits = next_logits(model, mem, buf, base, i, T)
            cdf = torch.softmax(logits.double() / temperature, dim=-1).cumsum(-1).numpy()
            u = U[c0:c0 + n, i - p_len][:, None] * cdf[:, -1:]
            buf[base + i] = np.minimum((cdf < u).sum(-1), cdf.shape[1] - 1).astype(np.uint8)
        for b in range(n):
            out[c0 + b] = buf[base[b] + p_len:base[b] + L]
    return out


# ----------------------------------------------------------------- metrics
_H = np.uint64(0x9E3779B97F4A7C15)


def hash_ngrams(ids: np.ndarray, n: int) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.int64)
    m = len(ids) - n + 1
    if m <= 0:
        return np.zeros(0, dtype=np.uint64)
    u = ids.astype(np.uint64)
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            h = h * _H + (u[k:k + m] + np.uint64(1))
        h = h ^ (h >> np.uint64(31))
    return h


def continuation_words(text: str) -> list:
    """Complete words of a continuation: drop the first piece (may finish the prompt's last word) and
    the last piece (may be cut off). Applied identically to models and to the human reference."""
    parts = text.split(" ")
    return [w for w in parts[1:-1] if w]


class TrainStats:
    """Word statistics of the TRAIN split only: vocabulary (ids by frequency) and the set of word 8-grams."""

    def __init__(self, words: list, counts: np.ndarray, ng8: np.ndarray):
        self.words, self.counts, self.ng8 = words, counts, ng8
        self.index = {w: i for i, w in enumerate(words)}
        self.n_valid = int((counts >= 2).sum())       # ids are sorted by count, so valid = id < n_valid

    @classmethod
    def build_or_load(cls, cache: Path | None = None) -> "TrainStats":
        cache = cache or (CACHE_DIR / "gen_train_stats")
        if (cache / "ng8.npy").exists():
            words = (cache / "words.txt").read_text(encoding="ascii").split("\n")
            return cls(words, np.load(cache / "counts.npy"), np.load(cache / "ng8.npy"))
        raw = np.fromfile(text8_path(), dtype=np.uint8, count=N_TRAIN).tobytes().decode("ascii")
        toks = raw.split()
        cnt = Counter(toks)
        words = [w for w, _ in sorted(cnt.items(), key=lambda t: (-t[1], t[0]))]
        counts = np.array([cnt[w] for w in words], dtype=np.int64)
        index = {w: i for i, w in enumerate(words)}
        ids = np.fromiter((index[w] for w in toks), dtype=np.int64, count=len(toks))
        ng8 = np.unique(hash_ngrams(ids, 8))
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "words.txt").write_text("\n".join(words), encoding="ascii")
        np.save(cache / "counts.npy", counts)
        np.save(cache / "ng8.npy", ng8)
        return cls(words, counts, ng8)

    def ids(self, words: list) -> np.ndarray:
        return np.array([self.index.get(w, -1) for w in words], dtype=np.int64)

    def in_train_8grams(self, ids: np.ndarray) -> np.ndarray:
        h = hash_ngrams(ids, 8)
        if len(h) == 0:
            return np.zeros(0, dtype=bool)
        j = np.searchsorted(self.ng8, h)
        j = np.minimum(j, len(self.ng8) - 1)
        hit = self.ng8[j] == h
        has_unk = np.convolve((ids < 0).astype(np.int64), np.ones(8, dtype=np.int64), "valid") > 0
        return hit & ~has_unk


def sample_metrics(text: str, st: TrainStats) -> dict:
    words = continuation_words(text)
    ids = st.ids(words)
    valid = (ids >= 0) & (ids < st.n_valid)
    half = len(words) // 2
    in8 = st.in_train_8grams(ids)
    run = best = 0
    for v in in8:
        run = run + 1 if v else 0
        best = max(best, run)
    tri = [tuple(words[k:k + 3]) for k in range(len(words) - 2)]
    return {"n_words": len(words),
            "valid_words": int(valid.sum()),
            "valid_first_half": int(valid[:half].sum()), "n_first_half": half,
            "valid_second_half": int(valid[half:].sum()), "n_second_half": len(words) - half,
            "n_8grams": int(len(in8)), "copied_8grams": int(in8.sum()),
            "longest_copied_words": (best + 7) if best > 0 else 0,
            "n_3grams": len(tri), "repeated_3grams": len(tri) - len(set(tri))}


# -------------------------------------------------------------- judge items
def prompt_tail(prompt_text: str, tail: int = TAIL) -> str:
    s = prompt_text[-tail:]
    k = s.find(" ")
    return s[k + 1:] if 0 <= k < len(s) - 1 else s


def build_judge_items(prompt_texts: list, texts: dict, judged: list, comparisons=COMPARISONS,
                      n_agents: int = N_AGENTS) -> tuple:
    """Blinded A/B items. Every (prompt, comparison) pair is shown twice, once in each order, to agents
    of different halves; inside a half, a prompt's comparisons go to different agents, so no agent sees
    the same prompt twice. Returns (batches[agent] = list of items, key[id] = unblinding record)."""
    half = n_agents // 2
    assert len(comparisons) <= half
    batches = [[] for _ in range(n_agents)]
    key = {}
    for p in judged:
        for ci, (cname, x_sys, y_sys) in enumerate(comparisons):
            for order in (0, 1):
                a_sys, b_sys = (x_sys, y_sys) if order == 0 else (y_sys, x_sys)
                agent = order * half + (p + ci) % half
                iid = f"{p:03d}{ci}{order}"
                rng = np.random.default_rng(int(iid) * 7919 + 17)
                iid = "".join("abcdefghjkmnpqrstuvwxyz"[k] for k in rng.integers(0, 23, size=6))
                batches[agent].append({"id": iid, "prompt": prompt_tail(prompt_texts[p]),
                                       "A": texts[a_sys][p], "B": texts[b_sys][p]})
                key[iid] = {"prompt": p, "comparison": cname, "order": order, "A": a_sys, "B": b_sys,
                            "agent": agent}
    assert len(key) == sum(len(b) for b in batches), "item id collision"
    for k, b in enumerate(batches):
        rng = np.random.default_rng(1000 + k)
        perm = rng.permutation(len(b))
        batches[k] = [b[j] for j in perm]
    return batches, key


# --------------------------------------------------------------------- CLI
def _load_prompts():
    z = np.load(OUT / "prompts.npz")
    return z["starts"], z["prompts"], z["refs"]


def cmd_prompts(a):
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "prompts.npz").exists(), "prompts are fixed once; refusing to overwrite"
    x = load_text8()
    starts, prompts, refs = select_prompts(x)
    np.savez(OUT / "prompts.npz", starts=starts, prompts=prompts, refs=refs)
    print(f"{len(starts)} prompts, first at {starts[0]}, last at {starts[-1]}")


def cmd_generate(a):
    from memcore.evalckpt import load as load_ckpt
    torch.set_num_threads(a.threads)
    x = load_text8()
    _, prompts, _ = _load_prompts()
    gdir = OUT / "generations"
    gdir.mkdir(parents=True, exist_ok=True)
    for name in a.models.split(","):
        model, mem, T, arm = load_ckpt(str(CKPT / MODELS[name]), x)
        for temp in (float(t) for t in a.temps.split(",")):
            p = gdir / f"{name}_T{temp:g}.npy"
            if p.exists():
                print("exists, skipped:", p.name, flush=True)
                continue
            t0 = time.perf_counter()
            g = generate(model, mem, prompts, G_LEN, T, temp, SAMPLER_SEED)
            np.save(p, g)
            (gdir / f"{name}_T{temp:g}.json").write_text(json.dumps(
                {"model": name, "ckpt": MODELS[name], "arm": arm, "temperature": temp, "seed": SAMPLER_SEED,
                 "n_prompts": int(len(prompts)), "g_len": G_LEN, "seconds": time.perf_counter() - t0,
                 "threads": a.threads, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1), encoding="utf-8")
            print(f"{name} T={temp:g}: {time.perf_counter() - t0:.0f}s | {decode(g[0][:90])}", flush=True)


def cmd_metrics(a):
    st = TrainStats.build_or_load()
    _, prompts, refs = _load_prompts()
    systems = {"real": refs}
    for p in sorted((OUT / "generations").glob("*.npy")):
        systems[p.stem] = np.load(p)
    res = {}
    for name, arr in systems.items():
        res[name] = [sample_metrics(decode(row), st) for row in arr]
    (OUT / "metrics_per_sample.json").write_text(json.dumps(res), encoding="utf-8")
    for name, rows in res.items():
        tot = lambda k: sum(r[k] for r in rows)  # noqa: E731
        print(f"{name:16s} words {tot('n_words'):6d} valid {tot('valid_words') / max(1, tot('n_words')):.3f} "
              f"copied8 {tot('copied_8grams') / max(1, tot('n_8grams')):.3f} "
              f"rep3 {tot('repeated_3grams') / max(1, tot('n_3grams')):.3f}")


def cmd_judge_items(a):
    _, prompts, refs = _load_prompts()
    texts = {"real": [decode(r) for r in refs]}
    for _, x_sys, y_sys in COMPARISONS:
        for s in (x_sys, y_sys):
            if s not in texts:
                texts[s] = [decode(r) for r in np.load(OUT / "generations" / f"{s}_T0.8.npy")]
    judged = list(range(0, N_PROMPTS, 2))             # every second prompt: 80, spread over the test split
    batches, key = build_judge_items([decode(p) for p in prompts], texts, judged)
    jdir = OUT / "judge"
    jdir.mkdir(parents=True, exist_ok=True)
    for k, b in enumerate(batches):
        (jdir / f"batch_{k:02d}.json").write_text(json.dumps(b, indent=1), encoding="utf-8")
    pdir = OUT / "private"
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "judge_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(key)} items in {len(batches)} batches of {[len(b) for b in batches]}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prompts")
    g = sub.add_parser("generate")
    g.add_argument("--models", required=True)
    g.add_argument("--temps", default="0.8")
    g.add_argument("--threads", type=int, default=4)
    sub.add_parser("metrics")
    sub.add_parser("judge-items")
    a = ap.parse_args(argv)
    {"prompts": cmd_prompts, "generate": cmd_generate, "metrics": cmd_metrics,
     "judge-items": cmd_judge_items}[a.cmd](a)


if __name__ == "__main__":
    main()
