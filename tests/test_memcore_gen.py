"""Invariants of the generation-quality evaluation (PR-2026-11-14-01). Synthetic data, CPU, seconds."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memcore.gen_eval import (COMPARISONS, TrainStats, build_judge_items, continuation_words,  # noqa: E402
                              generate, hash_ngrams, next_logits, sample_metrics, select_prompts)
from memcore.gen_verdict import binom_sf_half, clopper_pearson, judged_outcomes  # noqa: E402
from memcore.memory import CountMemory  # noqa: E402
from memcore.model import MemCoreLM, MemoryOnlyLM, TFConfig  # noqa: E402

V = 27


def _stream(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    words = [rng.integers(1, V, size=rng.integers(2, 7)).astype(np.uint8) for _ in range(40)]
    out = []
    while sum(len(w) + 1 for w in out) < n:
        out.append(words[rng.integers(0, len(words))])
    return np.ascontiguousarray(np.concatenate([np.concatenate([w, np.zeros(1, np.uint8)]) for w in out])[:n])


def _models(mem):
    torch.manual_seed(0)
    cfg = TFConfig(vocab=V, d_model=32, n_layers=2, n_heads=4, max_len=64, rope=True)
    out = {"tf": (MemCoreLM(cfg, K=0), None), "hybrid": (MemCoreLM(cfg, K=mem.K), mem),
           "memory": (MemoryOnlyLM(mem.K, V), mem)}
    for m, _ in out.values():
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.05)
        m.eval()
    return out


def test_batched_logits_equal_single_stream_logits():
    """The flat multi-row buffer must give exactly the logits of each row run on its own stream."""
    x = _stream()
    mem = CountMemory(V, (1, 2, 3, 5, 8), direct_max=3, bits=14)
    mem.add_stream(x, 0, 4000)
    T, P = 48, 30
    rows = np.stack([x[4100 + 97 * r:4100 + 97 * r + P + 20] for r in range(3)])
    for name, (model, m) in _models(mem).items():
        stride = P + 20 + 8
        buf = np.zeros(3 * stride, np.uint8)
        base = np.arange(3, dtype=np.int64) * stride + 8
        for b in range(3):
            buf[base[b]:base[b] + P + 20] = rows[b]
        for i in (5, P, P + 19):                       # short window, prompt end, window longer than prompt
            got = next_logits(model, m, buf, base, i, T)
            for b in range(3):
                s = rows[b]
                lo = max(0, i - T)
                tpos = np.arange(lo + 1, i + 1)[None, :]
                idx = torch.from_numpy(s[tpos - 1].astype(np.int64))
                with torch.no_grad():
                    if m is not None:
                        want = model(idx, torch.from_numpy(m.counts_at(s, tpos)))[0, -1]
                    else:
                        want = model(idx)[0, -1]
                assert torch.allclose(got[b], want, atol=1e-5), (name, i, b)


def test_generation_is_causal_and_ignores_other_rows():
    x = _stream()
    mem = CountMemory(V, (1, 2, 3, 5, 8), direct_max=3, bits=14)
    mem.add_stream(x, 0, 4000)
    model, m = _models(mem)["hybrid"]
    prompts = np.stack([x[4100 + 50 * r:4100 + 50 * r + 24] for r in range(4)])
    a = generate(model, m, prompts, 16, 48, 0.8, seed=3, chunk=4)
    assert a.shape == (4, 16) and a.max() < V
    b = generate(model, m, prompts, 16, 48, 0.8, seed=3, chunk=1)
    assert np.array_equal(a, b)                       # batching never changes what a row generates
    c = generate(model, m, prompts, 16, 48, 0.8, seed=4, chunk=4)
    assert not np.array_equal(a, c)                   # ... while the seed does


def test_inverse_cdf_sampler_matches_the_distribution():
    """Empirical frequencies of the per-row inverse-CDF sampler match softmax(logits / temperature)."""
    from memcore import gen_eval
    torch.manual_seed(1)
    logits = torch.randn(V)

    class Fixed(torch.nn.Module):
        def forward(self, idx):
            return logits.expand(idx.shape[0], idx.shape[1], V)

    prompts = np.zeros((4000, 4), np.uint8)
    g = gen_eval.generate(Fixed(), None, prompts, 1, 8, 0.8, seed=0, chunk=4000)
    freq = np.bincount(g[:, 0], minlength=V) / len(g)
    want = torch.softmax(logits.double() / 0.8, -1).numpy()
    assert np.abs(freq - want).max() < 0.02


def test_prompt_selection_is_test_split_and_word_aligned():
    from memcore.data import N_TRAIN, N_VAL
    x = np.zeros(100_000_000, np.uint8)
    rng = np.random.default_rng(0)
    x[95_000_000:] = rng.integers(0, 27, size=5_000_000)
    starts, prompts, refs = select_prompts(x, n=20)
    assert starts.min() >= N_TRAIN + N_VAL
    assert all(x[s - 1] == 0 for s in starts)          # every prompt starts right after a space
    for s, p, r in zip(starts, prompts, refs):
        assert np.array_equal(p, x[s:s + 128]) and np.array_equal(r, x[s + 128:s + 448])


def test_continuation_words_drop_partial_ends():
    assert continuation_words("ing the cat sat on the ma") == ["the", "cat", "sat", "on", "the"]
    assert continuation_words(" the cat  sat ") == ["the", "cat", "sat"]
    assert continuation_words("abc") == []


def test_copy_and_repetition_metrics():
    words = "a b c d e f g h i j k l".split()
    train_ids = np.arange(12)
    st = TrainStats(words, np.array([5] * 10 + [1, 1]), np.unique(hash_ngrams(train_ids, 8)))
    m = sample_metrics("x a b c d e f g h i j z q", st)        # 10 known words then unknown z
    assert m["n_words"] == 11 and m["valid_words"] == 10       # z unknown; j is valid (count 5)
    assert m["n_8grams"] == 4 and m["copied_8grams"] == 3      # a..h, b..i, c..j copied; d..z not
    assert m["longest_copied_words"] == 10
    r = sample_metrics("x a b c a b c a b c y", st)
    assert r["copied_8grams"] == 0 and r["repeated_3grams"] == 4   # (a b c) x3, (b c a) x2, (c a b) x2 -> 7-3


def test_judge_items_are_blind_balanced_and_unblindable():
    n = 10
    texts = {s: [f"{s} text {p}" for p in range(n)] for c in COMPARISONS for s in c[1:]}
    prompts = [f"prompt number {p} " * 10 for p in range(n)]
    judged = list(range(0, n, 2))
    batches, key = build_judge_items(prompts, texts, judged)
    assert len(batches) == 10 and all(len(b) == len(judged) for b in batches)
    for b in batches:
        assert len({key[it["id"]]["prompt"] for it in b}) == len(b)        # a prompt at most once per agent
        for it in b:
            assert set(it) == {"id", "prompt", "A", "B"}                 # no system names in the item
            k = key[it["id"]]
            assert it["A"] == texts[k["A"]][k["prompt"]] and it["B"] == texts[k["B"]][k["prompt"]]
    for p in judged:
        for cname, x_sys, y_sys in COMPARISONS:
            ks = [k for k in key.values() if k["prompt"] == p and k["comparison"] == cname]
            assert sorted((k["A"], k["B"]) for k in ks) == sorted([(x_sys, y_sys), (y_sys, x_sys)])
            assert (ks[0]["agent"] < 5) != (ks[1]["agent"] < 5)           # the two orders: different halves


def test_judged_outcomes_cancel_position_bias():
    key = {"a": {"prompt": 0, "comparison": "G1", "A": "hybrid_8M", "B": "tf_8M"},
           "b": {"prompt": 0, "comparison": "G1", "A": "tf_8M", "B": "hybrid_8M"},
           "c": {"prompt": 1, "comparison": "G1", "A": "hybrid_8M", "B": "tf_8M"},
           "d": {"prompt": 1, "comparison": "G1", "A": "tf_8M", "B": "hybrid_8M"}}
    out, cons, missing = judged_outcomes({"a": "A", "b": "A", "c": "A", "d": "B"}, key)
    assert out["G1"] == [(0, 0), (1, 2)]               # always-A judge on prompt 0 -> tie; prompt 1 -> hybrid
    assert cons["G1"] == {"pairs_with_two_non_tie": 2, "same_system_both_orders": 1} and missing == []


def test_exact_binomial_helpers():
    assert abs(binom_sf_half(5, 5) - 1 / 32) < 1e-12 and binom_sf_half(0, 5) == 1.0
    lo, hi = clopper_pearson(7, 10)
    assert abs(lo - 0.3475) < 2e-3 and abs(hi - 0.9333) < 2e-3            # standard table values
