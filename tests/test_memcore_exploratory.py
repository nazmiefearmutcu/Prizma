"""Invariants of the EXPLORATORY MemCore extensions (word-aware contexts). Synthetic data, seconds."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memcore.exp_wordctx import W1, W2, WordCountMemory, word_parts, word_rows  # noqa: E402

V = 27


def _text(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    words = [rng.integers(1, V, size=rng.integers(1, 8)).astype(np.uint8) for _ in range(30)]
    out = []
    while sum(len(w) + 1 for w in out) < n + 10:
        out.append(words[rng.integers(0, len(words))])
    x = np.concatenate([np.concatenate([w, np.zeros(1, np.uint8)]) for w in out])[:n]
    x[:3] = [5, 7, 9]                                   # stream starts mid-word, no leading space
    return np.ascontiguousarray(x)


def _brute(x, t):
    """(prefix, previous word, word before it) as tuples, using symbols < t only."""
    s = list(map(int, x[:t]))
    cur = []
    i = len(s) - 1
    while i >= 0 and s[i] != 0:
        cur.append(s[i])
        i -= 1
    cur = tuple(reversed(cur))
    prev = []
    for _ in range(2):
        if i < 0:                                       # no space before this word: no previous word
            prev.append(())
            continue
        i -= 1                                          # step over the space
        w = []
        while i >= 0 and s[i] != 0:
            w.append(s[i])
            i -= 1
        prev.append(tuple(reversed(w)))
    return cur, prev[0], prev[1]


def test_word_rows_are_a_function_of_prefix_and_previous_words_only():
    x = _text()
    for chunk in (1 << 23, 613):                        # one chunk, and many chunks (exercises the carries)
        rows = word_rows(x, bits=20, chunk=chunk)
        seen1, seen2 = {}, {}
        for t in range(len(x)):
            cur, w1, w2 = _brute(x, t)
            r1, r2 = int(rows[W1][t]), int(rows[W2][t])
            assert seen1.setdefault((cur, w1), r1) == r1, (t, chunk)          # same context -> same bucket
            assert seen2.setdefault((cur, w1, w2), r2) == r2, (t, chunk)
        assert len(set(seen1.values())) > 0.98 * len(seen1)                   # distinct contexts rarely collide
        assert len(set(seen2.values())) > 0.98 * len(seen2)


def test_word_parts_identify_prefix_and_previous_words_separately():
    x = _text()
    for chunk in (1 << 23, 499):
        parts = word_parts(x, bits=20, chunk=chunk)
        assert parts.shape == (len(x), 3) and int(parts.max()) < (1 << 20)
        seen = [{}, {}, {}]
        for t in range(len(x)):
            for j, key in enumerate(_brute(x, t)):
                r = int(parts[t, j])
                assert seen[j].setdefault(key, r) == r, (t, j, chunk)       # same word -> same bucket
        for j in range(3):
            assert len(set(seen[j].values())) > 0.98 * len(seen[j])          # distinct words rarely collide
    x2 = x.copy()
    x2[2500:] = (x2[2500:] + 3) % V
    assert np.array_equal(word_parts(x2, bits=20, chunk=499)[:2501], parts[:2501])   # causal


def test_word_rows_never_look_at_the_target_or_beyond():
    x = _text()
    base = word_rows(x, bits=20, chunk=700)
    for t in (10, 777, 2500, 4999):
        x2 = x.copy()
        x2[t:] = (x2[t:] + 3) % V
        got = word_rows(x2, bits=20, chunk=700)
        assert np.array_equal(base[W1][: t + 1], got[W1][: t + 1])
        assert np.array_equal(base[W2][: t + 1], got[W2][: t + 1])


def test_word_memory_counts_and_loo():
    x = _text()
    n = 4000
    extra = word_rows(x, bits=18)
    m = WordCountMemory(V, (1, 2, 3, 5), extra, direct_max=3, bits=18)
    m.add_stream(x, 0, n, chunk=999)
    assert m.orders == (1, 2, 3, 5, W1, W2) and m.ranges == [(0, n)]
    for k in m.orders:
        assert int(m.tables[k].sum()) == n
    pos = np.arange(n)
    raw = m.counts_at(x, pos)
    own = raw[np.arange(n)[:, None], np.arange(m.K)[None, :], x[pos].astype(np.int64)[:, None]]
    assert own.min() >= 1.0                              # every counted event finds itself in every order
    loo = m.counts_at(x, pos, loo=True)
    assert np.allclose(raw.sum(-1) - loo.sum(-1), 1.0)
