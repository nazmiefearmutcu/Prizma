"""MemCore invariants: memory exactness, leave-one-out, no held-out leakage, causality, normalisation,
and baseline == the repo's standing Transformer. Synthetic data only (no text8 needed, CPU, seconds)."""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memcore.memory import CountMemory  # noqa: E402
from memcore.model import MemCoreLM, MemoryOnlyLM, Smoother, TFConfig  # noqa: E402
from memcore.train import eval_starts  # noqa: E402
from seq.transformer import Transformer  # noqa: E402

V = 27


def _stream(n=6000, seed=0):
    """A low-entropy synthetic stream so that high-order contexts repeat."""
    rng = np.random.default_rng(seed)
    words = [rng.integers(1, V, size=rng.integers(2, 7)).astype(np.uint8) for _ in range(40)]
    out = []
    while sum(len(w) + 1 for w in out) < n:
        out.append(words[rng.integers(0, len(words))])
    x = np.concatenate([np.concatenate([w, np.zeros(1, np.uint8)]) for w in out])[:n]
    return np.ascontiguousarray(x)


def _mem(x, lo, hi, orders=(1, 2, 3, 4, 5, 6, 8), direct_max=3, bits=20, dtype="uint16"):
    m = CountMemory(V, orders, direct_max=direct_max, bits=bits, count_dtype=dtype)
    m.add_stream(x, lo, hi, chunk=1777)            # odd chunk: exercises chunk boundaries
    return m


def test_stream_rows_equal_gather_rows():
    x = _stream()
    m = CountMemory(V, (1, 2, 3, 4, 5, 6, 8), direct_max=3, bits=14)
    for lo, hi in [(0, 50), (0, 6000), (3, 900), (4000, 6000)]:
        a = m.rows_stream(x, lo, hi)
        b = m.rows_at(x, np.arange(lo, hi))
        for k in m.orders:
            assert np.array_equal(a[k], b[k]), (k, lo, hi)
            assert a[k].min() >= 0 and a[k].max() < m.n_rows(k)


def test_counts_match_bruteforce():
    x = _stream()
    n = 5000
    m = _mem(x, 0, n)
    brute = {k: defaultdict(Counter) for k in m.orders}
    for t in range(n):
        for k in m.orders:
            ctx = tuple(int(x[t - j]) if t - j >= 0 else 0 for j in range(1, k + 1))
            brute[k][ctx][int(x[t])] += 1
    pos = np.arange(0, 6000)                        # includes events never counted (>= n)
    got = m.counts_at(x, pos, loo=False)
    for i, k in enumerate(m.orders):
        assert int(m.tables[k].sum()) == n          # every event counted exactly once per order
        exact = total = 0
        for t in range(0, 6000, 7):
            ctx = tuple(int(x[t - j]) if t - j >= 0 else 0 for j in range(1, k + 1))
            want = np.zeros(V, np.float32)
            for s, c in brute[k].get(ctx, {}).items():
                want[s] = c
            if k <= m.direct_max:
                assert np.array_equal(got[t, i], want), (k, t)      # direct orders are exact
            else:
                assert (got[t, i] >= want).all(), (k, t)            # hash collisions can only ADD counts
            exact += int(np.array_equal(got[t, i], want))
            total += 1
        assert exact / total > 0.97, (k, exact, total)              # ...and they are rare at this load


def test_leave_one_out_equals_rebuild_without_the_event():
    x = _stream()
    n = 5000
    full = _mem(x, 0, n)
    for t in [0, 1, 5, 17, 2500, 4999]:
        without = CountMemory(V, full.orders, direct_max=full.direct_max, bits=full.bits)
        if t > 0:
            without.add_stream(x, 0, t)
        if t + 1 < n:
            without.add_stream(x, t + 1, n)
        for k in full.orders:
            without._table(k)
        a = full.counts_at(x, np.array([t]), loo=True)
        b = without.counts_at(x, np.array([t]), loo=False)
        assert np.array_equal(a, b), t
    # LOO never needs the clamp on exact tables: the own event is always present
    pos = np.arange(n)
    raw = full.counts_at(x, pos, loo=False)
    y = x[pos].astype(np.int64)
    own = raw[np.arange(n)[:, None], np.arange(full.K)[None, :], y[:, None]]
    assert own.min() >= 1.0


def test_online_small_updates_equal_one_batch_build():
    """Learning is counting: feeding the stream in tiny pieces (the online / continual path, which
    takes the sparse-update branch) must give exactly the tables of a single batch build."""
    x = _stream()
    batch = _mem(x, 0, 3000, bits=16)
    online = CountMemory(V, batch.orders, direct_max=batch.direct_max, bits=16)
    for a in range(0, 3000, 37):
        online.add_stream(x, a, min(3000, a + 37))
    for k in batch.orders:
        assert np.array_equal(batch.tables[k], online.tables[k]), k
    assert online.n_events == 3000 and online.covers(0, 1) and not online.covers(3000, 3001)


def test_loo_mask_subtracts_only_where_asked():
    x = _stream()
    m = _mem(x, 0, 4000)
    pos = np.arange(3990, 4010).reshape(2, 10)
    mask = pos < 4000                                   # counted events only
    a = m.counts_at(x, pos, loo=mask)
    full, none = m.counts_at(x, pos, loo=True), m.counts_at(x, pos, loo=False)
    assert np.array_equal(a[mask], full[mask]) and np.array_equal(a[~mask], none[~mask])
    assert not np.array_equal(full[mask], none[mask])


def test_memory_tracks_ranges_and_refuses_heldout_overlap():
    x = _stream()
    m = _mem(x, 0, 4000)
    assert m.ranges == [(0, 4000)]
    assert m.covers(3999, 4500) and not m.covers(4000, 6000)


def test_save_load_roundtrip(tmp_path):
    x = _stream()
    m = _mem(x, 0, 4000)
    m.save(tmp_path / "mem")
    for mmap in (True, False):
        r = CountMemory.load(tmp_path / "mem", mmap=mmap)
        pos = np.arange(3000, 5000).reshape(4, 500)
        assert np.array_equal(m.counts_at(x, pos), r.counts_at(x, pos))
        assert r.ranges == [(0, 4000)] and r.n_events == 4000


def test_saturation_is_clamped_not_wrapped():
    x = np.zeros(2000, np.uint8)                    # one context, one successor, 2000 times
    m = CountMemory(V, (1, 5), direct_max=1, bits=10, count_dtype="uint8")
    m.add_stream(x, 0, 2000, chunk=300)
    c = m.counts_at(x, np.array([100]), loo=True)
    assert c[0, 0, 0] == 1999.0          # direct order: uint32, exact
    assert c[0, 1, 0] == 254.0           # hashed order: uint8 saturates at 255 (then LOO -1), never wraps


def test_smoother_is_normalised_and_finite():
    torch.manual_seed(0)
    K = 6
    sm = Smoother(K, V)
    with torch.no_grad():
        sm.d_raw.normal_(0, 2)
        sm.lam_raw.normal_(0, 2)
    counts = torch.poisson(torch.rand(5, 9, K, V) * 3)
    counts[0, 0] = 0                                # totally unseen context at every order
    counts[1, 1, :, :] = 0
    counts[1, 1, :, 3] = 1                          # singleton
    logp, n, u = sm(counts)
    assert torch.isfinite(logp).all()
    assert torch.allclose(logp.exp().sum(-1), torch.ones(5, 9, K), atol=1e-5)
    assert torch.allclose(logp[0, 0].exp(), torch.full((K, V), 1.0 / V), atol=1e-6)


def test_baseline_arm_is_exactly_the_repo_transformer():
    torch.manual_seed(0)
    cfg = TFConfig(vocab=V, d_model=32, n_layers=2, n_heads=4, max_len=64, rope=True)
    ref = Transformer(cfg)
    ours = MemCoreLM(cfg, K=0)
    ours.load_state_dict(ref.state_dict(), strict=True)
    idx = torch.randint(0, V, (3, 40))
    assert torch.equal(ref(idx), ours(idx))
    torch.manual_seed(5)
    a = Transformer(cfg)
    torch.manual_seed(5)
    b = MemCoreLM(cfg, K=0)                         # same RNG draws in the same order -> same init
    for (na, pa), (nb, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert na == nb and torch.equal(pa, pb)


@pytest.mark.parametrize("arm", ["hybrid", "memory"])
def test_heldout_logits_are_causal(arm):
    """Eval-mode logits for target j may depend only on symbols strictly before that target."""
    torch.manual_seed(0)
    x = _stream(6000)
    m = _mem(x, 0, 4000)
    cfg = TFConfig(vocab=V, d_model=32, n_layers=2, n_heads=4, max_len=64, rope=True)
    model = MemCoreLM(cfg, K=m.K) if arm == "hybrid" else MemoryOnlyLM(m.K, V)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.05)      # move off the init so every path is live
    model.eval()
    T = 48
    tpos = (4500 + 1 + np.arange(T))[None, :]

    def logits_for(stream):
        idx = torch.from_numpy(stream[tpos - 1].astype(np.int64))
        counts = torch.from_numpy(m.counts_at(stream, tpos, loo=False))
        with torch.no_grad():
            return model(idx, counts)

    base = logits_for(x)
    for j in [0, 10, 30, T - 1]:
        x2 = x.copy()
        x2[tpos[0, j]:] = (x2[tpos[0, j]:] + 5) % V     # corrupt target j and everything after it
        got = logits_for(x2)
        assert torch.allclose(base[0, : j + 1], got[0, : j + 1], atol=1e-6), j
        if j + 1 < T:
            assert not torch.allclose(base[0, j + 1:], got[0, j + 1:], atol=1e-6)


def test_context_embeddings_start_as_identity_and_stay_causal():
    """The learned sparse memory is zero-initialised (same start as the model without it) and its
    bucket ids depend only on symbols before the target."""
    x = _stream(6000)
    m = _mem(x, 0, 4000)
    cfg = TFConfig(vocab=V, d_model=32, n_layers=2, n_heads=4, max_len=64, rope=True)
    torch.manual_seed(3)
    plain = MemCoreLM(cfg, K=m.K)
    torch.manual_seed(3)
    emb = MemCoreLM(cfg, K=m.K, n_emb=3, emb_bits=10)
    e_orders = (2, 4, 6)                                 # two direct orders + one hashed order
    tpos = (4500 + 1 + np.arange(40))[None, :]

    def inputs(stream):
        rows = m.rows_at(stream, tpos)
        return (torch.from_numpy(stream[tpos - 1].astype(np.int64)),
                torch.from_numpy(m.counts_at(stream, tpos, rows=rows)),
                torch.from_numpy(m.emb_index(rows, e_orders, 10)))

    idx, counts, eidx = inputs(x)
    assert eidx.shape == (1, 40, 3) and eidx.min() >= 0 and eidx.max() < 1024
    assert np.array_equal(m.counts_at(x, tpos), counts.numpy())          # shared rows == own rows
    with torch.no_grad():
        assert torch.equal(plain(idx, counts), emb(idx, counts, eidx))
        for e in emb.ctx_emb:
            e.weight.normal_(0, 0.5)
        base = emb(idx, counts, eidx)
        assert not torch.allclose(base, plain(idx, counts), atol=1e-3)
        j = 20
        x2 = x.copy()
        x2[tpos[0, j]:] = (x2[tpos[0, j]:] + 5) % V
        got = emb(*inputs(x2))
        assert torch.allclose(base[0, : j + 1], got[0, : j + 1], atol=1e-6)
        assert not torch.allclose(base[0, j + 1:], got[0, j + 1:], atol=1e-6)


def test_hybrid_starts_at_the_memory_prediction():
    """At init the mixing weights select the top order and the residual is small."""
    torch.manual_seed(0)
    x = _stream(6000)
    m = _mem(x, 0, 4000)
    cfg = TFConfig(vocab=V, d_model=32, n_layers=2, n_heads=4, max_len=64, rope=True)
    model = MemCoreLM(cfg, K=m.K)
    tpos = (4200 + 1 + np.arange(32))[None, :]
    counts = torch.from_numpy(m.counts_at(x, tpos))
    idx = torch.from_numpy(x[tpos - 1].astype(np.int64))
    with torch.no_grad():
        lp = torch.log_softmax(model(idx, counts), -1)
        top = model.smooth(counts)[0][..., -1, :]
    assert (lp - top).abs().mean() < 0.5


def test_eval_windows_tile_the_range_exactly():
    T, lo, n = 64, 1000, 3200
    S = T // 2
    starts = eval_starts(lo, n, T)
    scored = np.concatenate([s + 1 + np.arange(T)[T - S:] for s in starts])
    assert np.array_equal(scored, np.arange(lo, lo + n))
    assert (starts + 1 + (T - S) - starts - 1 >= S).all()   # every scored target has >= T/2 inputs before it
