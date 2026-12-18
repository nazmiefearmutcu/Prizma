"""Count-based non-parametric memory: hashed n-gram successor-count tables.

Learning is ONE PASS of counting (no gradients, no forgetting, updatable online). Reading is K O(1)
table lookups per token. The cost is RAM, not FLOPs.

EVENT CONVENTION (used everywhere in memcore): event t has target y = x[t] and order-k context
x[t-k .. t-1]. Stream positions before 0 read as symbol 0.

Leave-one-out (LOO): when the core is trained on events that are themselves stored in the memory,
each event's own contribution is subtracted from the looked-up counts, so the train-time feature
distribution matches test time (where the target was never counted). Val/test lookups never use LOO
and the memory is built from the training split only, so no LOO bug can leak a held-out label.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

_P = np.uint64(0x9E3779B97F4A7C15)   # odd -> invertible mod 2^64 (polynomial rolling hash base)
_M = np.uint64(0xD6E8FEB86659FD93)   # odd finaliser multiplier
_C = np.uint64(0xA24BAED4963EE407)   # per-order salt


def _pow_table(kmax: int) -> np.ndarray:
    pw = np.empty(kmax + 1, dtype=np.uint64)
    pw[0] = 1
    with np.errstate(over="ignore"):
        for j in range(1, kmax + 1):
            pw[j] = pw[j - 1] * _P
    return pw


def _rows_from_prev(prev, orders, V: int, direct_max: int, bits: int) -> dict:
    """prev(j) -> uint8 array holding x[t-j] for every event; returns {k: int64 row index array}.

    Orders k <= direct_max are exact (row = base-V integer of the context); higher orders hash a
    64-bit polynomial fingerprint of the context into 2**bits buckets (collisions merge contexts).
    Both the streaming build path and the gather lookup path go through this one function.
    """
    out = {}
    kmax = max(orders)
    pw = _pow_table(kmax)
    did = None
    h = None
    with np.errstate(over="ignore"):
        for j in range(1, kmax + 1):
            c = prev(j)
            if j <= direct_max:
                term = c.astype(np.int64) * (V ** (j - 1))
                did = term if did is None else did + term
            cu = (c.astype(np.uint64) + np.uint64(1)) * pw[j]
            h = cu if h is None else h + cu
            if j in orders:
                if j <= direct_max:
                    out[j] = did.copy()
                else:
                    z = h + np.uint64(j) * _C
                    z = z ^ (z >> np.uint64(29))
                    z = z * _M
                    z = z ^ (z >> np.uint64(32))
                    out[j] = (z >> np.uint64(64 - bits)).astype(np.int64)
    return out


class CountMemory:
    def __init__(self, V: int, orders, direct_max: int = 4, bits: int = 22, count_dtype: str = "uint16"):
        self.V = int(V)
        self.orders = tuple(sorted(int(k) for k in orders))
        self.K = len(self.orders)
        self.direct_max = int(direct_max)
        self.bits = int(bits)
        self.dtype = np.dtype(count_dtype)
        self.cmax = int(np.iinfo(self.dtype).max)
        self.tables: dict[int, np.ndarray] = {}
        self.n_events = 0
        self.build_seconds = 0.0
        self.ranges: list[tuple[int, int]] = []       # audit trail: which [lo, hi) events were counted

    # ------------------------------------------------------------------ rows
    def n_rows(self, k: int) -> int:
        return self.V ** k if k <= self.direct_max else (1 << self.bits)

    def _dtype(self, k: int) -> np.dtype:
        """Direct (low) orders hold huge counts -> uint32; hashed orders use the compact count dtype."""
        return np.dtype(np.uint32) if k <= self.direct_max else self.dtype

    def _table(self, k: int) -> np.ndarray:
        if k not in self.tables:
            self.tables[k] = np.zeros((self.n_rows(k), self.V), dtype=self._dtype(k))
        return self.tables[k]

    def rows_stream(self, x: np.ndarray, lo: int, hi: int) -> dict:
        """Row indices for the contiguous events t in [lo, hi) (slice path, used for building)."""
        n = hi - lo

        def prev(j):
            a, b = lo - j, hi - j
            if a >= 0:
                return x[a:b]
            o = np.zeros(n, dtype=np.uint8)
            if b > 0:
                o[n - b:] = x[0:b]
            return o

        return _rows_from_prev(prev, self.orders, self.V, self.direct_max, self.bits)

    def rows_at(self, x: np.ndarray, pos: np.ndarray) -> dict:
        """Row indices for events at arbitrary positions (gather path, used for lookups)."""
        pos = np.asarray(pos, dtype=np.int64)

        def prev(j):
            q = pos - j
            c = x[np.maximum(q, 0)]
            if q.min() < 0:
                c = np.where(q < 0, 0, c).astype(np.uint8)
            return c

        return _rows_from_prev(prev, self.orders, self.V, self.direct_max, self.bits)

    # ----------------------------------------------------------------- write
    def add_stream(self, x: np.ndarray, lo: int, hi: int, chunk: int = 1 << 24) -> None:
        """Count events t in [lo, hi). This is the whole 'training' of the memory."""
        t0 = time.perf_counter()
        V = self.V
        for a in range(lo, hi, chunk):
            b = min(hi, a + chunk)
            rows = self.rows_stream(x, a, b)
            y = x[a:b].astype(np.int64)
            for k in self.orders:
                flat_tab = self._table(k).reshape(-1)
                dt = flat_tab.dtype
                cmax = int(np.iinfo(dt).max)
                flat = rows[k] * V + y
                if flat_tab.size <= (1 << 26) and 4 * flat.size >= flat_tab.size:    # dense update
                    cnt = np.bincount(flat, minlength=flat_tab.size)
                    acc = flat_tab.astype(np.int64) + cnt
                    np.minimum(acc, cmax, out=acc)
                    flat_tab[:] = acc.astype(dt)
                else:                                                                # sparse update
                    u, c = np.unique(flat, return_counts=True)
                    acc = flat_tab[u].astype(np.int64) + c
                    np.minimum(acc, cmax, out=acc)
                    flat_tab[u] = acc.astype(dt)
        self.n_events += hi - lo
        self.ranges.append((int(lo), int(hi)))
        self.build_seconds += time.perf_counter() - t0

    # ------------------------------------------------------------------ read
    def emb_index(self, rows: dict, orders, emb_bits: int) -> np.ndarray:
        """Bucket ids [*shape, len(orders)] in [0, 2**emb_bits) for learned context embeddings, derived
        from the same context rows the count tables use (so they cost no extra hashing)."""
        out = []
        with np.errstate(over="ignore"):
            for k in orders:
                r = rows[k]
                if k <= self.direct_max:                 # exact id -> multiplicative hash (keeps all digits)
                    z = (r.astype(np.uint64) + np.uint64(k)) * _M
                    out.append((z >> np.uint64(64 - emb_bits)).astype(np.int64))
                elif emb_bits <= self.bits:              # already a uniform hash: keep the top bits
                    out.append(r >> (self.bits - emb_bits))
                else:
                    raise ValueError("emb_bits must be <= memory bits for hashed orders")
        return np.stack(out, axis=-1)

    def counts_at(self, x: np.ndarray, pos: np.ndarray, loo=False, rows: dict | None = None) -> np.ndarray:
        """float32 successor counts [*pos.shape, K, V] for the events at `pos`.

        loo=True subtracts each event's own (context -> x[pos]) contribution; pass it ONLY for events
        that were counted into this memory. loo may also be a boolean mask shaped like `pos`
        (subtract only where True) — used by online evaluation, where some window positions have
        already been counted and others have not.
        """
        pos = np.asarray(pos, dtype=np.int64)
        if rows is None:
            rows = self.rows_at(x, pos)
        out = np.empty(pos.shape + (self.K, self.V), dtype=np.float32)
        for i, k in enumerate(self.orders):
            out[..., i, :] = self.tables[k][rows[k]]
        if isinstance(loo, np.ndarray) or loo:
            flat = out.reshape(-1, self.K, self.V)
            y = x[pos.reshape(-1)].astype(np.int64)
            if isinstance(loo, np.ndarray):
                sel = np.flatnonzero(loo.astype(bool).reshape(-1))
            else:
                sel = np.arange(flat.shape[0])
            flat[sel[:, None], np.arange(self.K)[None, :], y[sel][:, None]] -= 1.0
            np.maximum(flat, 0.0, out=flat)       # a no-op on exact cells (the own event is always there)
        return out

    def covers(self, lo: int, hi: int) -> bool:
        """True if any event in [lo, hi) was counted (used by held-out leakage assertions)."""
        return any(a < hi and lo < b for a, b in self.ranges)

    # ------------------------------------------------------------------- i/o
    def ram_bytes(self) -> int:
        return int(sum(t.nbytes for t in self.tables.values()))

    def meta(self) -> dict:
        return {"V": self.V, "orders": list(self.orders), "direct_max": self.direct_max, "bits": self.bits,
                "count_dtype": self.dtype.name, "n_events": int(self.n_events),
                "build_seconds": float(self.build_seconds), "ranges": [list(r) for r in self.ranges],
                "ram_bytes": self.ram_bytes()}

    def save(self, d) -> None:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        for k, t in self.tables.items():
            np.save(d / f"order{k}.npy", t)
        (d / "meta.json").write_text(json.dumps(self.meta(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, d, mmap: bool = True) -> "CountMemory":
        d = Path(d)
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        mem = cls(m["V"], m["orders"], m["direct_max"], m["bits"], m["count_dtype"])
        for k in mem.orders:
            mem.tables[k] = np.load(d / f"order{k}.npy", mmap_mode="r" if mmap else None)
            assert mem.tables[k].dtype == mem._dtype(k) and mem.tables[k].shape == (mem.n_rows(k), mem.V)
        mem.n_events = m["n_events"]
        mem.build_seconds = m["build_seconds"]
        mem.ranges = [tuple(r) for r in m["ranges"]]
        return mem
