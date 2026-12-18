"""memcore/train_gpu.py must be the same experiment as memcore/train.py on another device:
device lookups == CountMemory.counts_at, precomputed rows == the registered hashing, and short real
runs reproduce memcore.train.run (bitwise-close on the CPU, within tolerance on CUDA)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import memcore.train as train_mod  # noqa: E402
import memcore.train_gpu as tg  # noqa: E402
from memcore.data import text8_path  # noqa: E402
from memcore.memory import CountMemory  # noqa: E402

V = 27
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HAVE_TEXT8 = text8_path().exists()


def _stream(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    words = [rng.integers(1, V, size=rng.integers(2, 7)).astype(np.uint8) for _ in range(40)]
    out = []
    while sum(len(w) + 1 for w in out) < n:
        out.append(words[rng.integers(0, len(words))])
    return np.ascontiguousarray(np.concatenate([np.concatenate([w, np.zeros(1, np.uint8)]) for w in out])[:n])


def _mem(x, hi, orders=(1, 2, 3, 4, 5, 6, 8)):
    m = CountMemory(V, orders, direct_max=3, bits=18, count_dtype="uint16")
    m.add_stream(x, 0, hi, chunk=1777)
    return m


def test_build_rows_equal_gather_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(tg, "CACHE_DIR", tmp_path)
    x = _stream()
    m = _mem(x, 5000)
    rows = tg.build_rows(m, x, chunk=1001)                 # odd chunk: exercises chunk boundaries
    pos = np.random.default_rng(1).integers(0, len(x), size=(7, 13))
    ref = m.rows_at(x, pos)
    for k in m.orders:
        assert np.array_equal(np.asarray(rows[k])[pos], ref[k])
    again = tg.build_rows(m, x)                              # cached path returns the same arrays
    for k in m.orders:
        assert np.array_equal(np.asarray(again[k]), np.asarray(rows[k]))


def test_fused_port_gradients_on_device():
    """The fused port's hand-written backward on the test device (CUDA in Colab) vs autograd of the
    registered Smoother on the same device."""
    import memcore.fastport as fp
    import memcore.model as model_mod
    K = 8
    a, b = model_mod.Smoother(K, V).to(DEV), fp.FastSmoother(K, V).to(DEV)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        a.d_raw.copy_(torch.randn(K, 3, generator=g))
        a.lam_raw.copy_(torch.randn(K, generator=g))
    b.load_state_dict(a.state_dict())
    c = torch.randint(0, 4, (4, 33, K, V), generator=g).float()
    c = torch.where(torch.rand(c.shape, generator=g) < 0.1, torch.randint(3, 50000, c.shape, generator=g).float(), c).to(DEV)
    w = torch.randn(c.shape, generator=g).to(DEV)
    la, lb = a(c)[0], b(c)[0]
    torch.testing.assert_close(lb, la, rtol=1e-5, atol=1e-5)
    (la * w).sum().backward()
    (lb * w).sum().backward()
    torch.testing.assert_close(b.d_raw.grad, a.d_raw.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(b.lam_raw.grad, a.lam_raw.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("loo", [False, True])
def test_device_counts_equal_countmemory(tmp_path, monkeypatch, loo):
    monkeypatch.setattr(tg, "CACHE_DIR", tmp_path)
    x = _stream()
    m = _mem(x, 5000)
    dm = tg.DeviceMemory(m, tg.build_rows(m, x), x, DEV)
    pos = np.random.default_rng(2).integers(10, 5000 if loo else len(x), size=(5, 31))
    ref = m.counts_at(x, pos, loo=loo)
    got = dm.counts_at(torch.from_numpy(pos).to(DEV), loo=loo).cpu().numpy()
    assert got.dtype == np.float32 and got.shape == ref.shape
    assert np.array_equal(got, ref)


def _args(arm, tokens, device, **kw):
    p = tg.make_parser()
    argv = ["--arm", arm, "--tokens", str(tokens), "--batch", "8", "--seed", "3", "--val_chars", "2560",
            "--final_val_chars", "2560", "--test_chars", "0", "--no_save", "--quiet", "--threads", "4",
            "--device", device]
    for k, v in kw.items():
        argv += [f"--{k}", str(v)]
    return p.parse_args(argv)


SHAPES = [pytest.param({"d": 128, "layers": 4, "heads": 4}, 24, id="small"),
          pytest.param({"d": 384, "layers": 6, "heads": 6}, 8, id="large")]


@pytest.mark.skipif(not HAVE_TEXT8, reason="text8 not available")
@pytest.mark.parametrize("shape,steps", SHAPES)
def test_tf_run_reproduces_registered_trainer(shape, steps):
    x = train_mod.load_text8()
    a = _args("tf", 8 * 256 * steps, DEV, lr=2e-3, **shape)
    ref = train_mod.run(_args("tf", 8 * 256 * steps, "cpu", lr=2e-3, **shape), x=x)
    got = tg.run(a, x=x)
    tol = 1e-5 if DEV == "cpu" else 5e-3
    assert [c["step"] for c in got["curve"]] == [c["step"] for c in ref["curve"]]
    for cg, cr in zip(got["curve"], ref["curve"]):
        assert abs(cg["train_loss_bpc"] - cr["train_loss_bpc"]) < tol
        assert abs(cg["val_bpc"] - cr["val_bpc"]) < tol
    assert abs(got["val_bpc"] - ref["val_bpc"]) < tol


@pytest.mark.skipif(not HAVE_TEXT8, reason="text8 not available")
@pytest.mark.parametrize("shape,steps", SHAPES)
def test_hybrid_run_tracks_registered_trainer(shape, steps):
    """Fused port + device lookups vs the registered CPU trainer: not bitwise, but the same run."""
    x = train_mod.load_text8()
    mem = train_mod.get_memory(x, tuple(range(1, 9)), 22, verbose=False)
    ref = train_mod.run(_args("hybrid", 8 * 256 * steps, "cpu", lr=1e-3, lr_mem=0.03, **shape), x=x, mem=mem)
    got = tg.run(_args("hybrid", 8 * 256 * steps, DEV, lr=1e-3, lr_mem=0.03, **shape), x=x, mem=mem)
    assert got["port"] == "FastSmoother"
    for cg, cr in zip(got["curve"], ref["curve"]):
        assert abs(cg["train_loss_bpc"] - cr["train_loss_bpc"]) < 5e-3
        assert abs(cg["val_bpc"] - cr["val_bpc"]) < 5e-3
    assert abs(got["val_bpc"] - ref["val_bpc"]) < 5e-3
