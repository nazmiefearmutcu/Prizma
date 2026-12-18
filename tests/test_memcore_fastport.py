"""The fused memory port (memcore/fastport.py) must be the same function as memcore.model.Smoother:
same parameters, same outputs and gradients to float32 rounding, inside the full models too."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import memcore.fastport as fp  # noqa: E402
import memcore.model as model_mod  # noqa: E402
from memcore.memory import CountMemory  # noqa: E402
from memcore.model import MemCoreLM, MemoryOnlyLM, TFConfig  # noqa: E402

V, K = 27, 8


def _counts(shape=(3, 17), seed=0):
    """Integer-valued float counts with many 0/1/2 cells and some large ones (like real lookups)."""
    g = torch.Generator().manual_seed(seed)
    c = torch.randint(0, 4, shape + (K, V), generator=g).float()
    big = torch.rand(shape + (K, V), generator=g) < 0.1
    c = torch.where(big, torch.randint(3, 50000, shape + (K, V), generator=g).float(), c)
    c[0, 0] = 0.0                                   # an all-zero context (unseen at every order)
    return c


def _pair(seed=1):
    a, b = model_mod.Smoother(K, V), fp.FastSmoother(K, V)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        a.d_raw.copy_(torch.randn(K, 3, generator=g))
        a.lam_raw.copy_(torch.randn(K, generator=g))
    b.load_state_dict(a.state_dict())
    return a, b


def test_same_parameters_and_state_dict_keys():
    a, b = _pair()
    assert list(a.state_dict()) == list(b.state_dict())
    assert [p.shape for p in a.parameters()] == [p.shape for p in b.parameters()]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_forward_outputs_match(seed):
    a, b = _pair(seed + 10)
    c = _counts(seed=seed)
    (la, na, ua), (lb, nb, ub) = a(c), b(c)
    torch.testing.assert_close(lb, la, rtol=1e-6, atol=1e-6)
    assert torch.equal(na, nb) and torch.equal(ua, ub)
    assert torch.isfinite(lb).all()


@pytest.mark.parametrize("seed", [0, 1])
def test_gradients_match(seed):
    a, b = _pair(seed + 20)
    c = _counts(seed=seed)
    w = torch.randn(c.shape, generator=torch.Generator().manual_seed(seed))
    (a(c)[0] * w).sum().backward()
    (b(c)[0] * w).sum().backward()
    torch.testing.assert_close(b.d_raw.grad, a.d_raw.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(b.lam_raw.grad, a.lam_raw.grad, rtol=1e-4, atol=1e-5)


def _models(kind):
    torch.manual_seed(0)
    if kind == "hybrid":
        cfg = TFConfig(vocab=V, d_model=32, n_layers=2, n_heads=4, max_len=64, rope=True)
        slow = MemCoreLM(cfg, K=K)
        fp.install()
        try:
            fast = MemCoreLM(cfg, K=K)
        finally:
            fp.uninstall()
    else:
        slow = MemoryOnlyLM(K, V)
        fp.install()
        try:
            fast = MemoryOnlyLM(K, V)
        finally:
            fp.uninstall()
    fast.load_state_dict(slow.state_dict())
    assert isinstance(fast.smooth, fp.FastSmoother) and not isinstance(slow.smooth, fp.FastSmoother)
    return slow, fast


@pytest.mark.parametrize("kind", ["hybrid", "memory"])
def test_full_model_logits_and_grads_match(kind):
    slow, fast = _models(kind)
    with torch.no_grad():                           # move the port away from its initial values
        for m in (slow, fast):
            m.smooth.d_raw.copy_(torch.linspace(-2, 2, 3 * K).view(K, 3))
            m.smooth.lam_raw.copy_(torch.linspace(-1, 3, K))
    idx = torch.randint(0, V, (3, 17), generator=torch.Generator().manual_seed(5))
    c = _counts(seed=7)
    ya, yb = slow(idx, c), fast(idx, c)
    torch.testing.assert_close(yb, ya, rtol=1e-5, atol=1e-5)
    y = torch.randint(0, V, (3, 17), generator=torch.Generator().manual_seed(6))
    torch.nn.functional.cross_entropy(ya.view(-1, V), y.view(-1)).backward()
    torch.nn.functional.cross_entropy(yb.view(-1, V), y.view(-1)).backward()
    for (na, pa), (nb, pb) in zip(slow.named_parameters(), fast.named_parameters()):
        assert na == nb
        torch.testing.assert_close(pb.grad, pa.grad, rtol=1e-4, atol=1e-6, msg=na)


def test_real_memory_counts_match():
    """Counts from a real CountMemory (with leave-one-out), not just synthetic integers."""
    rng = np.random.default_rng(0)
    words = [rng.integers(1, V, size=rng.integers(2, 7)).astype(np.uint8) for _ in range(40)]
    x = np.concatenate([np.concatenate([words[i], np.zeros(1, np.uint8)]) for i in rng.integers(0, 40, 2000)])
    mem = CountMemory(V, tuple(range(1, K + 1)), direct_max=3, bits=18)
    mem.add_stream(x, 0, len(x))
    pos = rng.integers(10, len(x), size=(4, 33))
    c = torch.from_numpy(mem.counts_at(x, pos, loo=True))
    a, b = _pair(3)
    torch.testing.assert_close(b(c)[0], a(c)[0], rtol=1e-6, atol=1e-6)


def test_handwritten_backward_passes_gradcheck_in_float64():
    c = _counts(shape=(2, 3), seed=4).double()
    c[0, 1, 2, :5] = torch.tensor([0.5, 1.5, 2.5, 3.0, 1.0], dtype=torch.float64)   # non-integer counts too
    d = torch.rand(K, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(1)).requires_grad_()
    lam = (torch.rand(K, dtype=torch.float64, generator=torch.Generator().manual_seed(2)) + 0.1).requires_grad_()
    assert torch.autograd.gradcheck(lambda d_, l_: fp._PortFn.apply(c, d_, l_, V)[0], (d, lam), eps=1e-6, atol=1e-5)


def test_non_integer_counts_follow_the_registered_rule():
    a, b = _pair(5)
    c = _counts(seed=9)
    c[1, 2, 3, :4] = torch.tensor([0.5, 1.5, 2.5, 3.5])
    torch.testing.assert_close(b(c)[0], a(c)[0], rtol=1e-6, atol=1e-6)


def test_install_and_uninstall_restore_the_registered_class():
    orig = model_mod.Smoother
    fp.install()
    try:
        assert model_mod.Smoother is fp.FastSmoother
    finally:
        fp.uninstall()
    assert model_mod.Smoother is orig
