"""Fused memory port: the same interpolated absolute discounting as memcore.model.Smoother, computed
for all K orders at once and with a hand-written backward pass.

Why: profiling (memcore/exp_profile_step.py) showed the table lookup is only ~5% of a MemCore training
step; the port's ~150 small elementwise operations per forward (8 orders x ~18 ops) and their autograd
backward cost more than the lookup and get SLOWER with more threads. The port has only 4*K = 32
parameters, so its gradient can be computed directly: one backward sweep over the K orders plus a few
reductions, with no autograd graph over [B, T, K, V] tensors.

Same parameters (d_raw, lam_raw) with the same names, same formula, same forward operation order, so
checkpoints are interchangeable; outputs agree with Smoother to float32 rounding and gradients to
~1e-5 relative (tests/test_memcore_fastport.py).

    p_k = (c_k - D_k(c_k)) / (n_k + lam_k) + gamma_k * p_{k-1},   p_0 = 1/V
    gamma_k = (lam_k + sum_y D_k(c_k(y))) / (n_k + lam_k),         D_k(c) = d_k[min(c,3)] (0 for c = 0)

Use without touching the registered model code:
    import memcore.fastport; memcore.fastport.install()   # MemCoreLM / MemoryOnlyLM built afterwards use it
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import memcore.model as _model

_ORIGINAL = _model.Smoother
_TINY = 1e-30


class _PortFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, counts, d, lam, V: int):
        K = counts.shape[-2]
        n = counts.sum(-1)                                             # [..., K]
        u = (counts > 0).to(counts.dtype).sum(-1)
        # class 1 / 2 / 3 exactly where Smoother uses (c==1) / (c==2) / (c>=3); 0 elsewhere (also for
        # non-integer counts, as in Smoother)
        cls = (counts >= 3).to(torch.uint8) * 3 + (counts == 2).to(torch.uint8) * 2 + (counts == 1).to(torch.uint8)
        # Same expression and order as Smoother: d0*(c==1) + d1*(c==2) + d2*(c>=3)
        disc = (d[:, 0:1] * (cls == 1) + d[:, 1:2] * (cls == 2)) + d[:, 2:3] * (cls == 3)
        D = n + lam                                                    # [..., K]
        g = (lam + disc.sum(-1)) / D                                   # [..., K]
        a = (counts - disc) / D.unsqueeze(-1)                          # [..., K, V]
        del disc
        ps = torch.empty_like(a)
        p = torch.full(counts.shape[:-2] + (V,), 1.0 / V, dtype=counts.dtype, device=counts.device)
        for k in range(K):
            p = a[..., k, :] + g[..., k:k + 1] * p
            ps[..., k, :] = p
        logp = torch.log(ps.clamp_min(_TINY))
        ctx.save_for_backward(cls, ps, a, g, D)
        ctx.V = V
        ctx.mark_non_differentiable(n, u)
        return logp, n, u

    @staticmethod
    def backward(ctx, g_logp, _gn, _gu):
        cls, ps, a, g, D = ctx.saved_tensors
        V = ctx.V
        K = ps.shape[-2]
        # dL/dp_k from the log (clamp passes the gradient where p >= tiny, as clamp_min does)
        gp = torch.where(ps >= _TINY, g_logp / ps, torch.zeros((), dtype=ps.dtype))
        # backward sweep of p_k = a_k + gamma_k * p_{k-1}: total gradient reaching p_k
        P = torch.empty_like(gp)
        acc = gp[..., K - 1, :]
        P[..., K - 1, :] = acc
        for k in range(K - 2, -1, -1):
            acc = gp[..., k, :] + g[..., k + 1:k + 2] * acc
            P[..., k, :] = acc
        # dL/dgamma_k = sum_y P_k(y) * p_{k-1}(y)
        dg = torch.empty_like(g)
        dg[..., 0] = P[..., 0, :].sum(-1) / V
        if K > 1:
            dg[..., 1:] = (P[..., 1:, :] * ps[..., :-1, :]).sum(-1)
        # a = (c - disc) / Dn ; gamma = (lam + S) / Dn ; Dn = n + lam
        dS = dg / D                                                    # also d gamma / d lam (direct)
        dD = -((P * a).sum(-1) + dg * g) / D
        ddisc = dS.unsqueeze(-1) - P / D.unsqueeze(-1)                 # [..., K, V]
        flat_cls = cls.reshape(-1, K, cls.shape[-1])
        flat_dd = ddisc.reshape(-1, K, ddisc.shape[-1])
        grad_d = torch.stack([(flat_dd * (flat_cls == j)).sum((0, 2)) for j in (1, 2, 3)], dim=1)  # [K, 3]
        grad_lam = (dS + dD).reshape(-1, K).sum(0)                     # [K]
        return None, grad_d, grad_lam, None


class FastSmoother(nn.Module):
    """Drop-in replacement for memcore.model.Smoother (same parameters, same outputs)."""

    def __init__(self, K: int, V: int):
        super().__init__()
        self.K, self.V = K, V
        self.d_raw = nn.Parameter(torch.zeros(K, 3))
        self.lam_raw = nn.Parameter(torch.zeros(K))

    def forward(self, counts: torch.Tensor):
        """counts [..., K, V] float -> (logp [..., K, V], n [..., K], u [..., K])."""
        d = torch.sigmoid(self.d_raw)
        lam = F.softplus(self.lam_raw) + 1e-3
        return _PortFn.apply(counts, d, lam, self.V)


def install() -> None:
    """Make memcore.model build FastSmoother wherever it would build Smoother (for models created after
    this call). The registered memcore/model.py file itself is not modified."""
    _model.Smoother = FastSmoother


def uninstall() -> None:
    _model.Smoother = _ORIGINAL
