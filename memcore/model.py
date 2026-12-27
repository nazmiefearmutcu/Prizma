"""MemCore language model: the repo's standing Transformer blocks + an optional count-memory port.

With K == 0 this is exactly `seq.transformer.Transformer` (same blocks, same init, same forward) —
the baseline arm. With K > 0 the same core additionally
  (a) reads the memory's smoothed next-symbol predictions as an input feature, and
  (b) adds a geometric mixture of the per-order memory predictions to its logits,
so the network only has to learn the residual the memory cannot explain.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from seq.transformer import Block, RMSNorm, TFConfig

__all__ = ["TFConfig", "Smoother", "MemCoreLM", "MemoryOnlyLM", "analytic_flops_per_token"]


class Smoother(nn.Module):
    """Differentiable interpolated absolute discounting over nested orders (low -> high).

        p_k(y) = (c_k(y) - D_k(c_k(y))) / (n_k + lam_k) + gamma_k * p_{k-1}(y)
        gamma_k = (lam_k + sum_y D_k(c_k(y))) / (n_k + lam_k)          (exactly normalised)

    D_k has three learnable values (count == 1, == 2, >= 3; modified-Kneser-Ney style) in (0, 1);
    lam_k > 0. 4*K scalars in total, fit by gradient descent on leave-one-out training counts.
    """

    def __init__(self, K: int, V: int):
        super().__init__()
        self.K, self.V = K, V
        self.d_raw = nn.Parameter(torch.zeros(K, 3))        # sigmoid -> 0.5
        self.lam_raw = nn.Parameter(torch.zeros(K))         # softplus -> 0.693

    def forward(self, counts: torch.Tensor):
        """counts [..., K, V] float -> (logp [..., K, V], n [..., K], u [..., K])."""
        V = self.V
        d = torch.sigmoid(self.d_raw)
        lam = F.softplus(self.lam_raw) + 1e-3
        n = counts.sum(-1)
        u = (counts > 0).to(counts.dtype).sum(-1)
        p = torch.full(counts.shape[:-2] + (V,), 1.0 / V, dtype=counts.dtype, device=counts.device)
        logps = []
        for k in range(self.K):
            c = counts[..., k, :]
            disc = d[k, 0] * (c == 1) + d[k, 1] * (c == 2) + d[k, 2] * (c >= 3)
            denom = (n[..., k] + lam[k]).unsqueeze(-1)
            gamma = (lam[k] + disc.sum(-1, keepdim=True)) / denom
            p = (c - disc) / denom + gamma * p
            logps.append(torch.log(p.clamp_min(1e-30)))
        return torch.stack(logps, dim=-2), n, u


def _softplus_inv(v: float) -> float:
    return math.log(math.expm1(v))


class MemCoreLM(nn.Module):
    def __init__(self, cfg: TFConfig, K: int = 0, feat_mid: int | None = None, n_emb: int = 0,
                 emb_bits: int = 16):
        super().__init__()
        assert cfg.rope, "memcore uses the RoPE variant of the standing baseline"
        self.cfg, self.K, self.V = cfg, int(K), cfg.vocab
        self.n_emb, self.emb_bits = int(n_emb), int(emb_bits)
        self.tok = nn.Embedding(cfg.vocab, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.nf = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.tok.weight
        self.apply(self._init)                               # identical to seq.transformer.Transformer
        if self.K > 0:
            self.feat_mid = min(self.K - 1, 3) if feat_mid is None else feat_mid
            self.smooth = Smoother(self.K, self.V)
            self.n_feat = 2 * self.V + 2 * self.K
            self.feat_in = nn.Linear(self.n_feat, cfg.d_model, bias=False)
            nn.init.normal_(self.feat_in.weight, std=0.02 / math.sqrt(self.n_feat))
            self.mix_w = nn.Linear(cfg.d_model, self.K)
            nn.init.zeros_(self.mix_w.weight)
            with torch.no_grad():                            # start as "trust the highest order"
                self.mix_w.bias.fill_(-5.0)
                self.mix_w.bias[-1] = _softplus_inv(1.0)
        if self.n_emb > 0:
            # Learned SPARSE memory: one embedding row per hashed context, summed into the input.
            # Capacity that costs RAM and one lookup per order, not FLOPs. Zero-init => the model
            # starts exactly as the same model without it; sparse gradients touch only the rows read.
            self.ctx_emb = nn.ModuleList([nn.Embedding(1 << self.emb_bits, cfg.d_model, sparse=True)
                                          for _ in range(self.n_emb)])
            for e in self.ctx_emb:
                nn.init.zeros_(e.weight)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor, counts: torch.Tensor | None = None,
                emb_idx: torch.Tensor | None = None) -> torch.Tensor:
        x = self.tok(idx)
        if self.n_emb > 0:
            for i, e in enumerate(self.ctx_emb):             # emb_idx [B, T, n_emb]
                x = x + e(emb_idx[..., i])
        logp = None
        if self.K > 0:
            logp, n, u = self.smooth(counts)
            feat = torch.cat([logp[..., -1, :] * 0.25, logp[..., self.feat_mid, :] * 0.25,
                              torch.log1p(n) * 0.25, u / self.V], dim=-1)
            x = x + self.feat_in(feat)
        for blk in self.blocks:
            x = blk(x)
        h = self.nf(x)
        logits = self.head(h)
        if self.K > 0:
            w = F.softplus(self.mix_w(h))                    # [B, T, K] >= 0
            logits = logits + (w.unsqueeze(-1) * logp).sum(-2)
        return logits


class MemoryOnlyLM(nn.Module):
    """No neural core at all: smoothed counts + K context-free geometric mixing weights (5*K scalars)."""

    def __init__(self, K: int, V: int):
        super().__init__()
        self.K, self.V = K, V
        self.smooth = Smoother(K, V)
        self.w_raw = nn.Parameter(torch.full((K,), -5.0))
        with torch.no_grad():
            self.w_raw[-1] = _softplus_inv(1.0)

    def forward(self, idx: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        logp, _, _ = self.smooth(counts)
        return (F.softplus(self.w_raw).view(self.K, 1) * logp).sum(-2)


def analytic_flops_per_token(cfg: TFConfig, T: int, K: int = 0) -> dict:
    """Forward multiply-add FLOPs per token (2 * MACs). Training ~= 3x forward. Memory lookups are
    random RAM reads, not FLOPs; they are reported separately as `mem_reads`."""
    d, L, ff, V = cfg.d_model, cfg.n_layers, cfg.d_ff, cfg.vocab
    per_layer = 2 * (3 * d * d + d * d) + 2 * (2 * (T / 2) * d) + 2 * (3 * d * ff)
    core = L * per_layer + 2 * d * V
    extra = 0.0
    if K > 0:
        n_feat = 2 * V + 2 * K
        extra = 2 * n_feat * d + 2 * K * d + 2 * K * V + 12 * K * V     # feat_in, mix_w, mixing, smoothing
    return {"core_fwd": float(core), "mem_extra_fwd": float(extra), "total_fwd": float(core + extra),
            "train_est": float(3 * (core + extra)), "mem_reads": int(K)}
