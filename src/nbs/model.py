"""BD3/MDLM small DiT, re-implemented without flash-attn or Lightning.

The parameterization, initialization and mixed-precision behaviour follow the
vendored BD3 ``models/dit.py`` (``attn_backend='sdpa'``), so checkpoints from
the old code load with ``nbs.convert`` and give the same logits.

Conventions
-----------
* ``h^l`` is the output of block ``l`` (blocks are 1-indexed); ``h^0`` is the
  token embedding (plus the carry, if any). ``h^N`` is the last block's output,
  before the final norm.
* The residual stream is fp32; matmuls run in bf16 under autocast; every
  LayerNorm runs in fp32, as in BD3.
* There is no time conditioning: the adaLN condition is ``silu(sigma_map(0))``,
  a learned constant that is identical for every sequence.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class FP32LayerNorm(nn.Module):
    """BD3 LayerNorm: weight only, no bias, computed in fp32."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        with torch.autocast("cuda", enabled=False):
            x = F.layer_norm(x.float(), [self.dim])
        return x * self.weight


class TimestepEmbedder(nn.Module):
    def __init__(self, cond_dim, frequency_size=256):
        super().__init__()
        self.frequency_size = frequency_size
        self.mlp = nn.Sequential(nn.Linear(frequency_size, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))

    def forward(self, t):
        half = self.frequency_size // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class Block(nn.Module):
    def __init__(self, dim, heads, cond_dim, dropout):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        self.norm1 = FP32LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = FP32LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim))
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
        nn.init.zeros_(self.adaLN_modulation.weight)
        nn.init.zeros_(self.adaLN_modulation.bias)

    def forward(self, x, cos, sin, c, attn_mask=None):
        batch, length, dim = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c)[:, None].chunk(6, dim=2)
        skip = x
        h = modulate(self.norm1(x), shift_msa, scale_msa)
        qkv = self.attn_qkv(h).view(batch, length, 3, self.heads, dim // self.heads)
        q, k, v = qkv.unbind(2)
        with torch.autocast("cuda", enabled=False):
            cos_, sin_ = cos.to(q.dtype)[None, :, None, :], sin.to(q.dtype)[None, :, None, :]
            q = q * cos_ + rotate_half(q) * sin_
            k = k * cos_ + rotate_half(k) * sin_
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           attn_mask=attn_mask, dropout_p=0.0)
        a = a.transpose(1, 2).reshape(batch, length, dim)
        x = skip + gate_msa * F.dropout(self.attn_out(a), self.dropout, self.training)
        h = modulate(self.norm2(x), shift_mlp, scale_mlp)
        return x + gate_mlp * F.dropout(self.mlp(h), self.dropout, self.training)


class DiT(nn.Module):
    """Bidirectional DiT denoiser with an optional Loopholing final-state carry.

    ``carry=True`` adds ``h^0 <- h^0 + LN(h^N_prev)`` with a zero-initialized
    LayerNorm (weight and bias), as in Loopholing / the T0 arm. A missing
    previous state is the zero tensor (the cold start), i.e. ``h^0 + beta``.
    """

    def __init__(self, vocab_size, mask_id, dim=768, heads=12, blocks=12, cond_dim=128, dropout=0.1,
                 carry=False):
        super().__init__()
        self.vocab_size, self.mask_id, self.dim, self.n_blocks = vocab_size, int(mask_id), dim, blocks
        self.embed = nn.Parameter(torch.empty(vocab_size, dim))
        nn.init.kaiming_uniform_(self.embed, a=math.sqrt(5))
        self.sigma_map = TimestepEmbedder(cond_dim)
        self.blocks = nn.ModuleList([Block(dim, heads, cond_dim, dropout) for _ in range(blocks)])
        self.norm_final = FP32LayerNorm(dim)
        self.final_modulation = nn.Linear(cond_dim, 2 * dim)
        nn.init.zeros_(self.final_modulation.weight)
        nn.init.zeros_(self.final_modulation.bias)
        self.out = nn.Linear(dim, vocab_size)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.carry_norm = None
        if carry:
            self.carry_norm = nn.LayerNorm(dim)
            nn.init.zeros_(self.carry_norm.weight)
            nn.init.zeros_(self.carry_norm.bias)
        head_dim = dim // heads
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._rope_cache = None

    # ------------------------------------------------------------------
    def rope(self, length, device):
        if self._rope_cache is None or self._rope_cache[0].shape[0] != length or self._rope_cache[0].device != device:
            t = torch.arange(length, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device))
            emb = torch.cat((freqs, freqs), dim=-1)
            self._rope_cache = (emb.cos(), emb.sin())
        return self._rope_cache

    def condition(self, device):
        """The constant adaLN condition, shape (1, cond_dim)."""
        return F.silu(self.sigma_map(torch.zeros(1, device=device)))

    def trunk(self, ids, carry_state=None, capture=(), attn_masks=None):
        """Run the blocks. Returns (h^N, {l: h^l for l in capture}, condition).

        ``attn_masks`` maps a 0-indexed block to a boolean SDPA mask
        (True = may attend), used only by the attention-cut analysis.
        """
        x = self.embed[ids]
        if self.carry_norm is not None:
            previous = carry_state if carry_state is not None else torch.zeros_like(x)
            x = x + self.carry_norm(previous).to(x.dtype)
        elif carry_state is not None:
            raise ValueError("this model has no carry")
        c = self.condition(ids.device)
        cos, sin = self.rope(ids.shape[1], ids.device)
        captured = {0: x} if 0 in capture else {}
        for index, block in enumerate(self.blocks):
            mask = attn_masks.get(index) if attn_masks else None
            x = block(x, cos, sin, c, mask)
            if index + 1 in capture:
                captured[index + 1] = x
        return x, captured, c

    def final_features(self, h, c):
        """Final norm + adaLN modulation; works on (B, L, D) or (rows, D)."""
        shift, scale = self.final_modulation(c).chunk(2, dim=-1)
        if h.ndim == 3:
            shift, scale = shift[:, None], scale[:, None]
        return modulate(self.norm_final(h), shift, scale)

    def logits(self, h, c):
        return self.out(self.final_features(h, c))

    def forward(self, ids, carry_state=None):
        h, _, c = self.trunk(ids, carry_state)
        return self.logits(h, c)
