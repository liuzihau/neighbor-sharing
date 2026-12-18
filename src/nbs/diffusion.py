"""Masked diffusion (MDLM) objective with BD3's log-linear schedule.

* Mask rate p = t, with t in [eps, 1] (log-linear move chance); weight w(t) = 1/t.
* No time conditioning.
* Position 0 is never masked and never scored (BD3 ``ignore_bos``).
* Training normalizes by all B*L positions (as the record did); evaluation
  reports nats per scored token over the L-1 positions 1..L-1.
* All randomness (t and masks) comes from an explicit generator, so arms that
  share a seed share data, times and masks (common random numbers).
"""
import hashlib

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def mix_seed(*parts):
    """Deterministic 63-bit seed from integers and strings (seed, salt, update, micro-batch, ...)."""
    value = 0x9E3779B97F4A7C15
    for part in parts:
        if isinstance(part, str):
            part = int.from_bytes(hashlib.sha256(part.encode()).digest()[:8], "little")
        value = (value ^ (int(part) + 0x9E3779B97F4A7C15 + (value << 6) + (value >> 2))) & ((1 << 64) - 1)
    return value & ((1 << 63) - 1)


def cuda_generator(device, seed):
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    return generator


def sample_t(batch, generator, device, eps=1e-3, antithetic=True):
    u = torch.rand(batch, device=device, generator=generator)
    if antithetic:
        u = (u / batch + torch.arange(batch, device=device) / batch) % 1
    return u * (1 - eps) + eps


def corrupt(ids, t, generator, mask_id, ignore_first=True):
    """i.i.d. masking with probability t per sequence. Returns (noisy, masked)."""
    masked = torch.rand(ids.shape, device=ids.device, generator=generator) <= t[:, None]
    if ignore_first:
        masked[:, 0] = False
    return torch.where(masked, torch.full_like(ids, mask_id), ids), masked


VOCAB_MULTIPLE = 64


def vocab_logits(z, weight, bias, mask_id, multiple=VOCAB_MULTIPLE):
    """fp32 logits of a vocabulary head, with the MASK class at -inf (SUBS parameterization).

    The head is zero-padded to a multiple of 64 classes for the matmul only:
    with 50,259 classes cuBLAS falls back to unaligned kernels, which on an
    H200 run the head GEMM 6x slower (42 vs 258 TFLOP/s) and the
    cross-entropy chunk 2.2x slower. The padded classes get -inf logits, so
    every softmax, loss and gradient is the same as without padding (only the
    GEMM kernel, i.e. float rounding, differs). Parameters keep their shapes.
    Returns logits with the padded width; labels never index the padding.
    """
    extra = (-weight.shape[0]) % multiple
    if extra:
        weight = F.pad(weight, (0, 0, 0, extra))
        bias = F.pad(bias, (0, extra)) if bias is not None else None
    logits = F.linear(z, weight, bias).float()
    logits[..., mask_id] = float("-inf")
    if extra:
        logits[..., -extra:] = float("-inf")
    return logits


def _ce_chunk(z, weight, bias, labels, scales, mask_id):
    logits = vocab_logits(z, weight, bias, mask_id)
    return (F.cross_entropy(logits, labels, reduction="none") * scales).sum()


def chunked_ce(z, weight, bias, labels, scales, mask_id, chunk=8192):
    """sum_i scales_i * CE(z_i W^T + b, labels_i), never holding all logits.

    Under grad the logits are recomputed in backward (activation checkpoint).
    The MASK class is excluded (SUBS parameterization).
    """
    total = z.new_zeros((), dtype=torch.float32)
    for start in range(0, z.shape[0], chunk):
        args = (z[start:start + chunk], weight, bias, labels[start:start + chunk],
                scales[start:start + chunk], mask_id)
        if torch.is_grad_enabled() and z.requires_grad:
            total = total + checkpoint(_ce_chunk, *args, use_reentrant=False)
        else:
            total = total + _ce_chunk(*args)
    return total


@torch.no_grad()
def row_nll(model, h_rows, c, labels, mask_id, chunk=8192):
    """Per-row -log p(label) from the main head (no reduction)."""
    out = []
    for start in range(0, h_rows.shape[0], chunk):
        z = model.final_features(h_rows[start:start + chunk], c)
        logits = vocab_logits(z, model.out.weight, model.out.bias, mask_id)
        out.append(F.cross_entropy(logits, labels[start:start + chunk], reduction="none"))
    return torch.cat(out) if out else h_rows.new_zeros(0, dtype=torch.float32)


def main_loss(model, h, c, ids, masked, t, token_weight=None, chunk=8192):
    """Sum over masked positions of w(t) * extra * CE, *not* yet normalized."""
    rows = masked.nonzero(as_tuple=True)
    z = model.final_features(h[rows], c)
    scales = (1.0 / t)[rows[0]]
    if token_weight is not None:
        scales = scales * token_weight[rows]
    return chunked_ce(z, model.out.weight, model.out.bias, ids[rows], scales, model.mask_id, chunk)
