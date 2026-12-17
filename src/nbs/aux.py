"""Neighbor-prediction auxiliaries (the spatial arms) and the S3 reweighting.

Every auxiliary arm scores pairs (i, j = i + d) with

* i (the *source*) masked and j (the *target*) masked,
* no boundary token (EOS/PAD) anywhere from i to j inclusive,
* weight lambda per offset, the main loss's w(t) and the main denominator,
* a private stack and a zero-initialized vocabulary head per offset, read from
  h^{N-1}_i (``layer``), dropped at inference.

Arms (``aux.kind = pair``) differ only in which terms enter z and in the label:

=========  =======================================  ==========================
arm        z (before z <- z + MLP(LN z), final norm)  label
=========  =======================================  ==========================
ENP        h_i + W LN(h_j)                           x_j  (neighbor)
ENP-src    h_i + W LN(sg h_j)                        x_j
ENP-copy   sg h_i + W LN(h_j)                        x_j
S2-sg      h_i + W LN(sg h_j)                        x_i  (source; label swap of ENP-src)
SNP        h_i                                       x_j
S5         h_i                                       x_i  (label swap of SNP)
Far NP     ENP at d = +-16                           x_j
=========  =======================================  ==========================

Hollow BNP / hollow-S / BNP (``aux.kind = block``) are in ``BlockAux`` below.

S3 (``aux.kind = reweight``) has no auxiliary module: masked token j's main
loss is weighted by (1 + lambda * n_j), n_j = number of masked +-1 neighbors
of j that NP would pair with j (Prop. 1(ii) of the proposal).
"""
import torch
from torch import nn

from .diffusion import chunked_ce
from .model import FP32LayerNorm, modulate, rotate_half


def pair_select(clean, masked, boundary_ids, offset):
    """Boolean (B, L-|d|) selection; column k is source k (d>0) or k+|d| (d<0).

    Returns (selection, source_start): the source position of column k is
    ``k + source_start`` and the target is ``source + offset``.
    """
    batch, length = clean.shape
    d = abs(int(offset))
    if d == 0 or d >= length:
        raise ValueError("offset must be a nonzero integer smaller than the sequence length")
    content = ~torch.isin(clean, torch.as_tensor(list(boundary_ids), device=clean.device))
    width = length - d
    source_start = 0 if offset > 0 else d
    target_start = d if offset > 0 else 0
    selected = masked[:, source_start:source_start + width] & masked[:, target_start:target_start + width]
    # every position in the span [min(i, j), max(i, j)] must be content
    for shift in range(d + 1):
        selected = selected & content[:, shift:shift + width]
    return selected, source_start


def neighbor_counts(clean, masked, boundary_ids, offsets=(-1, 1)):
    """n_j: number of offsets d such that (j - d -> j) is a selected pair."""
    counts = torch.zeros(clean.shape, dtype=torch.float32, device=clean.device)
    for offset in offsets:
        selected, source_start = pair_select(clean, masked, boundary_ids, offset)
        target_start = source_start + offset
        counts[:, target_start:target_start + selected.shape[1]] += selected.float()
    return counts


class PairBranch(nn.Module):
    """z = own [+ W LN(partner)]; z += MLP(LN z); final norm (adaLN); zero head."""

    def __init__(self, dim, cond_dim, vocab_size, use_partner):
        super().__init__()
        self.use_partner = use_partner
        if use_partner:
            self.partner_norm = nn.LayerNorm(dim)
            self.partner = nn.Linear(dim, dim)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim))
        self.final_norm = FP32LayerNorm(dim)
        self.final_modulation = nn.Linear(cond_dim, 2 * dim)
        nn.init.zeros_(self.final_modulation.weight)
        nn.init.zeros_(self.final_modulation.bias)
        self.head = nn.Linear(dim, vocab_size)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def features(self, own, partner, c):
        z = own
        if self.use_partner:
            z = z + self.partner(self.partner_norm(partner))
        z = z + self.mlp(self.mlp_norm(z))
        shift, scale = self.final_modulation(c).chunk(2, dim=-1)
        return modulate(self.final_norm(z), shift, scale)


class PairAux(nn.Module):
    def __init__(self, cfg, dim, cond_dim, vocab_size):
        super().__init__()
        self.offsets = [int(o) for o in cfg["offsets"]]
        self.partner = cfg.get("partner", "grad")   # grad | sg | none
        self.own = cfg.get("own", "grad")           # grad | sg
        self.label = cfg.get("label", "neighbor")   # neighbor | source
        self.weight = float(cfg.get("weight", 0.25))
        self.layer = int(cfg.get("layer", 11))
        self.chunk = int(cfg.get("chunk", 8192))
        if self.partner not in ("grad", "sg", "none") or self.own not in ("grad", "sg"):
            raise ValueError("aux.partner must be grad|sg|none and aux.own grad|sg")
        if self.label not in ("neighbor", "source"):
            raise ValueError("aux.label must be neighbor or source")
        self.branches = nn.ModuleDict({str(o): PairBranch(dim, cond_dim, vocab_size, self.partner != "none")
                                       for o in self.offsets})

    def loss(self, h_layer, c, clean, masked, t, denominator, boundary_ids, mask_id, token_weight=None,
             rope=None):
        """Weighted auxiliary loss (already divided by the main denominator)."""
        total = h_layer.new_zeros((), dtype=torch.float32)
        stats = {}
        for offset in self.offsets:
            branch = self.branches[str(offset)]
            selected, source_start = pair_select(clean, masked, boundary_ids, offset)
            rows, columns = selected.nonzero(as_tuple=True)
            source = columns + source_start
            target = source + offset
            own = h_layer[rows, source]
            if self.own == "sg":
                own = own.detach()
            partner = None
            if self.partner != "none":
                partner = h_layer[rows, target]
                if self.partner == "sg":
                    partner = partner.detach()
            z = branch.features(own, partner, c)
            scored = target if self.label == "neighbor" else source
            scales = (1.0 / t)[rows]
            if token_weight is not None:
                scales = scales * token_weight[rows, scored]
            ce = chunked_ce(z, branch.head.weight, branch.head.bias, clean[rows, scored], scales, mask_id, self.chunk)
            # keep every branch parameter in the graph even with zero pairs
            anchor = sum(p.reshape(-1)[0] * 0 for p in branch.parameters())
            term = (ce + anchor) / denominator
            total = total + self.weight * term
            stats[f"aux{offset:+d}"] = term.detach()
            stats[f"pairs{offset:+d}"] = torch.tensor(float(rows.numel()), device=h_layer.device)
        return total, stats


class BlockAux(nn.Module):
    """Block NP (BNP) and hollow block NP (``aux.kind = block``).

    Per offset d, a private, newly initialized DiT block (same type as the
    trunk's, adaLN gates zero-initialized) runs over h^{N-1} of the whole
    sequence, then a private final norm and a zero-initialized head score the
    selected pairs at the source rows. With ``hollow: true`` query i cannot
    attend to key i + d (the target); every other key, including i itself,
    stays visible. Hollow-S is the same block and mask with ``label: source``.

    The trainer reseeds the CUDA RNG per (seed, update, micro-batch) before the
    trunk runs, so the private block's dropout never shifts the trunk's.
    """

    def __init__(self, cfg, dim, heads, cond_dim, vocab_size, dropout):
        super().__init__()
        from .model import Block
        self.offsets = [int(o) for o in cfg["offsets"]]
        self.hollow = bool(cfg.get("hollow", True))
        self.label = cfg.get("label", "neighbor")
        self.weight = float(cfg.get("weight", 0.25))
        self.layer = int(cfg.get("layer", 11))
        self.chunk = int(cfg.get("chunk", 8192))
        if self.label not in ("neighbor", "source"):
            raise ValueError("aux.label must be neighbor or source")
        self.blocks = nn.ModuleDict({str(o): Block(dim, heads, cond_dim, dropout) for o in self.offsets})
        self.norms = nn.ModuleDict({str(o): FP32LayerNorm(dim) for o in self.offsets})
        self.modulations = nn.ModuleDict({str(o): nn.Linear(cond_dim, 2 * dim) for o in self.offsets})
        self.heads = nn.ModuleDict({str(o): nn.Linear(dim, vocab_size) for o in self.offsets})
        for o in self.offsets:
            for layer in (self.modulations[str(o)], self.heads[str(o)]):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    @staticmethod
    def hollow_mask(length, offset, device):
        """Boolean (1, 1, L, L) SDPA mask (True = may attend), False at (i, i + offset)."""
        allowed = torch.ones(length, length, dtype=torch.bool, device=device)
        rows = torch.arange(max(0, -offset), min(length, length - offset), device=device)
        allowed[rows, rows + offset] = False
        return allowed[None, None]

    def run_block(self, offset, h_layer, c, cos, sin):
        mask = self.hollow_mask(h_layer.shape[1], offset, h_layer.device) if self.hollow else None
        return self.blocks[str(offset)](h_layer, cos, sin, c, mask)

    def loss(self, h_layer, c, clean, masked, t, denominator, boundary_ids, mask_id, token_weight=None,
             rope=None):
        total = h_layer.new_zeros((), dtype=torch.float32)
        stats = {}
        cos, sin = rope
        for offset in self.offsets:
            out = self.run_block(offset, h_layer, c, cos, sin)
            selected, source_start = pair_select(clean, masked, boundary_ids, offset)
            rows, columns = selected.nonzero(as_tuple=True)
            source = columns + source_start
            target = source + offset
            shift, scale = self.modulations[str(offset)](c).chunk(2, dim=-1)
            z = modulate(self.norms[str(offset)](out[rows, source]), shift, scale)
            scored = target if self.label == "neighbor" else source
            scales = (1.0 / t)[rows]
            if token_weight is not None:
                scales = scales * token_weight[rows, scored]
            head = self.heads[str(offset)]
            ce = chunked_ce(z, head.weight, head.bias, clean[rows, scored], scales, mask_id, self.chunk)
            anchor = sum(p.reshape(-1)[0] * 0 for name in ("blocks", "norms", "modulations", "heads")
                         for p in getattr(self, name)[str(offset)].parameters())
            term = (ce + anchor) / denominator
            total = total + self.weight * term
            stats[f"aux{offset:+d}"] = term.detach()
            stats[f"pairs{offset:+d}"] = torch.tensor(float(rows.numel()), device=h_layer.device)
        return total, stats

    @torch.no_grad()
    def attention_stats(self, h_layer, c, cos, sin, clean, masked, boundary_ids):
        """Distributed-reading readout: at selected source queries, the private block's
        attention entropy (nats, averaged over heads) and its mass on the query itself."""
        result = {}
        for offset in self.offsets:
            block = self.blocks[str(offset)]
            batch, length, dim = h_layer.shape
            shift_msa, scale_msa = block.adaLN_modulation(c)[:, None].chunk(6, dim=2)[:2]
            h = modulate(block.norm1(h_layer), shift_msa, scale_msa)
            qkv = block.attn_qkv(h).view(batch, length, 3, block.heads, dim // block.heads).float()
            q, k, _ = qkv.unbind(2)
            cos_, sin_ = cos[None, :, None, :], sin[None, :, None, :]
            q = q * cos_ + rotate_half(q) * sin_
            k = k * cos_ + rotate_half(k) * sin_
            scores = torch.einsum("bihd,bjhd->bhij", q, k) / (q.shape[-1] ** 0.5)
            if self.hollow:
                scores = scores.masked_fill(~self.hollow_mask(length, offset, scores.device), float("-inf"))
            attn = scores.softmax(-1)
            selected, source_start = pair_select(clean, masked, boundary_ids, offset)
            rows, columns = selected.nonzero(as_tuple=True)
            source = columns + source_start
            a = attn[rows, :, source]                      # (pairs, heads, L)
            entropy = -(a.clamp_min(1e-12).log() * a).sum(-1).mean()
            self_mass = a.gather(2, source[:, None, None].expand(-1, a.shape[1], 1)).mean()
            target_mass = a.gather(2, (source + offset)[:, None, None].expand(-1, a.shape[1], 1)).mean()
            result[offset] = dict(entropy=float(entropy), self_mass=float(self_mass),
                                  target_mass=float(target_mass), pairs=int(rows.numel()))
        return result


def build_aux(cfg, model_cfg, vocab_size):
    kind = cfg.get("kind", "none")
    if kind in ("none", "reweight"):
        return None
    if kind == "pair":
        return PairAux(cfg, model_cfg["dim"], model_cfg["cond_dim"], vocab_size)
    if kind == "block":
        return BlockAux(cfg, model_cfg["dim"], model_cfg["heads"], model_cfg["cond_dim"], vocab_size,
                        model_cfg["dropout"])
    raise ValueError(f"unknown aux.kind {kind!r}")
