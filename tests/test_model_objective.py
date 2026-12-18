import torch
from torch.nn import functional as F

from nbs.diffusion import chunked_ce, corrupt, cuda_generator, mix_seed, sample_t
from nbs.model import DiT


def test_zero_init_gives_uniform_logits():
    model = DiT(100, 99, dim=32, heads=4, blocks=2, cond_dim=8)
    ids = torch.randint(0, 99, (2, 16))
    with torch.no_grad():
        h, _, c = model.trunk(ids)
        logits = model.logits(h, c)
    assert torch.allclose(logits, torch.zeros_like(logits))


def test_cold_carry_adds_bias_only():
    model = DiT(100, 99, dim=32, heads=4, blocks=2, cond_dim=8, carry=True)
    with torch.no_grad():
        model.carry_norm.bias.normal_()
    ids = torch.randint(0, 99, (2, 16))
    with torch.no_grad():
        cold = model.trunk(ids)[0]
        zero = model.trunk(ids, torch.zeros(2, 16, 32))[0]
    assert torch.allclose(cold, zero)


def test_capture_indexing():
    model = DiT(100, 99, dim=32, heads=4, blocks=3, cond_dim=8)
    ids = torch.randint(0, 99, (1, 8))
    with torch.no_grad():
        h, captured, c = model.trunk(ids, capture=(0, 1, 3))
        x = model.embed[ids]
        cos, sin = model.rope(8, ids.device)
        x1 = model.blocks[0](x, cos, sin, c)
    assert torch.allclose(captured[0], x) and torch.allclose(captured[1], x1) and torch.allclose(captured[3], h)


def test_sample_t_and_corrupt():
    gen = torch.Generator().manual_seed(0)
    t = sample_t(512, gen, "cpu", eps=1e-3, antithetic=True)
    assert t.min() >= 1e-3 and t.max() <= 1
    # antithetic: one draw per 1/512 stratum
    strata = torch.floor((t - 1e-3) / (1 - 1e-3) * 512).long().clamp(max=511)
    assert len(torch.unique(strata)) == 512
    ids = torch.randint(0, 50, (512, 64))
    noisy, masked = corrupt(ids, t, gen, 99)
    assert not masked[:, 0].any()
    assert (noisy[masked] == 99).all() and (noisy[~masked] == ids[~masked]).all()
    rate = masked[:, 1:].float().mean(1)
    assert torch.corrcoef(torch.stack([rate, t]))[0, 1] > 0.95


def test_chunked_ce_matches_plain():
    z = torch.randn(50, 16, requires_grad=True)
    w, b = torch.randn(10, 16), torch.randn(10)
    labels = torch.randint(0, 9, (50,))
    scales = torch.rand(50)
    got = chunked_ce(z, w, b, labels, scales, mask_id=9, chunk=7)
    logits = F.linear(z, w, b)
    logits[:, 9] = float("-inf")
    want = (F.cross_entropy(logits, labels, reduction="none") * scales).sum()
    assert torch.allclose(got, want, atol=1e-5)
    g1, = torch.autograd.grad(got, z)
    g2, = torch.autograd.grad(want, z)
    assert torch.allclose(g1, g2, atol=1e-5)


def test_mix_seed_deterministic_and_distinct():
    assert mix_seed(1, "noise", 5) == mix_seed(1, "noise", 5)
    assert len({mix_seed(1, "noise", u) for u in range(1000)}) == 1000
    assert mix_seed(1, "noise", 5) != mix_seed(2, "noise", 5)


def test_vocab_padding_leaves_loss_and_gradients_unchanged():
    from torch.nn import functional as F
    from nbs.diffusion import _ce_chunk, vocab_logits
    torch.manual_seed(0)
    vocab, dim, n, mask_id = 50, 16, 12, 49
    z = torch.randn(n, dim, dtype=torch.float64, requires_grad=True)
    w = torch.randn(vocab, dim, dtype=torch.float64, requires_grad=True)
    b = torch.randn(vocab, dtype=torch.float64, requires_grad=True)
    labels = torch.randint(0, vocab - 1, (n,))
    scales = torch.rand(n, dtype=torch.float64)
    padded = _ce_chunk(z, w, b, labels, scales, mask_id)            # 50 -> 64 classes
    grads = torch.autograd.grad(padded, (z, w, b))
    logits = F.linear(z, w, b)
    logits = logits.masked_fill(torch.arange(vocab) == mask_id, float("-inf"))
    plain = (F.cross_entropy(logits, labels, reduction="none") * scales).sum()
    reference = torch.autograd.grad(plain, (z, w, b))
    assert vocab_logits(z, w, b, mask_id).shape == (n, 64)
    assert torch.allclose(padded.double(), plain, atol=1e-6)
    for got, want in zip(grads, reference):
        assert got.shape == want.shape and torch.allclose(got.double(), want, atol=1e-6)
