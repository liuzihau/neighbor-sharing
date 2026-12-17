import torch

from nbs.aux import BlockAux, PairAux, neighbor_counts, pair_select
from nbs.config import compose

BOUNDARY = [50256, 50257, 50258]


def test_pair_select_rules():
    clean = torch.tensor([[1, 2, 3, 50256, 5, 6, 7]])
    masked = torch.tensor([[0, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    selected, start = pair_select(clean, masked, BOUNDARY, 1)
    sources = (selected[0].nonzero()[:, 0] + start).tolist()
    # (1,2) ok; (2,3) crosses EOS -> no; (3,4) EOS source -> no; (4,5) ok; (5,6) target unmasked -> no
    assert sources == [1, 4]
    selected, start = pair_select(clean, masked, BOUNDARY, -1)
    assert (selected[0].nonzero()[:, 0] + start).tolist() == [2, 5]
    selected, start = pair_select(clean, masked, BOUNDARY, 2)
    assert (selected[0].nonzero()[:, 0] + start).tolist() == []   # every span crosses EOS or an unmasked end


def test_neighbor_counts():
    clean = torch.tensor([[1, 2, 3, 4, 5]])
    masked = torch.tensor([[0, 1, 1, 1, 0]], dtype=torch.bool)
    assert neighbor_counts(clean, masked, BOUNDARY).tolist() == [[0, 1, 2, 1, 0]]


def test_hollow_block_cannot_see_target():
    torch.manual_seed(0)
    cfg = compose("hollow_bnp")["aux"]
    aux = BlockAux(cfg, dim=32, heads=4, cond_dim=8, vocab_size=50, dropout=0.0)
    block = aux.blocks["1"]
    with torch.no_grad():   # make the private block non-trivial (gates are zero at init)
        block.adaLN_modulation.bias.normal_()
    h = torch.randn(1, 10, 32)
    c = torch.randn(1, 8)
    inv = 1.0 / (10000 ** (torch.arange(0, 8, 2).float() / 8))
    emb = torch.cat([torch.outer(torch.arange(10.0), inv)] * 2, -1)
    cos, sin = emb.cos(), emb.sin()
    out = aux.run_block(1, h, c, cos, sin)
    h2 = h.clone()
    h2[0, 5] += 10 * torch.randn(32)
    out2 = aux.run_block(1, h2, c, cos, sin)
    assert torch.allclose(out[0, 4], out2[0, 4], atol=1e-5), "query 4 must not see key 5 (offset +1)"
    assert not torch.allclose(out[0, 3], out2[0, 3], atol=1e-3), "query 3 still sees key 5"
    aux_minus = aux.run_block(-1, h, c, cos, sin)  # offset -1 block is a different module; just runs
    assert aux_minus.shape == h.shape


def test_label_swaps_differ_only_in_label():
    for arm, control in (("enp_src", "s2_sg"), ("snp", "s5"), ("hollow_bnp", "hollow_s")):
        a, b = compose(arm), compose(control)
        a.pop("arm"), b.pop("arm")
        assert a["aux"].pop("label") == "neighbor" and b["aux"].pop("label") == "source"
        assert a == b, (arm, control)


def test_snp_has_no_partner_and_enp_src_stops_gradient():
    assert compose("snp")["aux"]["partner"] == "none"
    assert compose("enp_src")["aux"]["partner"] == "sg"
    assert compose("enp_copy")["aux"]["own"] == "sg"


def test_pair_aux_zero_init_loss_is_uniform():
    cfg = compose("enp")["aux"]
    aux = PairAux(cfg, dim=16, cond_dim=4, vocab_size=20)
    h = torch.randn(2, 12, 16)
    clean = torch.randint(0, 18, (2, 12))
    masked = torch.ones(2, 12, dtype=torch.bool)
    masked[:, 0] = False
    t = torch.full((2,), 0.5)
    total, stats = aux.loss(h, torch.randn(1, 4), clean, masked, t, denominator=24, boundary_ids=BOUNDARY,
                            mask_id=19)
    pairs = stats["pairs+1"] + stats["pairs-1"]
    expected = 0.25 * pairs * torch.log(torch.tensor(19.0)) / 0.5 / 24
    assert torch.allclose(total, expected, rtol=1e-4)
