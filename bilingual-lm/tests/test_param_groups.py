"""Tests for adamw_param_groups: the four-way optimizer partition behind
--wd / --wd-embed / --betas / --betas-embed / --betas-scalar.

A silent mis-grouping here wastes a whole screen wave (an arm named
"matrices-only wd 0.1" that quietly decays the tied vocab matrix would be
science about the wrong knob), so the partition is pinned by test, the same
way split_parameters was pinned for Muon.

Run directly: .venv/bin/python test_param_groups.py
"""
import copy

import torch
import torch.nn.functional as F

from build_token_model import TokenModel, adamw_param_groups
from muon import split_parameters


def tiny(tie=True):
    torch.manual_seed(0)
    # champion-shaped flags at toy size: tied, swiglu, canon conv, qk-norm,
    # vres, one nope head -- every parameter species the real model has
    return TokenModel(64, 32, 32, 16, slots=4, blocks=2, block_heads=2,
                      dq=8, ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                      tie=tie, qk_norm=True, vres=True)


def by_name(groups):
    return {g["name"]: g for g in groups}


def test_partition_covers_every_param_exactly_once():
    m = tiny()
    ids = [id(p) for g in adamw_param_groups(m) for p in g["params"]]
    want = [id(p) for _, p in m.named_parameters() if p.requires_grad]
    assert sorted(ids) == sorted(want), "params lost or duplicated"
    assert len(ids) == len(set(ids)), "a param appears in two groups"


def test_matrix_group_matches_muon_partition():
    m = tiny()
    muon_side, _ = split_parameters(m)
    got = {id(p) for p in by_name(adamw_param_groups(m))["matrix"]["params"]}
    assert got == {id(p) for p in muon_side}, (
        "matrix group must be exactly the Muon-era block matrices")


def test_embed_group_is_the_tied_vocab_matrix():
    m = tiny()
    g = by_name(adamw_param_groups(m))["embed"]["params"]
    assert [id(p) for p in g] == [id(m.emb.weight)]


def test_untied_head_joins_embed_group():
    m = tiny(tie=False)
    got = {id(p) for p in by_name(adamw_param_groups(m))["embed"]["params"]}
    assert got == {id(m.emb.weight), id(m.fc2.weight)}, (
        "untied head is a vocab-sized lookup and belongs with the embedding")


def test_adapter_group_is_fc1_matrix():
    m = tiny()
    g = by_name(adamw_param_groups(m))["adapter"]["params"]
    assert [id(p) for p in g] == [id(m.fc1.weight)]


def test_hyperparams_land_on_the_right_groups():
    m = tiny()
    gs = by_name(adamw_param_groups(
        m, wd=0.1, wd_embed=0.05, betas=(0.8, 0.95),
        betas_embed=(0.5, 0.9), betas_scalar=(0.7, 0.99)))
    assert gs["matrix"]["weight_decay"] == 0.1
    assert gs["matrix"]["betas"] == (0.8, 0.95)
    assert gs["embed"]["weight_decay"] == 0.05
    assert gs["embed"]["betas"] == (0.5, 0.9)
    # wd is a MATRIX/EMBED knob only: adapter and scalars never decay
    assert gs["adapter"]["weight_decay"] == 0.0
    assert gs["adapter"]["betas"] == (0.8, 0.95)   # falls back to global
    assert gs["scalar"]["weight_decay"] == 0.0
    assert gs["scalar"]["betas"] == (0.7, 0.99)


def test_default_groups_replicate_plain_adam():
    """The no-flag path must stay update-identical to the old
    torch.optim.Adam(model.parameters()) so the one-epoch ruler 0.44050
    stays comparable without a re-run."""
    ma = tiny()
    mb = copy.deepcopy(ma)
    oa = torch.optim.Adam(ma.parameters(), lr=1e-3)
    ob = torch.optim.AdamW(adamw_param_groups(mb), lr=1e-3)
    torch.manual_seed(1)
    xs = torch.randint(0, 64, (20, 4, 16))
    ys = torch.randint(0, 64, (20, 4, 16))
    for x, y in zip(xs, ys):
        for m, o in ((ma, oa), (mb, ob)):
            o.zero_grad()
            logits = m(x)
            F.cross_entropy(logits.reshape(-1, 64), y.reshape(-1)).backward()
            o.step()
    for (na, pa), (nb, pb) in zip(ma.named_parameters(),
                                  mb.named_parameters()):
        assert na == nb
        assert torch.allclose(pa, pb, rtol=1e-6, atol=1e-7), (
            f"{na} diverged: grouped AdamW(wd=0) != plain Adam")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
