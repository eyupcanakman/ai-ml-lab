"""Tests for --canon-k: the canon conv's kernel size as a knob (was
hardcoded 3). Pinned: default reproduces the old layer exactly, wider
kernels stay causal, and the parameter cost is H * k + H per block.

Run directly: .venv/bin/python test_canon_k.py
"""
import torch

from build_token_model import TokenModel


def tiny(canon_k=3):
    torch.manual_seed(0)
    return TokenModel(64, 32, 32, 16, slots=4, blocks=2, block_heads=2,
                      dq=8, ff_mult=2, swiglu=True, tie=True, canon=True,
                      canon_k=canon_k)


def test_default_matches_old_shapes():
    m = tiny()
    w = m.blocks[0].cv.weight
    assert tuple(w.shape) == (32, 1, 3), "default must stay the old 3-tap"


def test_param_cost_is_h_times_k_plus_h():
    p3 = sum(p.numel() for p in tiny(3).parameters())
    p5 = sum(p.numel() for p in tiny(5).parameters())
    assert p5 - p3 == 2 * (32 * 2), (
        "k 3->5 must add H*(k_delta) weights per block, nothing else")


def test_wider_kernel_stays_causal():
    m = tiny(5)
    for blk in m.blocks:      # make the conv nonzero so a leak would show
        torch.nn.init.normal_(blk.cv.weight, std=0.5)
    x = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        base = m(x)
        x2 = x.clone()
        x2[0, -1] = (x2[0, -1] + 1) % 64          # change ONLY the last token
        moved = m(x2)
    diff = (base - moved).abs().max(-1).values[0]  # per position
    assert diff[:-1].max().item() == 0.0, (
        "changing the last token must not move any earlier position")
    assert diff[-1].item() > 0.0, "the changed position itself must move"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
