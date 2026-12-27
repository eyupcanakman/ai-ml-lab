"""Tests for decoupled weight decay on the Muon path (added 2026-08-30).

Why this exists: weight decay 0.1 on the block matrices is our largest
adopted lever, and Muon owns EXACTLY those matrices. Until now --wd was
silently dropped whenever --muon was passed, so Muon's own screen
(-0.0029 raw, -0.0014 at equal wall clock) was measured against a base
that no longer exists.

The decay must be DECOUPLED, and the reason is stronger here than in
Adam: Muon orthogonalises the update, so an L2 term folded into the
gradient would be normalised away almost entirely and the decay would
quietly do nothing. These tests pin that it shrinks the weight itself.

Run directly: .venv/bin/python test_muon_wd.py
"""
import torch

from muon import Muon


def one_step(wd, lr=0.1, w0=2.0, grad=0.0):
    p = torch.nn.Parameter(torch.full((4, 4), w0))
    opt = Muon([p], lr=lr, momentum=0.0, nesterov=False, wd=wd)
    p.grad = torch.full((4, 4), grad)
    opt.step()
    return p.detach()


def test_zero_wd_is_the_old_behaviour():
    """Default must reproduce the optimizer exactly as it was screened."""
    assert torch.equal(one_step(0.0, grad=0.0), torch.full((4, 4), 2.0))
    print("ok: wd=0 leaves the weight untouched when the gradient is zero")


def test_decay_shrinks_the_weight_by_lr_times_wd():
    """With no gradient signal, the ONLY effect is the multiplicative
    shrink, so the arithmetic is checkable exactly."""
    lr, wd, w0 = 0.1, 0.5, 2.0
    got = one_step(wd, lr=lr, w0=w0, grad=0.0)
    want = w0 * (1 - lr * wd)                       # 2.0 * 0.95 = 1.9
    assert torch.allclose(got, torch.full((4, 4), want)), (got[0, 0], want)
    print(f"ok: decay shrinks 2.0 -> {want} for lr {lr}, wd {wd}")


def test_decay_is_decoupled_not_an_l2_gradient():
    """The point of the whole exercise. An L2 term added to the gradient
    would be orthogonalised along with everything else and mostly
    vanish; a decoupled shrink survives. So decaying a weight whose
    gradient is LARGE must still move it by exactly lr*wd more than the
    same step without decay."""
    lr, wd = 0.1, 0.5
    with_decay = one_step(wd, lr=lr, grad=3.0)
    without = one_step(0.0, lr=lr, grad=3.0)
    # the orthogonalised update is identical in both; the gap is the shrink
    gap = (without - with_decay)
    assert torch.allclose(gap, torch.full((4, 4), 2.0 * lr * wd), atol=1e-5), \
        gap[0, 0]
    print("ok: the decay is decoupled -- its effect is independent of the "
          "gradient, so orthogonalisation cannot erase it")


def test_splits_are_decayed_too():
    """Wqkv carries _muon_splits so its Q/K/V regions orthogonalise
    separately. Every region must still be decayed, or part of a fused
    matrix would quietly escape the decay."""
    p = torch.nn.Parameter(torch.full((8, 4), 2.0))
    p._muon_splits = [2, 2]
    opt = Muon([p], lr=0.1, momentum=0.0, nesterov=False, wd=0.5)
    p.grad = torch.zeros(8, 4)
    opt.step()
    assert torch.allclose(p.detach(), torch.full((8, 4), 1.9)), p[0, 0]
    print("ok: every split region of a fused matrix is decayed")


if __name__ == "__main__":
    test_zero_wd_is_the_old_behaviour()
    test_decay_shrinks_the_weight_by_lr_times_wd()
    test_decay_is_decoupled_not_an_l2_gradient()
    test_splits_are_decayed_too()
    print("all muon-wd tests passed")
