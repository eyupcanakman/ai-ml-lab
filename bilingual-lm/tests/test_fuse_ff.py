"""Tests for --fuse-ff: SwiGLU's up (ff1) and gate (ffg) matrices stored as
one Linear (ff12), sliced apart at use, same trick as Wqkv.

Row-layout convention pinned here: ff12 rows [0:ff] are the UP rows (old
ff1), rows [ff:2*ff] are the GATE rows (old ffg). The fusion must be
math-identical given equal weights; the only intended effect is speed.

Run directly: .venv/bin/python test_fuse_ff.py
"""
import torch
import torch.nn.functional as F

from build_token_model import TokenModel, adamw_param_groups
from muon import split_parameters


def pair(seed=0):
    """An unfused model and its fused twin carrying identical weights."""
    torch.manual_seed(seed)
    kw = dict(slots=4, blocks=2, block_heads=2, dq=8, ff_mult=3,
              swiglu=True, nope_heads=1, canon=True, tie=True,
              qk_norm=True, vres=True)
    a = TokenModel(64, 32, 32, 16, **kw)
    b = TokenModel(64, 32, 32, 16, fuse_ff=True, **kw)
    sd = a.state_dict()
    fused = {}
    for k, v in sd.items():
        if ".ff1." in k or ".ffg." in k:
            continue
        fused[k] = v
    for i, blk in enumerate(a.blocks):
        ff = blk.ff1.weight.shape[0]
        w = torch.cat([blk.ff1.weight, blk.ffg.weight], 0)
        bias = torch.cat([blk.ff1.bias, blk.ffg.bias], 0)
        fused[f"blocks.{i}.ff12.weight"] = w
        fused[f"blocks.{i}.ff12.bias"] = bias
    b.load_state_dict(fused)
    return a, b


def test_param_count_unchanged():
    a, b = pair()
    na = sum(p.numel() for p in a.parameters())
    nb = sum(p.numel() for p in b.parameters())
    assert na == nb, f"fusion must not change the parameter count ({na} vs {nb})"


def test_fused_matches_unfused_forward():
    a, b = pair()
    torch.manual_seed(1)
    x = torch.randint(0, 64, (3, 16))
    with torch.no_grad():
        ya, yb = a(x), b(x)
    assert torch.allclose(ya, yb, rtol=1e-5, atol=1e-6), (
        f"forward diverged: max diff {(ya - yb).abs().max().item():.2e}")


def test_fused_matches_unfused_gradients():
    a, b = pair()
    torch.manual_seed(2)
    x = torch.randint(0, 64, (3, 16))
    y = torch.randint(0, 64, (3, 16))
    for m in (a, b):
        F.cross_entropy(m(x).reshape(-1, 64), y.reshape(-1)).backward()
    assert torch.allclose(a.emb.weight.grad, b.emb.weight.grad,
                          rtol=1e-5, atol=1e-6), "shared-param grads diverged"
    for i, blk in enumerate(a.blocks):
        ff = blk.ff1.weight.shape[0]
        g = b.blocks[i].ff12.weight.grad
        assert torch.allclose(blk.ff1.weight.grad, g[:ff],
                              rtol=1e-5, atol=1e-6), f"block {i} up-grad"
        assert torch.allclose(blk.ffg.weight.grad, g[ff:],
                              rtol=1e-5, atol=1e-6), f"block {i} gate-grad"


def test_fused_layer_lands_in_matrix_group_and_muon_side():
    _, b = pair()
    groups = {g["name"]: g for g in adamw_param_groups(b)}
    ids = {id(p) for p in groups["matrix"]["params"]}
    muon_side, _ = split_parameters(b)
    for i, blk in enumerate(b.blocks):
        w = blk.ff12.weight
        assert id(w) in ids, f"blocks.{i}.ff12.weight not in matrix group"
        assert id(w) in {id(p) for p in muon_side}, (
            f"blocks.{i}.ff12.weight not on the Muon side")
        assert getattr(w, "_muon_splits", None) == [w.shape[0] // 2], (
            "ff12 must be orthogonalised as separate up and gate matrices")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} tests passed")
