"""--parallel-block: out = x + attn(LN(x)) + mlp(LN(x)) with ONE LayerNorm.

1. a parallel block computes exactly that formula (checked by hand)
2. the parallel model has exactly one LayerNorm (2*H params) fewer per block
3. it trains (loss and gradients finite) and composes with --doc-mask
"""
import torch

from build_token_model import Block, TokenModel


def test_block_formula():
    torch.manual_seed(0)
    b = Block(32, 64, heads=4, dq=8, ff_mult=2, swiglu=True, nope_heads=1,
              qk_norm=True, init_scale=0.02, parallel=True).eval()
    x = torch.randn(2, 20, 32)
    with torch.no_grad():
        out, _ = b(x)
        hn = b.n1(x)
        want = x + b.attn(hn)[0] + b.mlp(hn)
    assert torch.allclose(out, want, atol=1e-6)
    assert not hasattr(b, "n2")


def make(parallel, **kw):
    torch.manual_seed(0)
    return TokenModel(64, 32, 32, 64, slots=2, blocks=3, block_heads=4, dq=8,
                      ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                      tie=True, qk_norm=True, vres=True, init_scale=0.02,
                      parallel=parallel, **kw)


def test_param_count():
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(make(False)) - n(make(True)) == 3 * 2 * 32      # 3 blocks x LN(32)


def test_trains_with_doc_mask():
    m = make(True, doc_mask=True)
    x = torch.randint(0, 64, (2, 40))
    x[:, 15] = 0                                    # a document separator
    loss = torch.nn.functional.cross_entropy(m(x).reshape(-1, 64),
                                             x.roll(-1, 1).reshape(-1))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters()
               if p.grad is not None)


if __name__ == "__main__":
    test_block_formula()
    test_param_count()
    test_trains_with_doc_mask()
    print("all parallel-block tests passed")
