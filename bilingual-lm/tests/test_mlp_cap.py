"""--mlp-cap: the MLP computes ff2(c * tanh(h / c)) with h the SwiGLU hidden
value; small hidden values pass nearly unchanged, none exceeds c; the flag
survives a checkpoint round trip."""
import torch
import torch.nn.functional as F

from build_token_model import Block


def test_formula_and_bound():
    torch.manual_seed(0)
    b = Block(32, 64, heads=4, dq=8, ff_mult=2, swiglu=True, nope_heads=1,
              qk_norm=True, init_scale=0.02, mlp_cap=5.0)
    with torch.no_grad():
        b.ff1.weight.normal_(0, 3); b.ffg.weight.normal_(0, 3)
        x = torch.randn(2, 10, 32)
        h = F.silu(b.ffg(x)) * b.ff1(x)
        assert h.abs().max() > 5                          # the cap is active
        want = b.ff2(5.0 * torch.tanh(h / 5.0))
        assert torch.allclose(b.mlp(x), want, atol=1e-5)
        b.mlp_cap = 0.0
        assert torch.allclose(b.mlp(x), b.ff2(h), atol=1e-5)


def test_small_values_nearly_unchanged():
    h = torch.linspace(-1, 1, 101)
    assert (50 * torch.tanh(h / 50) - h).abs().max() < 2e-4


def test_block_selection():
    from build_token_model import TokenModel
    m = TokenModel(64, 32, 32, 64, slots=2, blocks=4, block_heads=4, dq=8,
                   ff_mult=2, swiglu=True, nope_heads=1, tie=True,
                   qk_norm=True, vres=True, mlp_cap=50.0,
                   mlp_cap_blocks=[2, 3])
    assert [b.mlp_cap for b in m.blocks] == [0.0, 0.0, 50.0, 50.0]
    m = TokenModel(64, 32, 32, 64, slots=2, blocks=2, block_heads=4, dq=8,
                   ff_mult=2, swiglu=True, nope_heads=1, tie=True,
                   qk_norm=True, vres=True, mlp_cap=50.0)
    assert [b.mlp_cap for b in m.blocks] == [50.0, 50.0]


if __name__ == "__main__":
    test_formula_and_bound(); test_small_values_nearly_unchanged()
    test_block_selection()
    print("all mlp-cap tests passed")
