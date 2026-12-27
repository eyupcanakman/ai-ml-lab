"""--final-norm: the head reads LayerNorm(h); adding the norm leaves every
other init draw unchanged; an EMA state without the norm still loads."""
import torch

from build_token_model import EMA, TokenModel


def make(**kw):
    torch.manual_seed(0)
    return TokenModel(64, 32, 32, 64, slots=2, blocks=2, block_heads=4, dq=8,
                      ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                      tie=True, qk_norm=True, vres=True, init_scale=0.02,
                      **kw)


def test_head_reads_normed_h():
    m = make(final_norm=True)
    with torch.no_grad():
        m.fnorm.weight.fill_(0.3)
        x = torch.randint(0, 64, (2, 20))
        m.return_h = True
        h = m(x)
        m.return_h = False
        assert torch.allclose(m(x), m.head(h), atol=1e-5)
        # normed: per-position RMS = gain (bias 0, mean removed)
        assert torch.allclose(h.pow(2).mean(-1).sqrt(),
                              torch.full(h.shape[:2], 0.3), atol=1e-3)


def test_same_init_draws():
    a, b = make(), make(final_norm=True)
    sb = b.state_dict()
    for k, v in a.state_dict().items():
        assert torch.equal(v, sb[k]), k
    assert set(sb) - set(a.state_dict()) == {"fnorm.weight", "fnorm.bias"}


def test_ema_loads_without_fnorm():
    e_old = EMA(make(), 0.99)
    m = make(final_norm=True)
    e = EMA(m, 0.99)
    e.load_state_dict(e_old.state_dict())
    i = [k for k, _ in e.named].index("fnorm.weight")
    assert torch.equal(e.avg[i], m.fnorm.weight.detach())


def test_dtype_preserved_under_autocast():
    """CUDA autocast runs LayerNorm in fp32 and RETURNS fp32 (CPU autocast
    does not, so simulate it): the head must still receive the stream's
    dtype, or the fused 32k-way head runs in fp32 (2x step time, 2026-10-08)."""
    m = make(final_norm=True)
    m.return_h = True
    class Fp32Out(torch.nn.Module):            # what CUDA autocast does
        def __init__(self, ln):
            super().__init__()
            self.ln = ln

        def forward(self, h):
            return self.ln(h).float()
    m.fnorm = Fp32Out(m.fnorm)
    x = torch.randint(0, 64, (2, 20))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = m(x)
    assert h.dtype == torch.bfloat16, h.dtype


if __name__ == "__main__":
    test_head_reads_normed_h(); test_same_init_draws()
    test_ema_loads_without_fnorm()
    test_dtype_preserved_under_autocast()
    print("all final-norm tests passed")
