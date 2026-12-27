"""--qk-gain-max: clamp_qk_gains bounds every qk-norm gain entry and touches
nothing else; a model whose gains are already inside the cap is unchanged."""
import torch

from build_token_model import TokenModel, clamp_qk_gains


def make():
    torch.manual_seed(0)
    return TokenModel(64, 32, 32, 64, slots=2, blocks=3, block_heads=4, dq=8,
                      ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                      tie=True, qk_norm=True, vres=True, init_scale=0.02)


def test_clamp():
    m = make()
    with torch.no_grad():
        m.blocks[2].qn.weight.copy_(torch.linspace(-30, 30, 8))
        m.blocks[2].kn.weight.fill_(25.0)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    clamp_qk_gains(m, 10.0)
    after = m.state_dict()
    for k in before:
        if k in ("blocks.2.qn.weight", "blocks.2.kn.weight"):
            assert after[k].abs().max() <= 10.0
            inside = before[k].abs() <= 10.0
            assert torch.equal(after[k][inside], before[k][inside])
        else:
            assert torch.equal(after[k], before[k]), k


def test_healthy_untouched():
    m = make()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    clamp_qk_gains(m, 10.0)
    for k, v in m.state_dict().items():
        assert torch.equal(v, before[k]), k


if __name__ == "__main__":
    test_clamp(); test_healthy_untouched()
    print("all qk-gain-max tests passed")
