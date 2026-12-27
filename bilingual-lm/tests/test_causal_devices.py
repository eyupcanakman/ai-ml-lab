"""The model is causal on every device and precision: outputs at positions
0..t never move when only tokens after t change. PyTorch 2.13's MPS
attention broke this for 16-bit inputs with narrower A/B rows than C rows
(2026-10-09); the 16-bit MPS cases here pin the workaround."""
import torch

from build_token_model import TokenModel


def check(dev, dtype):
    torch.manual_seed(0)
    m = TokenModel(68, 256, 256, 256, 4, 2, 4, 32, 4, swiglu=True,
                   nope_heads=1, canon=True, tie=True, qk_norm=True,
                   vres=True)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    m.to(dev).eval()
    x = torch.randint(0, 68, (2, 256))
    x2 = x.clone()
    x2[:, 129:] = (x2[:, 129:] + 7) % 68
    with torch.no_grad(), torch.autocast(dev, dtype=dtype or torch.bfloat16,
                                         enabled=dtype is not None):
        a, b = m(x.to(dev)).float(), m(x2.to(dev)).float()
    d = (a[:, :129] - b[:, :129]).abs().max().item()
    assert d == 0.0, (dev, dtype, d)


def test_cpu():
    check("cpu", None)
    check("cpu", torch.bfloat16)


def test_mps():
    if not torch.backends.mps.is_available():
        return
    for dt in (None, torch.bfloat16, torch.float16):
        check("mps", dt)


if __name__ == "__main__":
    test_cpu()
    test_mps()
    print("causal on every device and precision")
