"""--ema: the averaged weights follow the formula, swapping is lossless,
and the state round-trips (so a resumed run continues the same average).

1. after updates on known weights the average equals the hand-computed one
   (including the (1+n)/(10+n) ramp)
2. inside swapped() the model holds the average; afterwards the live
   weights are restored bit-exactly; the tied head stays tied
3. state_dict / load_state_dict reproduce the average and the counter
"""
import torch

from build_token_model import EMA, TokenModel


def make():
    torch.manual_seed(0)
    return TokenModel(64, 32, 32, 64, slots=2, blocks=2, block_heads=4, dq=8,
                      ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                      tie=True, qk_norm=True, vres=True, init_scale=0.02)


def test_formula():
    m = make()
    e = EMA(m, 0.9)
    p = m.fc1.weight
    i = [k for k, _ in e.named].index("fc1.weight")
    want = p.detach().clone()
    for n, v in enumerate((1.0, 2.0, 3.0)):
        with torch.no_grad():
            p.fill_(v)
        e.update()
        d = min(0.9, (1 + n) / (10 + n))
        want = want + (1 - d) * (torch.full_like(want, v) - want)
    assert torch.allclose(e.avg[i], want, atol=1e-6)


def test_swap_and_tie():
    m = make()
    e = EMA(m, 0.99)
    for _ in range(5):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        e.update()
    live = {k: v.clone() for k, v in m.state_dict().items()}
    with e.swapped():
        for (k, p), a in zip(e.named, e.avg):
            assert torch.equal(p, a), k
        assert m.fc2.weight is m.emb.weight
    for k, v in m.state_dict().items():
        assert torch.equal(v, live[k]), k


def test_state_roundtrip():
    m = make()
    e = EMA(m, 0.99)
    with torch.no_grad():
        m.fc1.weight.add_(1.0)
    e.update(); e.update()
    sd = e.state_dict()
    e2 = EMA(make(), 0.99)
    e2.load_state_dict(sd)
    assert e2.n == 2
    for a, b in zip(e.avg, e2.avg):
        assert torch.equal(a, b)


if __name__ == "__main__":
    test_formula(); test_swap_and_tie(); test_state_roundtrip()
    print("all ema tests passed")
