"""--mtp: chained heads leave the trunk's init draws unchanged, start as
copies of head A, and stay causal (a head at position t never sees input
or fed tokens past what it may use)."""
import torch

from build_token_model import TokenModel


def make(**kw):
    torch.manual_seed(0)
    return TokenModel(64, 32, 32, 64, slots=2, blocks=2, block_heads=4, dq=8,
                      ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                      tie=True, qk_norm=True, vres=True, final_norm=True,
                      **kw)


def test_same_trunk_init():
    a, b = make(), make(mtp=3)
    sb = b.state_dict()
    for k, v in a.state_dict().items():
        assert torch.equal(v, sb[k]), k
    assert all(k.startswith("mtp.") for k in set(sb) - set(a.state_dict()))


def test_branches_start_as_head_a():
    m = make(mtp=3)                     # init_scale 0: zero output rows
    with torch.no_grad():
        m.fnorm.weight.uniform_(0.5, 1.5)
        for b in m.mtp:
            b.fnorm.load_state_dict(m.fnorm.state_dict())
        x = torch.randint(0, 64, (2, 20))
        feeds = [torch.randint(0, 64, (2, 20)) for _ in range(3)]
        hs = m(x, feeds)
        assert len(hs) == 4
        for h in hs[1:]:
            assert torch.allclose(m.head(h), m.head(hs[0]), atol=1e-5)
        m.return_h = False
        assert torch.allclose(m(x), m.head(hs[0]), atol=1e-5)


def test_causal():
    m = make(mtp=3, init_scale=0.02)
    for b in m.mtp:                     # make the branches non-trivial
        torch.nn.init.normal_(b.nxt.weight, std=0.1)
    x = torch.randint(0, 64, (1, 24))
    feeds = [torch.randint(0, 64, (1, 24)) for _ in range(3)]
    with torch.no_grad():
        base = [m.head(h) for h in m(x, feeds)]
        t = 10
        x2 = x.clone(); x2[:, t + 1:] = (x2[:, t + 1:] + 7) % 64
        f2 = [f.clone() for f in feeds]
        for f in f2:
            f[:, t + 1:] = (f[:, t + 1:] + 5) % 64
        new = [m.head(h) for h in m(x2, f2)]
    for a, b in zip(base, new):
        assert torch.allclose(a[:, :t + 1], b[:, :t + 1], atol=1e-5)
        assert not torch.allclose(a[:, t + 1:], b[:, t + 1:], atol=1e-3)


if __name__ == "__main__":
    test_same_trunk_init()
    test_branches_start_as_head_a()
    test_causal()
    print("ok")
