"""draw_starts (the only RNG consumer in training) with the late second
stream: a resumed run that replays draw_starts for the skipped steps must
continue the exact window sequence, including across the switch-on step."""
import torch

from build_token_model import draw_starts

N1, N2, T, B = 100_000, 5_000, 64, 16
FROM, FRAC = 30, 0.25


def run(steps, skip=0):
    torch.manual_seed(0)
    for g in range(skip):                       # the resume fast-forward
        draw_starts(N1, N2, T, B, "cpu", g, FROM, FRAC)
    return [draw_starts(N1, N2, T, B, "cpu", g, FROM, FRAC)
            for g in range(skip, steps)]


def test_resume_across_switch():
    full, resumed = run(50), run(50, skip=20)
    for a, b in zip(full[20:], resumed):
        assert torch.equal(a[0], b[0])
        assert (a[1] is None and b[1] is None) or torch.equal(a[1], b[1])


def test_mix_share_and_bounds():
    out = run(50)
    assert all(s2 is None and len(s1) == B for s1, s2 in out[:FROM])
    for s1, s2 in out[FROM:]:
        assert len(s2) == round(B * FRAC) and len(s1) + len(s2) == B
        assert s2.max() < N2 - T - 1 and s1.max() < N1 - T - 1


if __name__ == "__main__":
    test_resume_across_switch()
    test_mix_share_and_bounds()
    print("all mix2 tests passed")
