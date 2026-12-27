"""Test for the resume data bug (found 2026-08-29).

The window draw pulls from the DEVICE random stream, and manual_seed() runs
once at startup. So a run that resumed from a mid-run checkpoint replayed
the window sequence from index 0 instead of continuing it: it re-trained on
data it had already seen and never reached the rest of the epoch. The bias
is silent and points the WRONG way (the arm looks worse), so a contaminated
arm reads as "this knob failed" rather than "this run is invalid".

What is pinned here is the property that matters: a run split into two
chunks must see the SAME window sequence as one straight-through run of the
same total length. That is what makes a resumed arm comparable to a ruler
that never died.

Run directly: .venv/bin/python test_resume_rng.py
"""
import torch


def draws(seed, n, skip=0, batch=8, hi=1000):
    """The trainer's window draw, with its fast-forward. `skip` mimics
    args.start_step: the steps a resumed process did not run itself."""
    torch.manual_seed(seed)
    for _ in range(skip):
        torch.randint(0, hi, (batch,))
    return [torch.randint(0, hi, (batch,)).tolist() for _ in range(n)]


def test_resume_continues_the_sequence():
    straight = draws(0, 10)
    first, second = draws(0, 4), draws(0, 6, skip=4)
    assert first == straight[:4]
    assert second == straight[4:], "resumed chunk must continue, not restart"
    print("ok: a 4+6 resume reproduces one straight-through run of 10")


def test_without_the_fast_forward_it_silently_restarts():
    """The bug itself, pinned so nobody 'simplifies' the fix away."""
    straight = draws(0, 10)
    buggy = draws(0, 6, skip=0)          # what the old code did on resume
    assert buggy != straight[4:]
    assert buggy == straight[:6], "the old path replayed from window 0"
    print("ok: the un-fixed path demonstrably replays the same windows")


def test_multi_chunk_resume():
    """Three sessions in a row, which is what actually happened to lr007_s0
    (it survived two deaths and resumed twice)."""
    straight = draws(0, 12)
    a, b, c = draws(0, 5), draws(0, 3, skip=5), draws(0, 4, skip=8)
    assert a + b + c == straight
    print("ok: a 5+3+4 three-chunk resume reproduces one run of 12")


if __name__ == "__main__":
    test_resume_continues_the_sequence()
    test_without_the_fast_forward_it_silently_restarts()
    test_multi_chunk_resume()
    print("all resume-rng tests passed")
