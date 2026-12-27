"""CPU checks for dense_suite.py (tiny random Qwen3 and Qwen3.5):

  1 every rounded weight sits on a 4-bit grid: at most 15 levels per group
    of 128, and rounding again changes nothing
  2 tied embedding / output head counted once; MB = 4-bit weights + one
    2-byte scale per 128 + 16-bit rest
  3 each rounding method is undone exactly by restore; asymmetric methods
    cost 2 bytes more per 128 weights

    nice -n 10 env OMP_NUM_THREADS=4 PYTHONPATH=/path/to
tmp_lmeval .venv/bin/python remote_experts/test_dense_suite.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dense_suite as ds          # noqa: E402
import qwen_pieces as qp          # noqa: E402


def check(name):
    model, _ = ds.load(ds.MODELS[name], True, "cpu")
    tied = model.lm_head.weight is model.model.embed_tokens.weight
    total = sum(p.numel() for p in model.parameters())   # tied once
    mb, nq, n16 = ds.round_4bit(model)
    assert nq + n16 == total, (nq, n16, total)
    assert abs(mb - (nq * 0.5 + nq / 128 * 2 + n16 * 2) / 1e6) < 1e-9
    n = 0
    for pn, p in model.named_parameters():
        if p.dim() == 2 and p.shape[-1] % 128 == 0:
            g = p.detach().reshape(-1, 128)
            levels = max(len(torch.unique(r[r != 0])) for r in g[:64])
            assert levels <= 14, (pn, levels)      # +-1..7, zero excluded
            again = qp.fake_quant(p.detach(), bits=4, group=128)
            assert torch.allclose(again, p.detach(), rtol=1e-5,
                                  atol=1e-7), pn
            n += 1
    print(f"ok {name}: {n} tensors on the 4-bit grid, tied head "
          f"{'counted once' if tied else '(untied)'}, {mb:.2f} MB")


def check_methods(name):
    """3 each rounding method is undone exactly by restore; asymmetric
    methods cost 2 bytes more per 128 weights"""
    model, _ = ds.load(ds.MODELS[name], True, "cpu")
    ref = {n: p.detach().clone() for n, p in model.named_parameters()}
    snap = ds.snapshot(model)
    mbs = {}
    for m in ("rtn", "clip", "asym", "asym_clip"):
        mbs[m], nq, _ = ds.round_4bit(model, m)
        changed = sum(not torch.equal(p, ref[n])
                      for n, p in model.named_parameters())
        assert changed > 0, m
        ds.restore(model, snap)
        for n, p in model.named_parameters():
            assert torch.equal(p, ref[n]), (m, n)
    assert mbs["rtn"] == mbs["clip"] < mbs["asym"] == mbs["asym_clip"]
    assert abs((mbs["asym"] - mbs["rtn"]) * 1e6 - nq / 128 * 2) < 1e-3
    print(f"ok {name}: 4 methods undone exactly; MB " + ", ".join(
        f"{m} {v:.3f}" for m, v in mbs.items()))


def main():
    for name in ds.MODELS:
        check(name)
        check_methods(name)
    print("all checks passed")


if __name__ == "__main__":
    main()
