"""CPU checks for rounding.py:

  1 rtn == qwen_pieces.fake_quant exactly
  2 every method lands on its grid: symmetric at most 15 levels per group,
    asymmetric at most 16, and rounding again changes nothing (rtn, asym)
  3 clip's squared error <= rtn's in every group, asym_clip's <= asym's
    (the search includes c = 1); on heavy-tailed weights clip is better
    overall
  4 in-place rounding by chunks == rounding the whole tensor

    nice -n 10 env OMP_NUM_THREADS=4 .venv/bin/python \\
remote_experts/test_rounding.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen_pieces as qp          # noqa: E402
import rounding as rd             # noqa: E402


def err(q, w):
    return (q.float() - w.float()).reshape(-1, 128).pow(2).sum(-1)


def main():
    g = torch.Generator().manual_seed(0)
    # heavy tails like trained weights: a t-distribution, a few outliers
    w = torch.distributions.StudentT(3.0).sample((256, 512)) * 0.02
    w = w.to(torch.bfloat16)
    assert torch.equal(rd.quant(w, "rtn"), qp.fake_quant(w, bits=4))
    print("1 ok: rtn == qwen_pieces.fake_quant")
    for m, top in (("rtn", 15), ("clip", 15), ("asym", 16),
                   ("asym_clip", 16)):
        q = rd.quant(w, m).float().reshape(-1, 128)
        n = max(len(torch.unique(r)) for r in q)
        assert n <= top, (m, n)
        if m in ("rtn", "asym"):                   # float32: bf16 storage
            w32 = w.float()                         # moves min/max a little
            q1 = rd.quant(w32, m)
            assert torch.allclose(rd.quant(q1, m), q1, rtol=0,
                                  atol=1e-7), m
    print("2 ok: at most 15 (symmetric) / 16 (asymmetric) levels per group;"
          " rtn and asym are fixed points")
    w32 = w.float()               # the search compares in float32; a bf16
    e = {m: err(rd.quant(w32, m), w32)    # cast can swap near-ties
         for m in rd.EXTRA_BYTES}
    assert bool((e["clip"] <= e["rtn"] + 1e-12).all())
    assert bool((e["asym_clip"] <= e["asym"] + 1e-12).all())
    tot = {m: float(v.sum()) for m, v in e.items()}
    assert tot["clip"] < 0.9 * tot["rtn"], tot
    print("3 ok: clip <= rtn and asym_clip <= asym in every group; total "
          "squared error " + ", ".join(f"{m} {v:.3e}" for m, v in
                                       tot.items()))
    for m in rd.EXTRA_BYTES:
        p = torch.nn.Parameter(w.clone(), requires_grad=False)
        rd.quant_(p, m, chunk=37)
        assert torch.equal(p.data, rd.quant(w, m)), m
    print("4 ok: in-place rounding by chunks == whole tensor")
    print("all checks passed")


if __name__ == "__main__":
    main()
