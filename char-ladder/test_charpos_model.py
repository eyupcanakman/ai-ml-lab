"""Test the char+position model against both of its natural rivals.

  - the plain bigram count table (what does position BUY?)
  - the joint (char, position) count table: 4,624 independent rows, the exact
    optimum of the richer family this additive model is a compressed version of

Also breaks the gain down by position, and samples with a position counter.

    .venv/bin/python test_charpos_model.py
"""
import argparse
import math

import numpy as np

from build_charpos_model import CAP, evaluate, features
from prep_stories import load_corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/charpos.npz")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train, val, itos = load_corpus()
    V = len(itos)
    W = np.load(args.model)["W"]
    c_va, p_va, nxt_va = features(val)

    tr, va = evaluate(W, V, train), evaluate(W, V, val)
    print(f"{args.model}")
    print(f"  train loss {tr:.4f}   val loss {va:.4f}   "
          f"ppl {math.exp(va):.2f}   bpc {va / math.log(2):.3f}")

    # rival 1: plain bigram counting (no position)
    Nc = np.load("models/count_order1.npz")["N"].astype(np.int64)
    Pc = (Nc + 0.01) / (Nc + 0.01).sum(1, keepdims=True)
    bg = -np.log(Pc[c_va, nxt_va])
    print(f"  vs plain bigram count:        val {bg.mean():.4f}, "
          f"position buys {bg.mean() - va:+.4f}")

    # rival 2: JOINT (char, position) count table -- counting can still do this
    # one, because the joint model is again one independent row per context
    c_tr, p_tr, nxt_tr = features(train)
    rows = V * (CAP + 1)
    Nj = np.bincount((c_tr * (CAP + 1) + p_tr) * V + nxt_tr,
                     minlength=rows * V).reshape(rows, V)
    Pj = (Nj + 0.01) / (Nj + 0.01).sum(1, keepdims=True)
    jv = -np.log(Pj[c_va * (CAP + 1) + p_va, nxt_va]).mean()
    print(f"  vs joint (char,pos) count:    val {jv:.4f}  "
          f"({rows:,} rows vs this model's {V + CAP + 1})")

    # where does position help? per-position-band val loss, additive vs bigram
    ch = -np.log(np.zeros(0))  # placeholder dtype
    z = W[c_va] + W[V + p_va]
    z = z - z.max(1, keepdims=True)
    ch = np.log(np.exp(z).sum(1)) - z[np.arange(len(nxt_va)), nxt_va]
    print(f"\n  val loss by position of the predicted character:")
    print(f"  {'position':>10}  {'examples':>10}  {'bigram':>8}  {'char+pos':>9}  {'gain':>7}")
    for lo, hi in ((0, 1), (1, 5), (5, 20), (20, 67), (67, 68)):
        m = (p_va >= lo) & (p_va < hi)
        label = f"{lo}" if hi == lo + 1 else f"{lo}-{hi - 1}"
        if hi == 68:
            label = "67+"
        print(f"  {label:>10}  {int(m.sum()):>10,}  {bg[m].mean():8.4f}  "
              f"{ch[m].mean():9.4f}  {bg[m].mean() - ch[m].mean():+7.4f}")

    # samples: no story_start() trick needed -- position 0 IS the start signal
    rng = np.random.default_rng(args.seed)
    for k in range(args.samples):
        c, p, out = 0, 0, []
        for _ in range(1200):
            zz = W[c] + W[V + min(p, CAP)]
            zz = zz - zz.max()
            pr = np.exp(zz) / np.exp(zz).sum()
            i = int(np.searchsorted(pr.cumsum(), rng.random()))
            if i == 0:
                break
            out.append(itos[i])
            c, p = i, p + 1
        print(f"\n[{k}] {''.join(out)[:400]}")


if __name__ == "__main__":
    main()
