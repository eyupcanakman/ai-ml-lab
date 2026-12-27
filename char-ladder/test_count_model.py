"""Load a saved count model and test it: held-out score, optional string, samples.

    .venv/bin/python test_count_model.py
    .venv/bin/python test_count_model.py --model models/count_order3.npz --alpha 0.01
    .venv/bin/python test_count_model.py --inspect "the quick brown fox"
"""
import argparse
import math

import numpy as np

from count_lm import contexts, nll, sample, story_start
from prep_stories import load_corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/count_order1.npz")
    ap.add_argument("--alpha", type=float, default=0.01, help="smoothing, applied at load")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inspect", default="", help="score this text character by character")
    args = ap.parse_args()

    train, val, itos = load_corpus()
    V = len(itos)
    z = np.load(args.model)
    N, order = z["N"].astype(np.int64), int(z["order"])

    P = (N + args.alpha) / (N + args.alpha).sum(1, keepdims=True)
    tr, va = nll(P, train, V, order), nll(P, val, V, order)
    print(f"{args.model}  order {order}  alpha {args.alpha}")
    print(f"  train loss {tr:.4f}   val loss {va:.4f}   "
          f"ppl {math.exp(va):.2f}   bpc {va / math.log(2):.3f}")

    if args.inspect:
        ids = np.array([itos.index(c) for c in args.inspect], dtype=np.int64)
        ctx_i, nxt_i = contexts(ids, V, order)
        print(f"\n  {'context':>10}  {'next':>5}  {'P(next|ctx)':>12}  {'bits':>6}")
        total = 0.0
        for c, n in zip(ctx_i, nxt_i):
            p = P[c, n]
            bits = -math.log2(p)
            total += bits
            back = "".join(itos[(int(c) // V ** k) % V] for k in range(order - 1, -1, -1))
            print(f"  {back!r:>10}  {itos[n]!r:>5}  {p:12.5f}  {bits:6.2f}")
        print(f"  {total:.1f} bits total, {total / len(nxt_i):.2f} bits/char")

    rng = np.random.default_rng(args.seed)
    for k in range(args.samples):
        s = sample(P, itos, V, order, story_start(train, V, order, rng), rng)
        print(f"\n[{k}] {s[:400]}")


if __name__ == "__main__":
    main()
