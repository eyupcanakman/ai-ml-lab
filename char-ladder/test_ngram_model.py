"""Load a saved n-gram lookup model (any order) and test it against counting.

    .venv/bin/python test_ngram_model.py --model models/ngram_order2.npz
    .venv/bin/python test_ngram_model.py --model models/ngram_order3.npz --inspect "the cat"
"""
import argparse
import math
from pathlib import Path

import numpy as np

from count_lm import contexts, nll, sample, story_start
from prep_stories import load_corpus
from train_bigram import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/ngram_order2.npz")
    ap.add_argument("--count", default="", help="default models/count_order{order}.npz")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inspect", default="")
    args = ap.parse_args()

    train, val, itos = load_corpus()
    V = len(itos)
    z = np.load(args.model)
    W, order = z["W"].astype(np.float64), int(z["order"])

    tr, va = evaluate(W, train, V, order), evaluate(W, val, V, order)
    print(f"{args.model}  order {order}")
    print(f"  train loss {tr:.4f}   val loss {va:.4f}   "
          f"ppl {math.exp(va):.2f}   bpc {va / math.log(2):.3f}")

    count_path = Path(args.count or f"models/count_order{order}.npz")
    if count_path.exists():
        N = np.load(count_path)["N"].astype(np.int64)
        Pc = (N + 0.01) / (N + 0.01).sum(1, keepdims=True)
        cva = nll(Pc, val, V, order)
        print(f"  vs counting ({count_path}): val {cva:.4f}, gap {va - cva:+.4f}")

    # rows SGD never touched are still all zero -> uniform prediction. How much of
    # the held-out text lands on them?
    untouched = np.flatnonzero(np.abs(W).sum(1) == 0)
    ctx_val = contexts(val, V, order)[0]
    hit = int(np.isin(ctx_val, untouched).sum())
    print(f"  never-trained rows: {len(untouched):,}/{V ** order:,} "
          f"({100 * len(untouched) / V ** order:.1f}%), hit by "
          f"{hit:,}/{len(ctx_val):,} val positions ({100 * hit / len(ctx_val):.2f}%), "
          f"each costing log({V}) = {math.log(V):.2f} nats")

    zz = W - W.max(1, keepdims=True)
    P = np.exp(zz) / np.exp(zz).sum(1, keepdims=True)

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
