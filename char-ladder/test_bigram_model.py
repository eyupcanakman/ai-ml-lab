"""Load a saved neural bigram and test it, with the count model as the yardstick.

    .venv/bin/python test_bigram_model.py
    .venv/bin/python test_bigram_model.py --inspect "the quick brown fox"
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
    ap.add_argument("--model", default="models/bigram.npz")
    ap.add_argument("--count", default="models/count_order1.npz",
                    help="saved count model to compare against ('' to skip)")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inspect", default="", help="score this text character by character")
    args = ap.parse_args()

    train, val, itos = load_corpus()
    V = len(itos)
    W = np.load(args.model)["W"]

    tr, va = evaluate(W, train, V), evaluate(W, val, V)
    print(f"{args.model}")
    print(f"  train loss {tr:.4f}   val loss {va:.4f}   "
          f"ppl {math.exp(va):.2f}   bpc {va / math.log(2):.3f}")

    # softmax each row of W -> the same kind of P table rung 0 produced
    z = W - W.max(1, keepdims=True)
    P = np.exp(z) / np.exp(z).sum(1, keepdims=True)

    if args.count and Path(args.count).exists():
        N = np.load(args.count)["N"].astype(np.int64)
        Pc = (N + 0.01) / (N + 0.01).sum(1, keepdims=True)
        cva = nll(Pc, val, V, 1)
        print(f"  vs counting ({args.count}): val {cva:.4f}, gap {va - cva:+.4f}")

    if args.inspect:
        ids = np.array([itos.index(c) for c in args.inspect], dtype=np.int64)
        ctx_i, nxt_i = contexts(ids, V, 1)
        print(f"\n  {'context':>10}  {'next':>5}  {'P(next|ctx)':>12}  {'bits':>6}")
        total = 0.0
        for c, n in zip(ctx_i, nxt_i):
            p = P[c, n]
            bits = -math.log2(p)
            total += bits
            print(f"  {itos[c]!r:>10}  {itos[n]!r:>5}  {p:12.5f}  {bits:6.2f}")
        print(f"  {total:.1f} bits total, {total / len(nxt_i):.2f} bits/char")

    rng = np.random.default_rng(args.seed)
    for k in range(args.samples):
        s = sample(P, itos, V, 1, story_start(train, V, 1, rng), rng)
        print(f"\n[{k}] {s[:400]}")


if __name__ == "__main__":
    main()
