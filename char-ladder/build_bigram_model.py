"""Train and save the rung 1 model: the same table as rung 0, learned by SGD.

Reuses forward() and evaluate() from train_bigram.py -- that file remains the
annotated tutorial version; this one just trains and saves.

    .venv/bin/python build_bigram_model.py                       # -> models/bigram.npz
    .venv/bin/python build_bigram_model.py --steps 30000 --lr 200
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from count_lm import contexts
from prep_stories import load_corpus
from train_bigram import evaluate, forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=600.0,
                    help="measured best for 8000 steps; see the sweep in train_bigram.py")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/bigram.npz")
    args = ap.parse_args()

    train, val, itos = load_corpus()
    V = len(itos)
    rng = np.random.default_rng(args.seed)
    ctx_tr, nxt_tr = contexts(train, V, 1)

    W = np.zeros((V, V))
    t0 = time.time()
    for step in range(args.steps + 1):
        idx = rng.integers(0, len(nxt_tr), args.batch_size)
        loss, dW = forward(W, ctx_tr[idx], nxt_tr[idx])
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))   # cosine to 0
        W -= lr * dW
        if step % (args.steps // 4) == 0 or step == args.steps:
            va = evaluate(W, val, V)
            print(f"step {step:>6}  lr {lr:7.2f}  train {loss:.4f}  "
                  f"val {va:.4f}  ppl {math.exp(va):.2f}")
    print(f"{args.steps} steps in {time.time() - t0:.1f}s")

    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    np.savez(out, W=W, steps=args.steps, lr=args.lr, seed=args.seed)
    print(f"saved {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
