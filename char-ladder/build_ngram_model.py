"""The rung 1 lookup-table model pushed to order 2 and 3.

Same model family as train_bigram.py -- logits = W[packed context] -- but W now
has V^order rows. This is an experiment, not a rung: the point is to watch the
lookup approach degrade for the predicted reasons (most rows rare or never seen,
parameters x68 per extra character) before rung 2 replaces it.

One change is forced. Rung 1 computed dW as onehot.T @ dlogits with a dense
(batch, rows) one-hot; at order 3 that array would be 8192 x 314,432 floats,
20 GB per step. Here the SAME gradient is applied sparsely: each example's
dlogits row is subtracted directly from the one row of W it touched.
np.subtract.at accumulates repeated rows correctly, so the math is identical
to the dense version -- and the grad check below re-verifies it.

    .venv/bin/python build_ngram_model.py --order 2
    .venv/bin/python build_ngram_model.py --order 3 --lr 2000
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from count_lm import contexts
from prep_stories import load_corpus
from train_bigram import evaluate


def loss_and_dlogits(W, ctx, nxt):
    B = len(nxt)
    z = W[ctx]
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(B), nxt]).mean()
    p[np.arange(B), nxt] -= 1.0          # predicted - actual
    return loss, p / B


def grad_check(W, ctx, nxt, rng, n=8, eps=1e-5):
    """Re-verify the gradient since the update path changed to a sparse scatter."""
    _, d = loss_and_dlogits(W, ctx, nxt)
    rows = np.unique(ctx)
    dW = {int(r): np.zeros(W.shape[1]) for r in rows}
    for i, r in enumerate(ctx):          # tiny batch, a Python loop is fine
        dW[int(r)] += d[i]
    worst = 0.0
    for _ in range(n):
        r, j = int(rng.choice(rows)), int(rng.integers(W.shape[1]))
        Wp, Wm = W.copy(), W.copy()
        Wp[r, j] += eps
        Wm[r, j] -= eps
        num = (loss_and_dlogits(Wp, ctx, nxt)[0]
               - loss_and_dlogits(Wm, ctx, nxt)[0]) / (2 * eps)
        worst = max(worst, abs(num - dW[r][j]) / max(1e-12, abs(num) + abs(dW[r][j])))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-cells", type=int, default=200_000_000)
    ap.add_argument("--out", default="", help="default models/ngram_order{order}.npz")
    args = ap.parse_args()

    train, val, itos = load_corpus()
    V = len(itos)
    rows, cells = V ** args.order, V ** (args.order + 1)
    if cells > args.max_cells:
        raise SystemExit(f"refusing {cells:,} weights ({cells * 8 / 1e9:.1f} GB): "
                         f"SGD hits the same wall as counting, which is the lesson")
    rng = np.random.default_rng(args.seed)
    ctx_tr, nxt_tr = contexts(train, V, args.order)
    print(f"order {args.order}: W is {rows:,} x {V} = {cells:,} weights "
          f"({cells * 8 / 1e6:.0f} MB)")

    b = rng.integers(0, len(nxt_tr), 256)
    Wc = rng.normal(0, 0.1, (rows, V))
    err = grad_check(Wc, ctx_tr[b], nxt_tr[b], rng)
    del Wc
    print(f"gradient check (sparse update path): {err:.2e} "
          f"{'OK' if err < 1e-5 else 'FAILED'}\n")

    W = np.zeros((rows, V))
    t0 = time.time()
    for step in range(args.steps + 1):
        idx = rng.integers(0, len(nxt_tr), args.batch_size)
        c = ctx_tr[idx]
        loss, d = loss_and_dlogits(W, c, nxt_tr[idx])
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        np.subtract.at(W, c, lr * d)
        if step % (args.steps // 4) == 0 or step == args.steps:
            va = evaluate(W, val, V, args.order)
            print(f"step {step:>6}  lr {lr:8.2f}  train {loss:.4f}  "
                  f"val {va:.4f}  ppl {math.exp(va):.2f}")
    print(f"{args.steps} steps in {time.time() - t0:.1f}s")

    untouched = int((np.abs(W).sum(1) == 0).sum())
    print(f"rows never updated by any batch: {untouched:,}/{rows:,} "
          f"({100 * untouched / rows:.1f}%) -- they still predict uniform")

    out = Path(args.out or f"models/ngram_order{args.order}.npz")
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, W=W.astype(np.float32), order=args.order,
                        steps=args.steps, lr=args.lr, seed=args.seed)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
