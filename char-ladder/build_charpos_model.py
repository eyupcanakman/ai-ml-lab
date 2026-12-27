"""Order 1 context PLUS the character's position in its story, as a second feature.

W is literally 136 x 68: rows 0..67 belong to "previous character", rows 68..135
to "position within the story" (clamped at 67, so bucket 67 means "67 or later").
The input is TWO-hot -- one 1 for the char, one 1 for the position -- and a
two-hot times a matrix is the sum of two rows:

    logits = x @ W  =  W[char] + W[68 + position]

Two firsts happen in this file:
  - the first model where one example updates MORE than one row of W
  - the first model counting cannot solve. A joint (char, position) count table
    exists (test_charpos_model.py builds it as the yardstick), but this additive
    form shares W[char] across every position and W[position] across every char,
    and no counting procedure produces shared rows. From here up the ladder,
    gradient descent stops being the slow option and becomes the only option.

    .venv/bin/python build_charpos_model.py
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from prep_stories import load_corpus

CAP = 67          # positions CAP and later share one bucket -> 68 position rows


def story_positions(ids, cap=CAP):
    """pos[i] = index of character i within its story, 0 = first char after a
    separator. A separator's own 'position' is its story's length (clamped)."""
    idx = np.arange(len(ids))
    prev_sep = np.maximum.accumulate(np.where(ids == 0, idx, -1))
    prev_sep = np.concatenate([[-1], prev_sep[:-1]])      # last separator BEFORE i
    return np.minimum(idx - prev_sep - 1, cap)


def features(ids):
    """Per example: previous char, position of the predicted char, actual next char."""
    pos = story_positions(ids)
    return ids[:-1].astype(np.int64), pos[1:], ids[1:].astype(np.int64)


def loss_and_dlogits(W, V, c, p, nxt):
    B = len(nxt)
    z = W[c] + W[V + p]                       # the whole model
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    pr = e / e.sum(1, keepdims=True)
    loss = -np.log(pr[np.arange(B), nxt]).mean()
    pr[np.arange(B), nxt] -= 1.0
    return loss, pr / B


def evaluate(W, V, ids, batch=1 << 20):
    c, p, nxt = features(ids)
    tot = 0.0
    for s in range(0, len(nxt), batch):
        cc, pp, xx = c[s:s + batch], p[s:s + batch], nxt[s:s + batch]
        z = W[cc] + W[V + pp]
        z = z - z.max(1, keepdims=True)
        tot += (np.log(np.exp(z).sum(1)) - z[np.arange(len(xx)), xx]).sum()
    return tot / len(nxt)


def grad_check(W, V, c, p, nxt, rng, n=10, eps=1e-5):
    _, d = loss_and_dlogits(W, V, c, p, nxt)
    dW = {}
    for i in range(len(nxt)):                 # each example hits TWO rows
        for r in (int(c[i]), V + int(p[i])):
            dW[r] = dW.get(r, 0) + d[i]
    worst = 0.0
    rows = list(dW)
    for _ in range(n):
        r, j = rows[int(rng.integers(len(rows)))], int(rng.integers(V))
        Wp, Wm = W.copy(), W.copy()
        Wp[r, j] += eps
        Wm[r, j] -= eps
        num = (loss_and_dlogits(Wp, V, c, p, nxt)[0]
               - loss_and_dlogits(Wm, V, c, p, nxt)[0]) / (2 * eps)
        worst = max(worst, abs(num - dW[r][j]) / max(1e-12, abs(num) + abs(dW[r][j])))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/charpos.npz")
    args = ap.parse_args()

    train, val, itos = load_corpus()
    V = len(itos)
    rng = np.random.default_rng(args.seed)
    c_tr, p_tr, nxt_tr = features(train)
    print(f"W is {V + CAP + 1} x {V}: rows 0..{V - 1} = previous char, "
          f"rows {V}..{V + CAP} = position in story (67 = '67 or later')")

    b = rng.integers(0, len(nxt_tr), 256)
    Wc = rng.normal(0, 0.1, (V + CAP + 1, V))
    err = grad_check(Wc, V, c_tr[b], p_tr[b], nxt_tr[b], rng)
    print(f"gradient check (two rows per example): {err:.2e} "
          f"{'OK' if err < 1e-5 else 'FAILED'}\n")

    W = np.zeros((V + CAP + 1, V))
    print(f"loss at init {loss_and_dlogits(W, V, c_tr[:4096], p_tr[:4096], nxt_tr[:4096])[0]:.4f}"
          f"  (log({V}) = {math.log(V):.4f})")
    t0 = time.time()
    for step in range(args.steps + 1):
        idx = rng.integers(0, len(nxt_tr), args.batch_size)
        cc, pp = c_tr[idx], p_tr[idx]
        loss, d = loss_and_dlogits(W, V, cc, pp, nxt_tr[idx])
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        d = lr * d
        np.subtract.at(W, cc, d)              # char row of each example
        np.subtract.at(W, V + pp, d)          # position row of the same example
        if step % (args.steps // 4) == 0 or step == args.steps:
            va = evaluate(W, V, val)
            print(f"step {step:>6}  lr {lr:7.2f}  train {loss:.4f}  "
                  f"val {va:.4f}  ppl {math.exp(va):.2f}")
    print(f"{args.steps} steps in {time.time() - t0:.1f}s")

    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    np.savez(out, W=W, cap=CAP, steps=args.steps, lr=args.lr, seed=args.seed)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
