"""Additive model over the last K characters (each its OWN row block) + position.

    logits = W[char -1] + W[68 + char -2] + ... + W[(K-1)*68 + char -K]
             + W[K*68 + position]

W has K*68 + 68 rows. Every feature contributes an independent additive shift;
there are still NO interactions -- 'th' can never behave differently from what
't' and 'h' contribute separately. Each extra character costs 68 rows (vs x68
rows for the count table), so this is the cheapest possible way to widen the
context, and the experiment measures what that cheapness gives up.

    .venv/bin/python build_additive_model.py --ctx 2 --lr 75     # the 204-row model
    .venv/bin/python build_additive_model.py --ctx 4 --lr 75
    .venv/bin/python build_additive_model.py --ctx 2 --no-pos
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from build_charpos_model import CAP, story_positions
from prep_stories import load_corpus


def features(ids, k):
    """Per example (predicting ids[i], i >= k): chars at -1..-k, position, next."""
    pos = story_positions(ids)
    L = len(ids)
    chars = [ids[k - d:L - d].astype(np.int64) for d in range(1, k + 1)]
    return chars, pos[k:], ids[k:].astype(np.int64)


def logits_of(W, V, chars, p, use_pos):
    z = W[chars[0]].copy()
    for d in range(1, len(chars)):
        z += W[d * V + chars[d]]
    if use_pos:
        z += W[len(chars) * V + p]
    return z


def loss_and_dlogits(W, V, chars, p, nxt, use_pos):
    B = len(nxt)
    z = logits_of(W, V, chars, p, use_pos)
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    pr = e / e.sum(1, keepdims=True)
    loss = -np.log(pr[np.arange(B), nxt]).mean()
    pr[np.arange(B), nxt] -= 1.0
    return loss, pr / B


def evaluate(W, V, ids, k, use_pos=True, batch=1 << 20):
    chars, p, nxt = features(ids, k)
    tot = 0.0
    for s in range(0, len(nxt), batch):
        z = logits_of(W, V, [c[s:s + batch] for c in chars], p[s:s + batch], use_pos)
        z -= z.max(1, keepdims=True)
        xx = nxt[s:s + batch]
        tot += (np.log(np.exp(z).sum(1)) - z[np.arange(len(xx)), xx]).sum()
    return tot / len(nxt)


def grad_check(W, V, chars, p, nxt, rng, use_pos, n=10, eps=1e-5):
    _, d = loss_and_dlogits(W, V, chars, p, nxt, use_pos)
    k = len(chars)
    dW = {}
    for i in range(len(nxt)):
        rows = [dd * V + int(chars[dd][i]) for dd in range(k)]
        if use_pos:
            rows.append(k * V + int(p[i]))
        for r in rows:
            dW[r] = dW.get(r, 0) + d[i]
    worst = 0.0
    keys = list(dW)
    for _ in range(n):
        r, j = keys[int(rng.integers(len(keys)))], int(rng.integers(V))
        Wp, Wm = W.copy(), W.copy()
        Wp[r, j] += eps
        Wm[r, j] -= eps
        num = (loss_and_dlogits(Wp, V, chars, p, nxt, use_pos)[0]
               - loss_and_dlogits(Wm, V, chars, p, nxt, use_pos)[0]) / (2 * eps)
        worst = max(worst, abs(num - dW[r][j]) / max(1e-12, abs(num) + abs(dW[r][j])))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=2, help="how many previous chars")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=75.0)
    ap.add_argument("--no-pos", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="default models/additive_ctx{K}.npz")
    args = ap.parse_args()
    use_pos, k = not args.no_pos, args.ctx

    train, val, itos = load_corpus()
    V = len(itos)
    rng = np.random.default_rng(args.seed)
    chars, p, nxt = features(train, k)
    rows = k * V + (CAP + 1 if use_pos else 0)
    print(f"W is {rows} x {V}: {k} char blocks of {V} rows"
          + (f" + {CAP + 1} position rows" if use_pos else ""))

    b = rng.integers(0, len(nxt), 256)
    Wc = rng.normal(0, 0.1, ((k + 1) * V, V))
    err = grad_check(Wc, V, [c[b] for c in chars], p[b], nxt[b], rng, use_pos)
    print(f"gradient check ({k + int(use_pos)} rows per example): {err:.2e} "
          f"{'OK' if err < 1e-5 else 'FAILED'}\n")

    W = np.zeros(((k + 1) * V, V))
    t0 = time.time()
    for step in range(args.steps + 1):
        idx = rng.integers(0, len(nxt), args.batch_size)
        bc, bp = [c[idx] for c in chars], p[idx]
        loss, d = loss_and_dlogits(W, V, bc, bp, nxt[idx], use_pos)
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        d = lr * d
        for dd in range(k):
            np.subtract.at(W, dd * V + bc[dd], d)
        if use_pos:
            np.subtract.at(W, k * V + bp, d)
        if step % (args.steps // 4) == 0 or step == args.steps:
            va = evaluate(W, V, val, k, use_pos)
            print(f"step {step:>6}  lr {lr:7.2f}  train {loss:.4f}  "
                  f"val {va:.4f}  ppl {math.exp(va):.2f}")
    print(f"{args.steps} steps in {time.time() - t0:.1f}s")

    out = Path(args.out or f"models/additive_ctx{k}{'' if use_pos else '_nopos'}.npz")
    out.parent.mkdir(exist_ok=True)
    np.savez(out, W=W, k=k, use_pos=use_pos, cap=CAP, steps=args.steps,
             lr=args.lr, seed=args.seed)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
