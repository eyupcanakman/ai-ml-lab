"""Test an additive model of any context depth against the full scoreboard.

    .venv/bin/python test_additive_model.py --model models/additive_ctx3.npz
    .venv/bin/python test_additive_model.py --model models/additive_ctx4.npz
"""
import argparse
import math
from pathlib import Path

import numpy as np

from build_additive_model import evaluate, features, logits_of
from build_charpos_model import CAP
from count_lm import nll
from prep_stories import load_corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/additive_ctx2.npz")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train, val, itos = load_corpus()
    V = len(itos)
    z = np.load(args.model)
    W, use_pos = z["W"], bool(z["use_pos"])
    k = int(z["k"]) if "k" in z.files else 2
    rows = k * V + (CAP + 1 if use_pos else 0)

    tr, va = evaluate(W, V, train, k, use_pos), evaluate(W, V, val, k, use_pos)
    print(f"{args.model}  ({k} chars{' + pos' if use_pos else ''}, {rows} rows)")
    print(f"  train loss {tr:.4f}   val loss {va:.4f}   "
          f"ppl {math.exp(va):.2f}   bpc {va / math.log(2):.3f}\n")

    print(f"  {'model':<34} {'rows':>9}  {'val':>7}")
    board = []
    for path, label, order in (("models/count_order1.npz", "bigram count", 1),
                               ("models/count_order2.npz", "trigram count", 2),
                               ("models/count_order3.npz", "order 3 count", 3)):
        if Path(path).exists():
            N = np.load(path)["N"].astype(np.int64)
            P = (N + 0.01) / (N + 0.01).sum(1, keepdims=True)
            board.append((label, V ** order, nll(P, val, V, order)))
    for path, label in (("models/charpos.npz", "char + pos learned"),):
        if Path(path).exists():
            from build_charpos_model import evaluate as ev_cp
            board.append((label, 136, ev_cp(np.load(path)["W"], V, val)))
    for kk in (2, 3, 4):
        path = f"models/additive_ctx{kk}.npz"
        if Path(path).exists() and path != args.model:
            zz = np.load(path)
            board.append((f"additive ctx{kk} + pos", kk * V + CAP + 1,
                          evaluate(zz["W"], V, val, int(zz["k"]), bool(zz["use_pos"]))))
    board.append((f"THIS MODEL (ctx{k})", rows, va))
    for label, r, v in sorted(board, key=lambda t: -t[2]):
        print(f"  {label:<34} {r:>9,}  {v:7.4f}")

    rng = np.random.default_rng(args.seed)
    for s in range(args.samples):
        hist, pos, out = [itos.index(".")] * (k - 1) + [0], 0, []
        for _ in range(1200):
            row = sum(W[d * V + hist[-1 - d]] for d in range(k))
            if use_pos:
                row = row + W[k * V + min(pos, CAP)]
            row = row - row.max()
            pr = np.exp(row) / np.exp(row).sum()
            i = int(np.searchsorted(pr.cumsum(), rng.random()))
            if i == 0:
                break
            out.append(itos[i])
            hist.append(i)
            pos += 1
        print(f"\n[{s}] {''.join(out)[:400]}")


if __name__ == "__main__":
    main()
