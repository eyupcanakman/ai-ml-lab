"""Test a saved MLP against the whole scoreboard, and sample from it.

    .venv/bin/python test_mlp_model.py
    .venv/bin/python test_mlp_model.py --model models/mlp_ctx2_nopos_h256.npz
"""
import argparse
import math
from pathlib import Path

import numpy as np

from build_charpos_model import CAP
from build_mlp_model import evaluate, net
from count_lm import nll
from prep_stories import load_corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/mlp_ctx4_h256.npz")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    train, val, itos = load_corpus()
    V = len(itos)
    z = np.load(args.model)
    params = [z["W1"], z["b1"], z["W2"], z["b2"]]
    k, H, use_pos = int(z["k"]), int(z["H"]), bool(z["use_pos"])

    tr, va = (evaluate(params, V, train, k, use_pos),
              evaluate(params, V, val, k, use_pos))
    print(f"{args.model}  (ctx {k}{' + pos' if use_pos else ''}, hidden {H})")
    print(f"  train loss {tr:.4f}   val loss {va:.4f}   "
          f"ppl {math.exp(va):.2f}   bpc {va / math.log(2):.3f}\n")

    print(f"  {'model':<34} {'params':>10}  {'val':>7}")
    board = []
    for path, label, order in (("models/count_order1.npz", "bigram count", 1),
                               ("models/count_order2.npz", "trigram count", 2),
                               ("models/count_order3.npz", "order 3 count", 3)):
        if Path(path).exists():
            N = np.load(path)["N"].astype(np.int64)
            P = (N + 0.01) / (N + 0.01).sum(1, keepdims=True)
            board.append((label, V ** (order + 1), nll(P, val, V, order)))
    for kk in (2, 3, 4):
        path = f"models/additive_ctx{kk}.npz"
        if Path(path).exists():
            zz = np.load(path)
            from build_additive_model import evaluate as ev_add
            board.append((f"additive ctx{kk} + pos", (kk * V + CAP + 1) * V,
                          ev_add(zz["W"], V, val, int(zz["k"]), bool(zz["use_pos"]))))
    n_par = params[0].size + params[1].size + params[2].size + params[3].size
    board.append((f"THIS MLP (ctx{k}, H{H})", n_par, va))
    for label, r, vv in sorted(board, key=lambda t: -t[2]):
        mark = "  <-" if label.startswith("THIS") else ""
        print(f"  {label:<34} {r:>10,}  {vv:7.4f}{mark}")

    rng = np.random.default_rng(args.seed)
    for s in range(args.samples):
        hist, pos, out = [itos.index(".")] * (k - 1) + [0], 0, []
        for _ in range(1200):
            chars = [np.array([hist[-1 - d]]) for d in range(k)]
            _, _, logits = net(params, V, chars, np.array([min(pos, CAP)]), use_pos)
            row = logits[0] - logits[0].max()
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
