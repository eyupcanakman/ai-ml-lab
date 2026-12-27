"""Test a saved PyTorch MLP: scoreboard against every prior model, then samples.

    .venv/bin/python test_mlp_torch.py
    .venv/bin/python test_mlp_torch.py --model models/mlp_torch_ctx8_e24_h256.pt
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

from build_charpos_model import CAP
from build_mlp_torch import MLP, evaluate, make_features
from count_lm import nll
from prep_stories import load_corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/mlp_torch_ctx4_e24_h256.pt")
    ap.add_argument("--data", default="",
                    help="corpus prefix; default = the one the model was trained on")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ck = torch.load(args.model, weights_only=True, map_location="cpu")
    data = args.data or str(ck.get("data", "stories_data/char"))
    train, val, itos = load_corpus(data)
    V = len(itos)
    k, E, H = ck["k"], ck["E"], ck["H"]
    model = MLP(V, k, E, H, ck["n_pos"], ck.get("layers", 1))
    model.load_state_dict(ck["model"])
    n_par = sum(p.numel() for p in model.parameters())

    tr_src = train if len(train) <= 8_000_000 else train[:4_000_000]
    c_tr, p_tr, x_tr = make_features(tr_src, k)
    c_va, p_va, x_va = make_features(val, k)
    t2 = lambda a: torch.from_numpy(a)
    tr = evaluate(model, t2(c_tr), t2(p_tr), t2(x_tr))
    va = evaluate(model, t2(c_va), t2(p_va), t2(x_va))
    print(f"{args.model}  (ctx {k}, {E} features/char, hidden {H}, {n_par:,} params)")
    print(f"  train loss {tr:.4f}   val loss {va:.4f}   "
          f"ppl {math.exp(va):.2f}   bpc {va / math.log(2):.3f}")
    v2 = Path(data).parent / "enwik8_val.npy"
    if v2.exists():
        c2, p2, x2 = make_features(np.load(v2), k)
        va2 = evaluate(model, t2(c2), t2(p2), t2(x2))
        print(f"  second report card, enwik8 val: loss {va2:.4f}   "
              f"ppl {math.exp(va2):.2f}   bpc {va2 / math.log(2):.3f}")
    print()

    print(f"  {'model':<36} {'params':>10}  {'val':>7}")
    board = []
    for path, label, order in (("models/count_order2.npz", "trigram count", 2),
                               ("models/count_order3.npz", "order 3 count", 3)):
        if data.startswith("stories_data/char") and Path(path).exists():
            N = np.load(path)["N"].astype(np.int64)
            P = (N + 0.01) / (N + 0.01).sum(1, keepdims=True)
            board.append((label, V ** (order + 1), nll(P, val, V, order)))
    if data.startswith("stories_data/char") and Path("models/mlp_ctx4_h256.npz").exists():
        from build_mlp_model import evaluate as ev_np
        z = np.load("models/mlp_ctx4_h256.npz")
        board.append(("numpy MLP ctx4 H256", 104772,
                      ev_np([z["W1"], z["b1"], z["W2"], z["b2"]], V, val, 4, True)))
    board.append((f"THIS torch MLP (ctx{k}, E{E})", n_par, va))
    for label, r, vv in sorted(board, key=lambda x: -x[2]):
        mark = "  <-" if label.startswith("THIS") else ""
        print(f"  {label:<36} {r:>10,}  {vv:7.4f}{mark}")

    rng = np.random.default_rng(args.seed)
    model.eval()
    # seed the history with a REAL story boundary from the corpus: the k chars
    # ending at a separator. A fake all-'.' history never occurs in training, so
    # the model is off-distribution until real characters refill the window --
    # visible as mangled first words when k is large.
    bounds = np.flatnonzero(train == 0)
    bounds = bounds[bounds >= k - 1]
    for s in range(args.samples):
        b = int(rng.choice(bounds)) if len(bounds) else int(rng.integers(k, len(train)))
        hist, pos, out = [int(x) for x in train[b - k + 1:b + 1]], 0, []
        with torch.no_grad():
            for _ in range(1200):
                chars = torch.tensor([[hist[-1 - d] for d in range(k)]])
                logits = model(chars, torch.tensor([min(pos, CAP)]))
                p = torch.softmax(logits[0], 0).numpy()
                i = int(np.searchsorted(p.cumsum(), rng.random() * p.sum()))
                if i == 0:
                    break
                out.append(itos[i])
                hist.append(i)
                pos += 1
        print(f"\n[{s}] {''.join(out)[:400]}")


if __name__ == "__main__":
    main()
