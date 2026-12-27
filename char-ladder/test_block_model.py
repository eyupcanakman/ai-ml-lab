"""Score a build_block_model.py checkpoint: full-val report cards, the tail-64
instrument (comparable to the N_* scoreboard), and samples.

    .venv/bin/python test_block_model.py --model models/block_e48_h256_b4x4.pt
    .venv/bin/python test_block_model.py --model ... --tail 64 --device mps

One fix over test_avg_model.py: generation there filled EVERY input position's
pos with the current step's value, so earlier positions carried wrong story
positions into attention. Here pos is tracked per position.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from build_block_model import BlockModel, evaluate, windows
from build_charpos_model import story_positions
from prep_stories import load_corpus


def tail_eval(model, ids_t, pos_t, dev, W, tail, batch=64, first=2048):
    """Score corpus positions [first, end) using only each window's last `tail`
    slots, so every scored position had the full window of context behind it.
    Same instrument as eval_slice.py --tail: numbers are comparable across
    window lengths and to the overnight N_* scoreboard."""
    assert first >= W, "need W characters of history before the first target"
    model.eval()
    starts = torch.arange(first - (W - tail), len(ids_t) - W - 1, tail,
                          device=dev)
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(starts), batch):
            x, y, p = windows(ids_t, pos_t, starts[s:s + batch], dev, W)
            lg = model(x, p)[:, W - tail:]
            tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                   y[:, W - tail:].reshape(-1),
                                   reduction="sum").item()
            n += y[:, W - tail:].numel()
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/block_e48_h256_b4x4.pt")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tail", type=int, default=0,
                    help="score only the last N positions per window (the "
                         "scoreboard instrument); 0 = the standard skip-64 eval")
    ap.add_argument("--chars", type=int, default=0,
                    help="limit eval to the first N val chars (0 = full split)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = ap.parse_args()

    ck = torch.load(args.model, weights_only=True, map_location="cpu")
    data, cap, W = str(ck["data"]), int(ck["pos_cap"]), int(ck["win"])
    train, val, itos = load_corpus(data)
    model = BlockModel(int(ck["V"]), int(ck["E"]), int(ck["H"]),
                       int(ck["n_pos"]), W, int(ck["slots"]),
                       int(ck["blocks"]), int(ck["block_heads"]),
                       int(ck["dq"]), int(ck.get("ff_mult", 2)),
                       bool(ck.get("swiglu", False)),
                       bool(ck.get("no_pos_emb", False)))
    model.load_state_dict(ck["model"])
    model.eval()
    dev = args.device
    model = model.to(dev)
    n_par = sum(p.numel() for p in model.parameters())

    to = lambda a: torch.from_numpy(a.astype(np.int64)).to(dev)
    score = lambda ids: (tail_eval(model, to(ids), to(story_positions(ids, cap)),
                                   dev, W, args.tail) if args.tail else
                         evaluate(model, to(ids), to(story_positions(ids, cap)),
                                  dev, W))
    which = f"tail-{args.tail}" if args.tail else "skip-64"
    va = score(val[:args.chars] if args.chars else val)
    print(f"{args.model}  ({n_par:,} params, {which} eval)")
    print(f"  val loss {va:.4f}   ppl {math.exp(va):.2f}   "
          f"bpc {va / math.log(2):.3f}")
    for v2 in sorted(Path(data).parent.glob("*_val.npy")):
        if v2.name == "char_val.npy":
            continue
        ev = np.load(v2)
        va2 = score(ev[:args.chars] if args.chars else ev)
        print(f"  report card, {v2.name.replace('_val.npy', '')} val: "
              f"loss {va2:.4f}   bpc {va2 / math.log(2):.3f}")

    rng = np.random.default_rng(args.seed)
    bounds = np.flatnonzero(train == 0)          # story separators
    bounds = bounds[bounds >= 16]
    model = model.to("cpu")
    for s in range(args.samples):
        b = int(rng.choice(bounds)) if len(bounds) else int(rng.integers(16, len(train)))
        hist = [int(c) for c in train[b - 15:b + 1]]
        # per-position target positions for the seed slice, then extended as
        # the new story grows
        pos = list(story_positions(train[b - 14:b + 2], cap).astype(int))
        out = []
        with torch.no_grad():
            for _ in range(600):
                x = torch.tensor([hist])                  # full history, every step
                p = torch.tensor([pos])
                logits = model(x, p)[0, -1]
                pr = torch.softmax(logits, 0).numpy()
                i = int(np.searchsorted(pr.cumsum(), rng.random() * pr.sum()))
                if i == 0:
                    break
                out.append(itos[i])
                hist.append(i)
                pos.append(min(pos[-1] + 1, cap))
        print(f"\n[{s}] {''.join(out)[:400]}")


if __name__ == "__main__":
    main()
