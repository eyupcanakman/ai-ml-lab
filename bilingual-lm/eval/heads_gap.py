"""Where do the chained heads lose quality? (2026-10-11)

Branch B at position t predicts token t+2 from the trunk's state at t plus
the TRUE token t+1, fed through one narrow block. Head A one position later
(t+1) predicts the same token t+2 from the same tokens, with t+1 processed
by all 8 trunk blocks. So the excess

    excess_B(t) = loss_B(t) - loss_A(t+1)        (same target, same tokens)

is exactly what branch B gives up by seeing t+1 only through its own block
(likewise C vs A two positions later, D vs A three later). Unchecked
generation loses exactly this per extra token.

Reported per val source (nats/char, every corpus5 card plus the phase-2
arithmetic and translation sets), and over all sources bucketed by:
  - how surprising the fed token t+1 was to head A (A's loss on it),
  - whether t+1 starts a word or continues one.

    .venv/bin/python heads_gap.py models/c5_4ep/final/c5_4ep_s0.pt
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import torch
import torch.nn.functional as F

from build_tok4 import Fold
from build_tokenizer import make_encoder
from test_token_model import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--chars", type=int, default=120_000,
                    help="val characters per source")
    ap.add_argument("--win", type=int, default=1024)
    ap.add_argument("--skip", type=int, default=64,
                    help="positions per window not scored (short context)")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    meta = json.load(open("corpus5_data/tok32000_meta.json"))
    itos = meta["itos"]
    word_re = re.compile(meta["word_re"])
    enc = make_encoder([(tuple(p), n) for p, n in meta["merges"]],
                       {c: i for i, c in enumerate(meta["alphabet"])})
    fold = Fold(set(meta["alphabet"]))
    lens = np.array([len(s) for s in itos], dtype=np.float64)
    word_start = np.array([s[:1] in (" ", "\n", "\x00") for s in itos])

    def encode(t):
        t = t.translate(fold)
        return np.frombuffer(b"".join(enc(w) for w in word_re.findall(t)),
                             dtype=np.uint16).astype(np.int64)

    dev = a.device
    model, ck = load_model(a.ckpt, dev)
    K = ck["mtp"]
    T, S = a.win, a.skip
    srcs = sorted(glob.glob("corpus5_txt/*_val.txt")) + \
        ["corpus4_txt/p2_arith_val.txt", "corpus4_txt/p2_translate_val.txt"]

    rows, pool = [], []          # pool: (fed surprisal, word start, excess B)
    for path in srcs:
        name = os.path.basename(path)[:-len("_val.txt")]
        ids = encode(open(path, encoding="utf-8").read()[:a.chars])
        # loss[j][t]: head j at position t on its target ids[t+j+1]
        loss = [[] for _ in range(K + 1)]
        for s in range(0, len(ids) - T - K - 1, T - S):
            x = torch.tensor(ids[s:s + T + K + 1], device=dev)[None]
            feeds = [x[:, k + 1:k + 1 + T] for k in range(K)]
            # fp32: MPS bf16 attention can see the future (2026-10 note)
            with torch.no_grad():
                hs = model(x[:, :T], feeds)
                for j, h in enumerate(hs):
                    lg = model.head(h[0]).float()
                    y = x[0, j + 1:j + 1 + T]
                    loss[j].append(F.cross_entropy(lg, y, reduction="none")
                                   [S:].cpu().numpy())
        # window w starts at w*(T-S) and scores positions S..T-1 of itself,
        # so the scored positions are contiguous: row i is absolute t = S+i,
        # and head A at t+j is row i+j
        L = np.stack([np.concatenate(l) for l in loss])         # (K+1, N)
        N = L.shape[1] - K
        tt = S + np.arange(N)
        ch = [lens[ids[tt + j + 1]] for j in range(K + 1)]       # target chars
        ok = slice(0, N)
        row = {"source": name, "tokens": N,
               "chars_per_tok": ch[0].mean(),
               "A": L[0][ok].sum() / ch[0].sum()}
        for j in range(1, K + 1):
            aj = L[0][j:j + N]
            row["ABCD"[j]] = L[j][ok].sum() / ch[j].sum()
            row["ex" + "ABCD"[j]] = (L[j][ok] - aj).sum() / ch[j].sum()
            if j == 1:
                pool.append(np.stack([L[0][ok], word_start[ids[tt + 1]],
                                      L[1][ok] - aj, ch[1]]))
        rows.append(row)
        print(f"{name:<18} {row['tokens']:>6} tok  A {row['A']:.4f}  "
              + "  ".join(f"{h} {row[h]:.4f} (+{row['ex' + h]:.4f})"
                          for h in "BCD"[:K]), flush=True)

    print("\nnats/char; (+x) = excess over head A predicting the same token "
          "one/two/three positions later with the same tokens")
    print(f"\n{'source':<18} {'A':>7} {'B':>7} {'exB':>7} {'exC':>7} "
          f"{'exD':>7} {'exB/A':>6}")
    for r in sorted(rows, key=lambda r: r["exB"]):
        print(f"{r['source']:<18} {r['A']:>7.4f} {r['B']:>7.4f} "
              f"{r['exB']:>7.4f} {r['exC']:>7.4f} {r['exD']:>7.4f} "
              f"{r['exB'] / r['A']:>6.2f}")

    P = np.concatenate(pool, 1)
    sur, ws, ex, chb = P
    print("\nbranch B excess by how surprising the fed token t+1 was to "
          "head A (all sources pooled; nats per token)")
    print(f"{'A loss on t+1':<16} {'share':>6} {'mean excess':>12} "
          f"{'share of total excess':>22}")
    tot = ex.sum()
    for lo, hi in ((0, .1), (.1, .5), (.5, 1), (1, 2), (2, 4), (4, 8),
                   (8, 99)):
        m = (sur >= lo) & (sur < hi)
        print(f"{lo:>4}-{hi:<11} {m.mean():>6.1%} {ex[m].mean():>12.3f} "
              f"{ex[m].sum() / tot:>22.1%}")
    print("\nbranch B excess by the fed token t+1 (nats per token)")
    for lab, m in (("starts a word", ws == 1), ("continues a word", ws == 0)):
        print(f"{lab:<16} {m.mean():>6.1%} {ex[m].mean():>12.3f} "
              f"{ex[m].sum() / tot:>22.1%}")


if __name__ == "__main__":
    main()
