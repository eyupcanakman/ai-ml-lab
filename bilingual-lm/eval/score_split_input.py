"""Score checkpoints on plain, split and split-input val/char (2026-10-09).

The trainer logs the same three numbers, but its split draw comes from the
CUDA generator, so the cloud numbers of different runs are only comparable
to each other. This script scores every checkpoint on ONE local split draw:

  plain        val/char, nothing split (reproduces the trainer's line)
  split        input AND targets split (the old rule's training form)
  split-input  input split, targets original tokens, non-final pieces not
               scored (the --stochastok-input rule's form)

    .venv/bin/python score_split_input.py ckpt.pt [ckpt.pt ...]
"""
import argparse
import json

import numpy as np
import torch

from build_token_model import evaluate, evaluate_split_input, stochastok
from test_token_model import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--data", default="corpus5_data/tok32000")
    ap.add_argument("--p", type=float, default=0.1)
    ap.add_argument("--eval-chars", type=int, default=500_000)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    dev = a.device
    meta = json.load(open(f"{a.data}_meta.json"))
    itos = meta["itos"]
    V = len(itos)
    tok_lens = np.array([len(s) for s in itos], dtype=np.int32)
    lens_t = torch.from_numpy(tok_lens).to(dev)
    lt = torch.full((V,), -1, dtype=torch.long)
    rt = torch.full((V,), -1, dtype=torch.long)
    for (x, y), nid in meta["merges"]:
        lt[nid], rt[nid] = x, y
    lt, rt = lt.to(dev), rt.to(dev)
    val = np.load(f"{a.data}_val.npy")
    # the trainer's val prefix: the tokens covering --eval-chars characters
    n_eval = int(np.searchsorted(np.cumsum(tok_lens[val]), a.eval_chars)) + 1
    idv = torch.from_numpy(val[:n_eval].astype(np.int64)).to(dev)
    g_ = torch.Generator(device=dev).manual_seed(12345)
    split = stochastok(idv.unsqueeze(0), lt, rt, a.p, g_)[0]
    for path in a.ckpts:
        model, ck = load_model(path, dev)
        T = ck["win"]
        plain, _ = evaluate(model, idv, lens_t, dev, T)
        sp, _ = evaluate(model, split, lens_t, dev, T)
        si = evaluate_split_input(model, idv, lens_t, dev, T, lt, rt, a.p)
        print(f"{path}: plain {plain:.4f}  split {sp:.4f}  "
              f"split-input {si:.4f}  (p {a.p}, win {T})", flush=True)
        del model
        if dev == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
