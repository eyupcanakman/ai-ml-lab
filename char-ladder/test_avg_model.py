"""Test a rung 3 averaging model: both val cards, and samples that keep the
prefix-mean over EVERYTHING generated so far -- unlimited context at last.

    .venv/bin/python test_avg_model.py --model models/avg_hybrid_e48_h512.pt
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch

import build_avg_model as bam
from build_avg_model import AvgModel, evaluate
from build_charpos_model import CAP, story_positions
from prep_stories import load_corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/avg_hybrid_e48_h512.pt")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ck = torch.load(args.model, weights_only=True, map_location="cpu")
    if isinstance(ck.get("dq"), bool) and ck["dq"]:   # old boolean deep-qkv,
        raise SystemExit("checkpoint used --deep-qkv, removed after losing on all cards")
    data = str(ck["data"])
    train, val, itos = load_corpus(data)
    V = len(itos)
    bam.T = int(ck.get("win", 256))          # evaluate() windows must match
    cap = int(ck.get("pos_cap", CAP))
    model = AvgModel(V, int(ck["E"]), int(ck["H"]), int(ck["n_pos"]), str(ck["mode"]),
                     int(ck.get("H2", 0)), int(ck.get("H3", 0)),
                     bool(ck.get("mm", False)), bool(ck.get("sc", False)),
                     bool(ck.get("fm", False)), bool(ck.get("ns", False)),
                     bam.T, int(ck.get("mem", 256)), int(ck.get("heads", 1)),
                     int(ck.get("dq", 32)), int(ck.get("dv", 0)),
                     int(ck.get("mem_stride", 1)), str(ck.get("mem_pool", "mean")),
                     bool(ck.get("norm", False)), bool(ck.get("res", False)),
                     bool(ck.get("spread", False)), bool(ck.get("gate_ctx", False)),
                     bool(ck.get("attn2", False)), int(ck.get("slots", 16)),
                     bool(ck.get("ckpt_mem", False)), int(ck.get("blocks", 0)),
                     int(ck.get("block_heads", 4)),
                     bool(ck.get("no_branch_attn", False)),
                     bool(ck.get("rope", False)),
                     bool(ck.get("no_att_dist", False)))
    model.load_state_dict(ck["model"])
    model.eval()

    to = lambda a: torch.from_numpy(a.astype(np.int64))
    pos_va = story_positions(val, cap)
    va = evaluate(model, to(val), to(pos_va), "cpu")
    print(f"{args.model}  (mode {ck['mode']})")
    print(f"  val loss {va:.4f}   ppl {math.exp(va):.2f}   bpc {va / math.log(2):.3f}")
    for v2 in sorted(Path(data).parent.glob("*_val.npy")):
        if v2.name == "char_val.npy":
            continue
        ev = np.load(v2)
        va2 = evaluate(model, to(ev), to(story_positions(ev, cap)), "cpu")
        print(f"  report card, {v2.name.replace('_val.npy', '')} val: "
              f"loss {va2:.4f}   bpc {va2 / math.log(2):.3f}")

    if str(ck["mode"]) == "scratch" and hasattr(model, "last_keep"):
        print(f"  keep-gate average {model.last_keep:.3f} -> rough retention "
              f"horizon ~{1 / max(1e-3, 1 - model.last_keep):.0f} chars")
    if str(ck["mode"]) == "salient":
        a = model.sal_char.weight.squeeze(1).detach().numpy()
        order = np.argsort(a)[::-1]
        fmt = lambda ii: "  ".join(f"{itos[j]!r}{a[j]:+.2f}" for j in ii)
        print(f"\n  learned char saliency, most memorable:  {fmt(order[:8])}")
        print(f"  least memorable:                        {fmt(order[-8:])}")
        b = model.sal_dist.detach().numpy()
        print("  learned distance bias: " + "  ".join(
            f"d={d}:{b[d]:+.2f}" for d in (0, 1, 2, 4, 16, 64, 255)))

    rng = np.random.default_rng(args.seed)
    bounds = np.flatnonzero(train == 0)
    bounds = bounds[bounds >= 16]
    for s in range(args.samples):
        b = int(rng.choice(bounds)) if len(bounds) else int(rng.integers(16, len(train)))
        hist = [int(c) for c in train[b - 15:b + 1]]
        pos, out = 0, []
        with torch.no_grad():
            for _ in range(600):
                x = torch.tensor([hist])                      # FULL history, every step
                p = torch.full((1, len(hist)), min(pos, cap))
                logits = model(x, p)[0, -1]
                pr = torch.softmax(logits, 0).numpy()
                i = int(np.searchsorted(pr.cumsum(), rng.random() * pr.sum()))
                if i == 0:
                    break
                out.append(itos[i])
                hist.append(i)
                pos += 1
        print(f"\n[{s}] {''.join(out)[:400]}")


if __name__ == "__main__":
    main()
