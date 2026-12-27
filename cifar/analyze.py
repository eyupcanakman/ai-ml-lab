"""
Look INSIDE a trained CIFAR model. Weights-only analyses plus one behaviour check.

    python analyze.py                       # analyses resnet_model.pt
    python analyze.py --model torch_model.pt

Produces:
  1. stem_filters.png   the 64 first-layer 3x3 filters, upscaled, as a grid
  2. a capacity report  BN-gamma "aliveness": dead channels + which residual
                        blocks actually turned on (measures effective vs raw size)
  3. fc class-similarity which classes the net represents as near-neighbours
  4. a confusion matrix what it really mixes up on the test set
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from train_resnet import load_split, CLASSES
from classify_torch import build_from_checkpoint


def stem_filters_png(model, out="stem_filters.png", up=28, pad=3, cols=8):
    """Each layer-1 filter is a 3x3 RGB patch. Normalise each to 0..255, upscale so
    3x3 is actually visible, tile into a grid. Bright = strong positive weight."""
    w = model.stem[0].weight.detach().cpu().numpy()      # (out, 3, 3, 3)
    n = w.shape[0]
    rows = (n + cols - 1) // cols
    canvas = np.full((rows * (up + pad) + pad, cols * (up + pad) + pad, 3), 30, np.uint8)
    for i in range(n):
        f = w[i].transpose(1, 2, 0)                       # (3,3,3) HWC
        f = (f - f.min()) / (f.max() - f.min() + 1e-8)    # each filter its own scale
        tile = np.kron((f * 255).astype(np.uint8), np.ones((up // 3, up // 3, 1), np.uint8))
        r, c = divmod(i, cols)
        y, x = pad + r * (up + pad), pad + c * (up + pad)
        canvas[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
    Image.fromarray(canvas).save(out)
    # crude colour-vs-grey split: how many filters are near-grey (R~G~B) = edge/luma
    grey = 0
    for i in range(n):
        f = w[i]
        spread = np.mean([np.std(f[c]) for c in range(3)])
        chan_diff = np.std(f.mean(axis=(1, 2)))           # variation across R,G,B means
        if chan_diff < 0.25 * spread:
            grey += 1
    print(f"1) STEM FILTERS  -> {out}  ({n} filters, 3x3 RGB)")
    print(f"     ~{grey}/{n} are near-grey (edge/brightness detectors), "
          f"~{n - grey}/{n} are colour-selective\n")


def capacity_report(model):
    """BN gamma scales each channel AFTER normalisation. gamma ~ 0 means the net
    turned that channel off -> a dead channel, capacity it declined to use.
    For residual blocks, bn2's gamma scales F(x); small ||gamma|| = the block stayed
    near identity = depth the net did not need. We zero-init bn2.gamma, so anything
    that grew is a block that chose to switch ON."""
    print("2) CAPACITY USAGE  (how much of the raw size is really used)")
    dead_tot = chan_tot = 0
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.BatchNorm2d) and name.endswith("bn1"):
            g = m.weight.detach().abs().cpu().numpy()
            dead = int((g < 0.05 * g.mean()).sum())
            dead_tot += dead
            chan_tot += g.size
    print(f"     dead channels (|gamma| ~ 0): {dead_tot}/{chan_tot} "
          f"({100 * dead_tot / max(chan_tot,1):.1f}%)")
    # residual block on/off, per stage
    for s in (1, 2, 3):
        stage = getattr(model, f"stage{s}", None)
        if stage is None:
            continue
        strengths = [float(b.bn2.weight.detach().abs().mean()) for b in stage]
        on = sum(v > 0.05 for v in strengths)
        bars = " ".join(f"{v:.2f}" for v in strengths)
        print(f"     stage{s}: {on}/{len(strengths)} blocks ON   mean|bn2 gamma| = [{bars}]")
    print()


def fc_similarity(model, k=5):
    """The final linear layer is one weight vector per class over the pooled features.
    Two classes with near-parallel vectors are 'seen the same way' -> easy to confuse."""
    W = model.fc.weight.detach().cpu().numpy()            # (10, feat)
    Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)
    sim = Wn @ Wn.T
    pairs = [(sim[i, j], CLASSES[i], CLASSES[j])
             for i in range(10) for j in range(i + 1, 10)]
    pairs.sort(reverse=True)
    print("3) CLASS SIMILARITY IN FEATURE SPACE  (cosine of fc weight vectors)")
    for s, a, b in pairs[:k]:
        print(f"     {s:+.2f}  {a:>11s} ~ {b}")
    print()


@torch.no_grad()
def confusion(model, device, per_class=1000, chunk=500):
    Xte, yte = load_split("test", per_class)
    model.eval().to(device)
    preds = []
    for s in range(0, len(yte), chunk):
        preds.append(model(Xte[s:s + chunk].to(device)).argmax(1).cpu())
    pred = torch.cat(preds).numpy()
    y = yte.numpy()
    M = np.zeros((10, 10), int)
    for t, p in zip(y, pred):
        M[t, p] += 1
    print("4) CONFUSION MATRIX  (row = truth, col = prediction)")
    print("            " + " ".join(f"{c[:4]:>4s}" for c in CLASSES))
    for i in range(10):
        acc = M[i, i] / M[i].sum()
        print(f"     {CLASSES[i]:>10s} " + " ".join(f"{M[i, j]:4d}" for j in range(10))
              + f"   {acc:.3f}")
    print(f"     overall acc {np.trace(M) / M.sum():.4f}")
    off = [(M[i, j] + M[j, i], CLASSES[i], CLASSES[j])
           for i in range(10) for j in range(i + 1, 10)]
    off.sort(reverse=True)
    print("     most-confused pairs (both directions):")
    for n, a, b in off[:5]:
        print(f"        {n:4d}   {a} <-> {b}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet_model.pt")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    args = ap.parse_args()
    dev = args.device
    if dev == "auto":
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(dev)

    model, name = build_from_checkpoint(torch.load(args.model, map_location="cpu"))
    print(f"\nmodel: {args.model}  ->  {name}\n")

    if hasattr(model, "stem"):
        stem_filters_png(model)
        capacity_report(model)
    fc_similarity(model)
    confusion(model, device)


if __name__ == "__main__":
    main()
