"""
Classify images with a trained PyTorch model (ResNet or the plain CNN).

The architecture is inferred from the checkpoint itself, so the same command works for
resnet_model.pt and torch_model.pt.

    python classify_torch.py photo.png                      # one image
    python classify_torch.py a.png b.png c.png              # several
    python classify_torch.py --random 10                    # 10 random TEST images, with truth
    python classify_torch.py photo.png --model torch_model.pt

Preprocessing must match training exactly: resize to 32x32, RGB, scale to 0..1, NCHW.
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from train_resnet import ResNet, CIFAR_DIR, CLASSES
from train_torch import Net


def build_from_checkpoint(sd):
    """Figure out which architecture (and how big) produced this state_dict."""
    if any(k.startswith("stem") for k in sd):
        width = sd["stem.0.weight"].shape[0]
        blocks = sum(1 for k in sd if k.startswith("stage1.") and k.endswith(".conv1.weight"))
        # deform layers carry extra offset-predictor keys; find which stages have them
        stages = "".join(s for s in "123" if any(f"stage{s}." in k and ".offset." in k for k in sd))
        conv, stages = ("deform", stages) if stages else ("dense", "123")
        # SE leaves ".se." keys; a separate ContextNet leaves "ctxnet." keys. Tell the two
        # gating modes apart by what the first SE layer reads: its own channels or the context.
        se, se_ctx = "off", 0
        if any(k.startswith("ctxnet.") for k in sd):
            se, se_ctx = "early", sd["ctxnet.conv.weight"].shape[0]
        elif any(".se." in k for k in sd):
            se = "deep" if sd["stage3.0.se.fc1.weight"].shape[1] == 4 * width else "early"
        model = ResNet(blocks=blocks, width=width, conv=conv, conv_stages=stages,
                       se=se, se_ctx=se_ctx)
        name = (f"ResNet-{6 * blocks + 2} (width {width}"
                + (f", {conv}@{stages}" if conv != "dense" else "")
                + (f", se={se}" if se != "off" else "") + ")")
    else:
        k1 = sd["conv1.weight"].shape[0]
        k2 = sd["conv2.weight"].shape[0]
        k3 = sd["conv3.weight"].shape[0]
        hidden = sd["fc1.weight"].shape[0]
        model = Net(k1, k2, k3, hidden)
        name = f"plain CNN (conv{k1}/{k2}/{k3}, hidden {hidden})"
    model.load_state_dict(sd)
    model.eval()                      # dropout off, BN on running stats
    return model, name


def load_image(path):
    """One image -> (1,3,32,32) in 0..1. Identical to the training preprocessing."""
    img = Image.open(path).convert("RGB").resize((32, 32))
    a = np.frombuffer(img.tobytes(), np.uint8).reshape(32, 32, 3)
    x = torch.from_numpy(a.copy()).float().div_(255.0)
    return x.permute(2, 0, 1).unsqueeze(0)


@torch.no_grad()
def classify(model, paths, truths=None):
    x = torch.cat([load_image(p) for p in paths])
    probs = torch.softmax(model(x), dim=1)
    hits = 0
    for i, path in enumerate(paths):
        p = probs[i]
        order = torch.argsort(p, descending=True)
        win = int(order[0])
        truth = truths[i] if truths else None
        mark = ""
        if truth is not None:
            ok = CLASSES[win] == truth
            hits += ok
            mark = "  OK" if ok else f"  WRONG (true: {truth})"
        print(f"\n{Path(path).name}")
        print(f"  Prediction: {CLASSES[win]}  ({p[win] * 100:.1f}% confident){mark}")
        for c in order[:4]:
            bar = "#" * int(p[c] * 40)
            print(f"    {CLASSES[c]:11s} {p[c] * 100:5.1f}%  {bar}")
    if truths:
        print(f"\n{hits}/{len(paths)} correct")


def main():
    ap = argparse.ArgumentParser(description="Classify images with a trained PyTorch model.")
    ap.add_argument("images", nargs="*", help="image files to classify")
    ap.add_argument("--model", default="resnet_model.pt")
    ap.add_argument("--random", type=int, default=0,
                    help="instead of files, pick N random TEST images (true label known)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if not Path(args.model).exists():
        print(f"No model found ({args.model}). Train one first.")
        return
    model, name = build_from_checkpoint(torch.load(args.model, map_location="cpu"))
    print(f"model: {args.model}  ->  {name}")

    if args.random:
        if args.seed is not None:
            random.seed(args.seed)
        pool = [(p, c) for c in CLASSES for p in (CIFAR_DIR / "test" / c).glob("*.png")]
        picks = random.sample(pool, min(args.random, len(pool)))
        classify(model, [p for p, _ in picks], [c for _, c in picks])
    elif args.images:
        classify(model, args.images)
    else:
        print("Give image files, or use --random N")


if __name__ == "__main__":
    main()
