"""Build a CIFAR-free CINIC-10 training pool: 210k extra images, 21k per class.

CINIC-10 is CIFAR-10's 60k plus 210k ImageNet images downsampled to 32x32 and mapped
onto the same 10 classes. Its own train/valid/test split scatters all 60k CIFAR images
across all three, so using any CINIC split as-is would put CIFAR-10 TEST images into our
training data and destroy every number this project has produced.

The two sources are separable by filename: CIFAR-derived files are cifar10-<split>-<n>.png
and ImageNet-derived files are n<wnid>_<n>.png. This keeps only the latter, from all three
splits, so the result is disjoint from CIFAR-10 by construction and safe to add to
training while still testing on the original CIFAR-10 test set.

    python prep_cinic.py          # writes extra_data/cinic_imagenet.pt
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path("extra_data/cinic10")
OUT = Path("extra_data/cinic_imagenet.pt")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def main():
    if not ROOT.exists():
        sys.exit(f"{ROOT} not found -- extract CINIC-10.tar.gz there first")
    xs, ys, t0, skipped = [], [], time.time(), 0
    for ci, name in enumerate(CLASSES):
        n0 = len(ys)
        for split in ("train", "valid", "test"):
            d = ROOT / split / name
            if not d.is_dir():
                continue
            for p in sorted(d.glob("*.png")):
                if p.name.startswith("cifar10-"):     # the CIFAR-10 half: must not leak
                    skipped += 1
                    continue
                img = Image.open(p).convert("RGB")
                if img.size != (32, 32):
                    img = img.resize((32, 32))
                xs.append(np.frombuffer(img.tobytes(), np.uint8).reshape(32, 32, 3))
                ys.append(ci)
        print(f"  {name:11s} {len(ys) - n0:6d} images  ({time.time() - t0:.0f}s)")
        sys.stdout.flush()
    X = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous()   # uint8 NCHW
    y = torch.tensor(ys, dtype=torch.long)
    torch.save({"X": X, "y": y}, OUT)
    print(f"\n{len(y)} ImageNet-derived images kept, {skipped} CIFAR-10 images excluded")
    print(f"per class: {torch.bincount(y).tolist()}")
    print(f"wrote {OUT}  ({OUT.stat().st_size / 1e6:.0f} MB)  in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
