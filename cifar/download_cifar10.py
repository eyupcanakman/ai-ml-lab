"""
Download CIFAR-10 and save as organized PNG files + training tokens.
"""

import os
import json
import pickle
import tarfile
import urllib.request
import numpy as np
from PIL import Image
from pathlib import Path

DATA_DIR = Path("cifar10_raw")
IMG_DIR = Path("cifar10_images")
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR_TAR = DATA_DIR / "cifar-10-python.tar.gz"

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# ============================
# 1. Download
# ============================
DATA_DIR.mkdir(exist_ok=True)

if not CIFAR_TAR.exists():
    print(f"Downloading CIFAR-10 (~170MB)...")
    urllib.request.urlretrieve(CIFAR_URL, CIFAR_TAR)
    print("Download complete.")
else:
    print("CIFAR-10 archive already exists.")

# ============================
# 2. Extract
# ============================
print("Extracting...")
with tarfile.open(CIFAR_TAR, "r:gz") as tar:
    tar.extractall(DATA_DIR)

CIFAR_DIR = DATA_DIR / "cifar-10-batches-py"

def load_batch(filepath):
    with open(filepath, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    images = d[b"data"]  # (N, 3072) uint8
    labels = d[b"labels"]
    # Reshape: 3072 = 3 * 32 * 32 → (N, 3, 32, 32) → (N, 32, 32, 3)
    images = images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, labels

# Load all training batches
train_images, train_labels = [], []
for i in range(1, 6):
    imgs, lbls = load_batch(CIFAR_DIR / f"data_batch_{i}")
    train_images.append(imgs)
    train_labels.extend(lbls)
train_images = np.concatenate(train_images)
train_labels = np.array(train_labels)

# Load test batch
test_images, test_labels = load_batch(CIFAR_DIR / "test_batch")
test_labels = np.array(test_labels)

print(f"Loaded: {len(train_images)} train, {len(test_images)} test images")
print(f"Shape: {train_images[0].shape} (32x32 RGB)")
print(f"Classes: {CLASSES}")

# ============================
# 3. Save as organized PNGs
# ============================
print("\nSaving images as PNGs...")

for split, images, labels in [("train", train_images, train_labels),
                               ("test", test_images, test_labels)]:
    for cls in CLASSES:
        (IMG_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    class_counts = {c: 0 for c in CLASSES}
    for i, (img, label) in enumerate(zip(images, labels)):
        cls = CLASSES[label]
        class_counts[cls] += 1
        filepath = IMG_DIR / split / cls / f"{cls}_{class_counts[cls]:05d}.png"
        Image.fromarray(img).save(filepath)

    print(f"  {split}: {len(images)} images saved")
    for cls, count in class_counts.items():
        print(f"    {cls}: {count}")

# ============================
# 4. Show sample images
# ============================
print(f"\n{'=' * 60}")
print("SAMPLE: First image of each class")
print("=" * 60)

# Create a grid of sample images (10 classes x 5 examples)
GRID_COLS = 10
GRID_ROWS = 5
SCALE = 4
PADDING = 4
LABEL_H = 20

cell = 32 * SCALE
grid_w = GRID_COLS * (cell + PADDING) + PADDING
grid_h = GRID_ROWS * (cell + PADDING) + PADDING + LABEL_H

grid = Image.new("RGB", (grid_w, grid_h), (255, 255, 255))

for col, cls in enumerate(CLASSES):
    # Find first 5 images of this class
    indices = np.where(train_labels == col)[0][:GRID_ROWS]
    for row, idx in enumerate(indices):
        img = Image.fromarray(train_images[idx])
        img_scaled = img.resize((cell, cell), Image.NEAREST)
        x = PADDING + col * (cell + PADDING)
        y = LABEL_H + PADDING + row * (cell + PADDING)
        grid.paste(img_scaled, (x, y))

grid.save("cifar10_samples.png")
print("Saved: cifar10_samples.png")

# ============================
# 5. Stats
# ============================
print(f"\n{'=' * 60}")
print("DATASET READY")
print("=" * 60)
print(f"  Images dir:    {IMG_DIR.absolute()}/")
print(f"  Structure:     cifar10_images/train/<class>/*.png")
print(f"                 cifar10_images/test/<class>/*.png")
print(f"  Train images:  {len(train_images)}")
print(f"  Test images:   {len(test_images)}")
print(f"  Image size:    32x32 RGB")
print(f"  Classes:       {', '.join(CLASSES)}")
print(f"  Total files:   {len(train_images) + len(test_images)} PNGs")
