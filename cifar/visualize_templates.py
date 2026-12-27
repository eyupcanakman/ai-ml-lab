"""
Visualize the trained linear classifier as 10 image templates.

Each COLUMN of W is 3072 weights = a 32x32x3 "template" the model compares
images against. Rendering them shows WHAT the model actually learned: mostly
average color + rough layout per class. Bright spots = "pixels here push
TOWARD this class"; dark spots = "push away".

Run:  python visualize_templates.py   ->  writes templates.png
"""

import numpy as np
from PIL import Image, ImageDraw

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
MODEL_FILE = "classifier_model.npz"

SCALE = 5            # upscale 32px -> 160px so it's visible
PAD = 8
LABEL_H = 16
COLS, ROWS = 5, 2

data = np.load(MODEL_FILE)
if "W" in data.files:                      # earlier model files: (3072, 10)
    W = data["W"]
else:                                      # current train_classifier.py: W2 is (10, features)
    features = str(data["features"]).split(",")
    if any(k in data.files for k in ("W1", "keep_idx", "pca_components")) or "raw" not in features:
        raise SystemExit("Templates need a linear model on raw pixels: train with "
                         "--hidden 0 and raw in --features, without --pca-dim or --keep-frac.")
    W = data["W2"][:, :3072].T             # raw pixels are the first 3072 features

cell = 32 * SCALE
tile_w = cell + PAD * 2
tile_h = cell + PAD * 2 + LABEL_H
grid = Image.new("RGB", (tile_w * COLS, tile_h * ROWS), (25, 25, 25))
draw = ImageDraw.Draw(grid)

for c, name in enumerate(CLASSES):
    w = W[:, c].reshape(32, 32, 3)                    # back to image shape
    w = (w - w.min()) / (w.max() - w.min() + 1e-9)    # normalize to 0..1 for display
    tile = Image.fromarray((w * 255).astype(np.uint8)).resize(
        (cell, cell), Image.NEAREST)

    col, row = c % COLS, c // COLS
    x0 = col * tile_w + PAD
    y0 = row * tile_h + PAD
    grid.paste(tile, (x0, y0))
    draw.text((x0, y0 + cell + 2), name, fill=(235, 235, 235))

grid.save("templates.png")
print("Wrote templates.png  (each tile = one class's learned template)")
