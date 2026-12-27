"""
Classify a single image with the trained linear model (NumPy version).

Run with CPython:
    python classify.py path/to/image.png
    python classify.py path/to/image.png my_model.npz      # pick a specific model
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
DEFAULT_MODEL = "classifier_model.npz"


def texture_feature(a):
    """Per-pixel local roughness: std of each pixel's 3x3 neighborhood."""
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
    neigh = np.stack([p[i:i + 32, j:j + 32] for i in range(3) for j in range(3)])
    return neigh.std(axis=0).reshape(-1)


def image_features(path, categories):
    """Identical preprocessing to training, built from the requested categories."""
    img = Image.open(path).convert("RGB").resize((32, 32))
    a = np.frombuffer(img.tobytes(), dtype=np.uint8).astype(np.float32).reshape(32, 32, 3) / 255.0
    parts = []
    if "raw" in categories:
        parts.append(a.reshape(-1))
    if "edges" in categories:
        right = np.zeros_like(a); right[:, :-1, :] = np.abs(a[:, :-1, :] - a[:, 1:, :])
        down = np.zeros_like(a);  down[:-1, :, :] = np.abs(a[:-1, :, :] - a[1:, :, :])
        parts.append((right + down).reshape(-1))
    if "texture" in categories:
        parts.append(texture_feature(a))
    return np.concatenate(parts)


def softmax(scores):
    scores = scores - scores.max()
    exps = np.exp(scores)
    return exps / exps.sum()


def main():
    if len(sys.argv) < 2:
        print("Usage: python classify.py <image.png> [model.npz]")
        return
    model_file = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL
    if not Path(model_file).exists():
        print(f"No model found ({model_file}). Run train_classifier.py first.")
        return

    data = np.load(model_file)
    W2, b2 = data["W2"], data["b2"]
    W1 = data["W1"] if "W1" in data.files else None
    b1 = data["b1"] if "b1" in data.files else None
    categories = str(data["features"]).split(",")

    x = image_features(sys.argv[1], categories)
    if "keep_idx" in data.files:                             # same blind subsample as training
        x = x[data["keep_idx"]]
    if "pca_components" in data.files:                       # same PCA transform as training
        x = (x - data["pca_mean"]) @ data["pca_components"].T

    if W1 is not None:                                       # hidden net: pixels -> ReLU -> scores
        h = np.maximum(0.0, W1 @ x + b1)                    # all units on, no dropout at test time
        scores = W2 @ h + b2
    else:                                                    # linear model
        scores = W2 @ x + b2
    probs = softmax(scores)

    ranking = np.argsort(probs)[::-1]
    winner = int(ranking[0])
    print(f"\nPrediction: {CLASSES[winner]}  ({probs[winner] * 100:.1f}% confident)\n")

    print("Full ranking:")
    for c in ranking:
        bar = "#" * int(probs[c] * 40)
        print(f"  {CLASSES[c]:11s} {probs[c] * 100:5.1f}%  {bar}")


if __name__ == "__main__":
    main()
