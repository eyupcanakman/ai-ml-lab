"""
From-scratch linear image classifier for CIFAR-10 — NumPy, mini-batched, composable
features, optional PCA.

Pipeline:
    features (any mix of raw / edges / texture)  ->  optional PCA  ->  linear classifier

Feature categories (each is one nonlinear+complementary view of the image):
    raw      3072  the pixels themselves (color/brightness)
    edges    3072  |pixel-right| + |pixel-down|  (where colors change = shape)
    texture  3072  std of each pixel's 3x3 neighborhood (how rough/busy a region is)

Training math (unchanged):
    scores = Xb @ Wᵀ + b ; probs = softmax ; error = probs - onehot
    grad_W = errorᵀ @ Xb / B ; v = β·v + grad ; W -= lr·v

Run with CPython, NOT PyPy:
    python train_classifier.py --features raw,edges
    python train_classifier.py --features raw,edges,texture
    python train_classifier.py --features raw,edges,texture --pca-dim 300
    python train_classifier.py --help
"""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image          # only to read PNG pixels

CIFAR_DIR = Path("cifar10_images")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
NUM_CLASSES = len(CLASSES)
ALL_CATEGORIES = ["raw", "edges", "texture"]   # fixed order, so train/classify agree


def parse_args():
    p = argparse.ArgumentParser(
        description="Train a linear CIFAR-10 classifier (NumPy, from scratch).")
    p.add_argument("--features", default="raw",
                   help="comma list from {raw,edges,texture} (default: raw, let the net learn features)")
    p.add_argument("--pca-dim", type=int, default=0,
                   help="0 = no PCA (default). >0 = compress features to this many PCA dims")
    p.add_argument("--pca-fit-samples", type=int, default=10000,
                   help="how many training images to estimate the PCA directions from")
    p.add_argument("--keep-frac", type=float, default=1.0,
                   help="1.0 = keep all features (default). <1.0 = randomly keep this "
                        "fraction (blind subsample, e.g. 0.34 cuts ~66%%)")
    p.add_argument("--whiten", action="store_true",
                   help="PCA-whiten: scale each PCA direction to unit variance (needs --pca-dim)")
    p.add_argument("--train-per-class", type=int, default=5000,
                   help="images per class to train on (5000 = all 50k, default)")
    p.add_argument("--test-per-class", type=int, default=200,
                   help="held-out images per class for the test score (default 200)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001, help="learning rate")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--hidden", type=int, default=256,
                   help="hidden layer size (0 = linear model, the old behavior)")
    p.add_argument("--dropout", type=float, default=0.0,
                   help="fraction of hidden units to randomly zero each batch (0 = off)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-file", default="classifier_model.npz",
                   help="where to save the trained model")
    return p.parse_args()


def texture_feature(a):
    """Per-pixel local roughness: std of each pixel's 3x3 neighborhood (per channel).
    Smooth regions -> ~0, busy/textured regions -> large. Nonlinear (variance)."""
    p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")                  # (34,34,3)
    neigh = np.stack([p[i:i + 32, j:j + 32] for i in range(3) for j in range(3)])  # (9,32,32,3)
    return neigh.std(axis=0).reshape(-1)                                  # 3072 values


def image_features(path, categories):
    """PNG -> float32 feature vector built from the requested categories (fixed order)."""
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


def load_split(split, per_class, categories):
    xs, ys = [], []
    for class_index, name in enumerate(CLASSES):
        for p in sorted((CIFAR_DIR / split / name).glob("*.png"))[:per_class]:
            xs.append(image_features(p, categories))
            ys.append(class_index)
    return np.stack(xs), np.array(ys, dtype=np.int64)


def fit_pca(X, k, max_samples, whiten=False):
    """Top-k principal directions of X. Returns (mean (F,), components (k, F)).
    If whiten=True, each direction is divided by its std (sqrt of its variance),
    so projected coordinates come out with unit variance per direction."""
    mean = X.mean(axis=0)
    Xs = X if len(X) <= max_samples else X[np.random.choice(len(X), max_samples, replace=False)]
    Xc = Xs - mean
    cov = (Xc.T @ Xc) / len(Xs)
    vals, vecs = np.linalg.eigh(cov)              # vals = variance along each direction
    top_vecs = vecs[:, ::-1][:, :k]               # (F, k) top-k directions (as columns)
    top_vals = vals[::-1][:k]                      # (k,)  their variances
    components = np.ascontiguousarray(top_vecs.T)  # (k, F) directions as rows
    if whiten:
        components = components / np.sqrt(top_vals + 1e-8)[:, None]   # ÷ std → unit variance
    return mean.astype(np.float32), components.astype(np.float32)


def softmax(scores):
    scores = scores - scores.max(axis=-1, keepdims=True)
    exps = np.exp(scores)
    return exps / exps.sum(axis=-1, keepdims=True)


def relu(x):
    return np.maximum(0.0, x)


def forward(X, W1, b1, W2, b2, drop_mask=None):
    """Two-layer forward pass. W2 is always the output matrix.
    If W1 is None there is no hidden layer -> the old linear model.
    drop_mask (training only) zeros a random subset of hidden units."""
    if W1 is None:
        return X @ W2.T + b2, None, None
    h_pre = X @ W1.T + b1          # (B, H)  pre-activation (before the bend)
    h = relu(h_pre)               # (B, H)  bent hidden features
    if drop_mask is not None:
        h = h * drop_mask         # dropout: kill a random subset of units
    return h @ W2.T + b2, h, h_pre


def evaluate(X, y, W1, b1, W2, b2):
    scores, _, _ = forward(X, W1, b1, W2, b2)
    return (scores.argmax(axis=1) == y).mean()


def main():
    args = parse_args()
    categories = [c.strip() for c in args.features.split(",") if c.strip()]
    bad = [c for c in categories if c not in ALL_CATEGORIES]
    if bad:
        print(f"Unknown feature category {bad}; choose from {ALL_CATEGORIES}")
        return
    np.random.seed(args.seed)

    print(f"Config: features={','.join(categories)}  hidden={args.hidden}  dropout={args.dropout}  "
          f"pca_dim={args.pca_dim}  epochs={args.epochs}  batch={args.batch_size}  lr={args.lr}  momentum={args.momentum}")
    print("Loading data...")
    t0 = time.time()
    X_train, y_train = load_split("train", args.train_per_class, categories)
    X_test, y_test = load_split("test", args.test_per_class, categories)
    orig_features = X_train.shape[1]
    print(f"  {len(y_train)} train, {len(y_test)} test images, {orig_features} features "
          f"({time.time() - t0:.1f}s to load)")

    # optional blind subsample: randomly keep a fraction of the feature columns
    keep_idx = None
    if args.keep_frac < 1.0:
        F = X_train.shape[1]
        rng = np.random.RandomState(args.seed)
        k = max(1, int(round(F * args.keep_frac)))
        keep_idx = np.sort(rng.choice(F, k, replace=False))
        X_train, X_test = X_train[:, keep_idx], X_test[:, keep_idx]
        print(f"  blind subsample: {F} -> {k} features (kept {args.keep_frac:.0%})")

    mean = components = None
    if args.pca_dim > 0:
        pre = X_train.shape[1]
        t0 = time.time()
        mean, components = fit_pca(X_train, args.pca_dim, args.pca_fit_samples, args.whiten)
        X_train = ((X_train - mean) @ components.T).astype(np.float32)
        X_test = ((X_test - mean) @ components.T).astype(np.float32)
        print(f"  PCA{' + whiten' if args.whiten else ''}: {pre} -> {args.pca_dim} dims "
              f"({time.time() - t0:.1f}s to fit)")

    n, n_features = X_train.shape
    H = args.hidden

    if H > 0:
        # He init: std = sqrt(2 / fan_in) keeps ReLU activations from shrinking
        # or blowing up as signal passes through each layer.
        W1 = (np.random.randn(H, n_features) * np.sqrt(2.0 / n_features)).astype(np.float32)
        b1 = np.zeros(H, dtype=np.float32)
        W2 = (np.random.randn(NUM_CLASSES, H) * np.sqrt(2.0 / H)).astype(np.float32)
        b2 = np.zeros(NUM_CLASSES, dtype=np.float32)
        n_weights = W1.size + b1.size + W2.size + b2.size
        print(f"  hidden net: {n_features} -> {H} (ReLU) -> {NUM_CLASSES}   {n_weights} weights\n")
    else:
        W1 = b1 = None
        W2 = (np.random.randn(NUM_CLASSES, n_features) * 0.01).astype(np.float32)
        b2 = np.zeros(NUM_CLASSES, dtype=np.float32)
        print(f"  linear: {n_features} features -> {W2.size + b2.size} weights\n")

    vW1 = None if W1 is None else np.zeros_like(W1)
    vb1 = None if b1 is None else np.zeros_like(b1)
    vW2 = np.zeros_like(W2)
    vb2 = np.zeros_like(b2)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = np.random.permutation(n)
        total_loss = 0.0
        correct = 0

        for start in range(0, n, args.batch_size):
            idx = order[start:start + args.batch_size]
            Xb = X_train[idx]
            yb = y_train[idx]
            B = len(idx)

            # ---- forward ----
            drop_mask = None
            if args.dropout > 0.0 and W1 is not None:
                keep = 1.0 - args.dropout
                # inverted dropout: keep a random subset, rescale by 1/keep so the
                # layer's average output matches test time (when nothing is dropped).
                drop_mask = (np.random.random((B, H)) < keep).astype(np.float32) / keep
            scores, h, h_pre = forward(Xb, W1, b1, W2, b2, drop_mask)
            probs = softmax(scores)
            total_loss += -np.log(probs[np.arange(B), yb] + 1e-9).sum()
            correct += int((scores.argmax(axis=1) == yb).sum())

            # ---- backward ----
            error = probs.copy()
            error[np.arange(B), yb] -= 1.0       # Step 1: blame at the scores
            error /= B

            top_input = Xb if W1 is None else h   # whatever fed the output matrix
            grad_W2 = error.T @ top_input         # Step 2: grad for the output matrix
            grad_b2 = error.sum(axis=0)

            if W1 is not None:
                d_h = error @ W2                  # Step 3: push blame back through W2
                if drop_mask is not None:
                    d_h = d_h * drop_mask         # dropped units get no gradient
                d_h_pre = d_h * (h_pre > 0)       # Step 4: gate it through the ReLU
                grad_W1 = d_h_pre.T @ Xb          # Step 5: grad for the hidden matrix
                grad_b1 = d_h_pre.sum(axis=0)

            # ---- update (all grads use pre-update weights, so compute then step) ----
            vW2 = args.momentum * vW2 + grad_W2
            vb2 = args.momentum * vb2 + grad_b2
            W2 -= args.lr * vW2
            b2 -= args.lr * vb2
            if W1 is not None:
                vW1 = args.momentum * vW1 + grad_W1
                vb1 = args.momentum * vb1 + grad_b1
                W1 -= args.lr * vW1
                b1 -= args.lr * vb1

        test_acc = evaluate(X_test, y_test, W1, b1, W2, b2)
        print(f"epoch {epoch:2d}  loss {total_loss / n:.3f}  "
              f"train_acc {correct / n:.3f}  test_acc {test_acc:.3f}  "
              f"({time.time() - t0:.1f}s)")

    out = {"W2": W2, "b2": b2, "features": np.array(",".join(categories))}
    if W1 is not None:
        out["W1"] = W1
        out["b1"] = b1
    if keep_idx is not None:
        out["keep_idx"] = keep_idx
    if components is not None:
        out["pca_mean"] = mean
        out["pca_components"] = components
    np.savez(args.model_file, **out)
    print(f"\nSaved model to {args.model_file}")


if __name__ == "__main__":
    main()
