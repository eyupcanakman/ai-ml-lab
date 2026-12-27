"""
CNN for CIFAR-10, built step by step. STEP 12: a third conv layer (no pool).

Architecture: image -> [conv -> BN -> ReLU -> pool] x2 -> conv -> BN -> ReLU -> flatten
-> dense head (W1 -> BN -> ReLU -> dropout -> W2).

conv3 has NO pool after it. Two pools already shrink 32x32 to 6x6; a third would crush
it to 2x2 (only 4 spatial cells). Instead conv3 widens the receptive field (10x10 ->
18x18, so a feature can finally see most of an object) while keeping a 4x4 grid. Pooling
and receptive field are separate knobs: a pool grows the field fast but halves the grid,
a conv grows it slowly but keeps resolution.

STEP 10 batched everything: every array carries a leading batch axis B, so a mini-batch
flows through as ONE array (one im2col unfold and one big matmul per conv layer instead
of a Python loop over images). Same math, ~2.3x faster.

STEP 11 adds batch norm between each linear step and its ReLU, to fix the optimization
stall (train stuck ~0.665 with the loss flat). BN renormalizes each feature using the
mini-batch's own mean/var, then rescales by a learned gamma/beta. Stable activation
ranges across depth mean a smoother loss surface, which allows a higher learning rate.
With BN on, the conv biases and b1 are dropped: BN subtracts the mean, so a bias would
cancel exactly and beta does that job instead. --batchnorm 0 restores the old net.

A directional gradient self-test verifies the whole chain each run.

Run:  python train_cnn.py --filters 16 --filters2 32 --hidden 100 --epochs 25 --lr 0.1
"""

import argparse
import time
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

CIFAR_DIR = Path("cifar10_images")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def load_image_grid(path):
    """PNG -> (32, 32, 3) float grid in 0..1. Kept as a grid, not flattened."""
    img = Image.open(path).convert("RGB").resize((32, 32))
    return np.frombuffer(img.tobytes(), np.uint8).astype(np.float32).reshape(32, 32, 3) / 255.0


def relu(x):
    return np.maximum(0.0, x)


def augment(images, rng, max_shift=4):
    """Random horizontal flip + random shift, a fresh choice per image, per epoch.
    TRAINING ONLY: never touch the test set, and never at inference.

    This does not add information, it encodes an INVARIANCE: a mirrored horse is still
    a horse, and a horse 3px to the left is still a horse. The net cannot know that from
    5000 fixed horses, so we tell it by never showing the same image twice.

    A transform is valid only if it preserves the LABEL. Horizontal flip is safe here;
    vertical flip is not (upside-down cars are not a thing, photos have gravity). This is
    domain knowledge, not a general recipe: on MNIST digits a horizontal flip would be
    WRONG, because a mirrored 2 is not a 2.
    images (B,32,32,3) -> (B,32,32,3)"""
    B, H, W, _ = images.shape
    flip = rng.random_sample(B) < 0.5                      # an independent coin per image
    out = np.where(flip[:, None, None, None], images[:, :, ::-1, :], images)
    if max_shift > 0:
        s = max_shift
        # pad by reflection, then crop a HxW window at a random offset = a random shift.
        # reflect, not zeros, so we do not invent black bars the net could key on.
        padded = np.pad(out, ((0, 0), (s, s), (s, s), (0, 0)), mode="reflect")
        dy = rng.randint(0, 2 * s + 1, size=B)             # a different offset per image
        dx = rng.randint(0, 2 * s + 1, size=B)
        rows = dy[:, None] + np.arange(H)                  # (B, H) which padded rows to take
        cols = dx[:, None] + np.arange(W)                  # (B, W)
        out = padded[np.arange(B)[:, None, None],          # gather all B crops at once
                     rows[:, :, None],
                     cols[:, None, :], :]
    return np.ascontiguousarray(out, dtype=np.float32)


def conv_forward(image, filters, bias):
    """One conv layer, forward only, the literal sliding-window version.

    image   : (H, W, C_in)          one image as a grid
    filters : (K, f, f, C_in)       K little cubes of weights
    bias    : (K,)                  one bias per filter
    returns : (H-f+1, W-f+1, K)     K feature maps (no padding, step 1)
    """
    H, W, C = image.shape
    K, f, _, _ = filters.shape
    out_h, out_w = H - f + 1, W - f + 1
    out = np.zeros((out_h, out_w, K), dtype=np.float32)

    for i in range(out_h):                       # slide down
        for j in range(out_w):                   # slide right
            patch = image[i:i + f, j:j + f, :]   # the (f, f, C) window under the filter
            for k in range(K):                   # each filter -> one output channel
                out[i, j, k] = np.sum(patch * filters[k]) + bias[k]
    return out


def im2col(images, f):
    """Unfold every f x f x C patch of every image into one row.
    images (B,H,W,C) -> (B, out_h*out_w, f*f*C). Shared by forward and backward."""
    B, H, W, C = images.shape
    out_h, out_w = H - f + 1, W - f + 1
    windows = sliding_window_view(images, (f, f, C), axis=(1, 2, 3))   # (B,out_h,out_w,1,f,f,C)
    return windows.reshape(B, out_h * out_w, f * f * C)


def conv_forward_fast(images, filters, bias, return_patches=False):
    """Same result as conv_forward, but batched and via im2col: unfold every patch
    of every image into one row, then ONE matmul against the flattened filters.
    This is the fast version we train with.

    The patches are reshaped to a single 2D matrix (B*out_h*out_w, f*f*C) so the matmul
    is ONE large GEMM, not B smaller ones. BLAS is tuned for one big contiguous problem
    and runs it ~20% faster than the batched 3D form. (conv_backward already does this.)

    return_patches=True also hands back the unfolded patches so the backward pass can
    REUSE them instead of unfolding the same input a second time (save-for-backward).
    images (B,H,W,C); filters (K,f,f,C); bias (K,) -> (B, H-f+1, W-f+1, K)."""
    B, H, W, C = images.shape
    K, f, _, _ = filters.shape
    out_h, out_w = H - f + 1, W - f + 1
    patches = im2col(images, f).reshape(B * out_h * out_w, f * f * C)   # 2D: one big GEMM
    flat_filters = filters.reshape(K, f * f * C)          # (K, f*f*C)
    out = patches @ flat_filters.T + bias                 # (B*out_h*out_w, K)
    out = out.reshape(B, out_h, out_w, K)
    return (out, patches) if return_patches else out


def conv_backward(d_out, images, filters, patches=None):
    """Gradient of the conv w.r.t. its filters and bias, batched, via the same
    im2col unfolding as the forward. A filter is shared across every position AND
    every image, so its gradient is one sum over all of them: collapse batch and
    position into a single axis and the rule stays plain outer(blame, input).

    patches: the unfolded input, if the forward pass already computed it. Reusing it
    skips a second im2col of the same data (save-for-backward). When None we unfold here.
    d_out (B,out_h,out_w,K); images (B,H,W,C); filters (K,f,f,C)
    -> grad_filters (K,f,f,C), grad_bias (K,)."""
    K, f, _, C = filters.shape
    if patches is None:
        patches = im2col(images, f).reshape(-1, f * f * C)   # (B*out_h*out_w, f*f*C)
    d_flat = d_out.reshape(-1, K)                        # (B*out_h*out_w, K)
    grad_filters = (d_flat.T @ patches).reshape(K, f, f, C)   # same "outer(blame, input)" rule
    grad_bias = d_flat.sum(axis=0)
    return grad_filters.astype(np.float32), grad_bias.astype(np.float32)


def conv_backward_input(d_out, input_shape, filters):
    """Blame passed back to the conv's INPUT (needed only when another layer sits
    below it). This is col2im: turn d_out into per-patch gradients, then scatter-add
    them onto the overlapping input positions (each pixel feeds several patches).
    d_out (B,out_h,out_w,K); input_shape (B,H,W,C); filters (K,f,f,C) -> (B,H,W,C)."""
    B, H, W, C = input_shape
    K, f, _, _ = filters.shape
    out_h, out_w = H - f + 1, W - f + 1
    flat_filters = filters.reshape(K, f * f * C)
    d_patches = (d_out.reshape(-1, K) @ flat_filters).reshape(B, out_h, out_w, f, f, C)
    d_input = np.zeros((B, H, W, C), dtype=np.float32)
    for di in range(f):                     # loop over the f*f filter offsets (just 9 for 3x3)
        for dj in range(f):
            d_input[:, di:di + out_h, dj:dj + out_w, :] += d_patches[:, :, :, di, dj, :]
    return d_input


def max_pool(maps, size=2):
    """2x2 max-pool, stride 2, batched and vectorized (no Python loop): reshape
    into blocks and take the max over each block's two spatial axes.
    maps (B, H, W, K) -> (B, H//size, W//size, K)."""
    B, H, W, K = maps.shape
    oh, ow = H // size, W // size
    blocks = maps[:, :oh * size, :ow * size].reshape(B, oh, size, ow, size, K)
    return blocks.max(axis=(2, 4))


def max_pool_backward(d_pooled, maps, size=2):
    """Backward of max_pool, batched and vectorized. Routes each output's gradient
    to the winning position of its block (exact ties split evenly).
    d_pooled (B, oh, ow, K); maps (B, H, W, K) the pre-pool input -> (B, H, W, K)."""
    B, H, W, K = maps.shape
    oh, ow = H // size, W // size
    blocks = maps[:, :oh * size, :ow * size].reshape(B, oh, size, ow, size, K)
    mx = blocks.max(axis=(2, 4), keepdims=True)              # each block's max
    mask = (blocks == mx).astype(maps.dtype)                 # 1 at the winner(s)
    mask /= mask.sum(axis=(2, 4), keepdims=True)             # split exact ties evenly
    grad = mask * d_pooled.reshape(B, oh, 1, ow, 1, K)       # incoming grad -> winners only
    d_maps = np.zeros((B, H, W, K), dtype=maps.dtype)
    d_maps[:, :oh * size, :ow * size] = grad.reshape(B, oh * size, ow * size, K)
    return d_maps


def bn_forward(x, gamma, beta, running, training, momentum=0.9, eps=1e-5):
    """Batch normalization. Normalizes each FEATURE to mean 0 / variance 1 using the
    statistics of the current mini-batch, then rescales with learned gamma (scale)
    and beta (shift).

    "Feature" = the last axis, so this handles both shapes with one rule:
      dense x (B, H)        -> average over axis 0        -> H means
      conv  x (B, Hh, W, K) -> average over axes 0,1,2    -> K means (a filter is
                               shared across positions, so its whole map is ONE feature)

    training=True  uses the batch's own mean/var, and updates the running estimates.
    training=False uses the running estimates, so a single test image is judged on its
    own merits instead of on whatever else happens to be in its batch.
    eps guards against dividing by zero for a feature that never varies."""
    axes = tuple(range(x.ndim - 1))              # every axis except the feature axis
    if training:
        mean = x.mean(axis=axes)
        var = x.var(axis=axes)
        # running average, kept for test time. This momentum is unrelated to SGD momentum.
        running["mean"] = momentum * running["mean"] + (1.0 - momentum) * mean
        running["var"] = momentum * running["var"] + (1.0 - momentum) * var
    else:
        mean, var = running["mean"], running["var"]
    std = np.sqrt(var + eps)
    xhat = (x - mean) / std                      # the normalized value, "x-hat"
    out = gamma * xhat + beta
    return out, (xhat, std, gamma, axes)


def bn_backward(d_out, cache):
    """Backward of bn_forward -> (grad w.r.t. the BN input, grad_gamma, grad_beta).

    gamma and beta follow the usual rules: out = gamma*xhat + beta, so gamma's blame is
    d_out*xhat and beta's blame is d_out, each summed over every position that shared them.

    The input gradient is the subtle part. mean and var are THEMSELVES functions of x, so
    nudging one x moves the mean and the variance, which moves every other normalized
    value in the batch. The three terms below are exactly that: the direct effect, minus
    the effect routed through the mean, minus the effect routed through the variance."""
    xhat, std, gamma, axes = cache
    d_gamma = (d_out * xhat).sum(axis=axes)
    d_beta = d_out.sum(axis=axes)
    d_xhat = d_out * gamma
    d_x = (d_xhat
           - d_xhat.mean(axis=axes)                       # via the mean
           - xhat * (d_xhat * xhat).mean(axis=axes)       # via the variance
           ) / std
    return d_x, d_gamma.astype(np.float32), d_beta.astype(np.float32)


def lr_at(base_lr, epoch, total, schedule):
    """The learning rate for this epoch (1-based).

    Cosine decay eases smoothly from base_lr down to ~0 across the run: big steps early
    to cover ground and find the right valley, tiny steps late to settle INTO its floor
    instead of leaping across it. A constant lr never stops overshooting near the bottom,
    which is what shows up as test accuracy bouncing between adjacent epochs.

    Note this is tied to `total`: the schedule ends when the run does, so changing
    --epochs reshapes the whole curve rather than just extending it."""
    if schedule == "none":
        return base_lr
    return base_lr * 0.5 * (1.0 + np.cos(np.pi * (epoch - 1) / total))


def init_running(sizes):
    """Running mean/var per BN layer, used at test time. Starts at the identity
    transform (mean 0, var 1) and gets refined by every training batch."""
    return {k: {"mean": np.zeros(n, np.float32), "var": np.ones(n, np.float32)}
            for k, n in sizes.items()}


def softmax(scores):
    """Row-wise softmax: scores (B, 10) -> probabilities (B, 10), each row sums to 1.
    keepdims keeps the (B,1) shape so it broadcasts back across the 10 columns."""
    scores = scores - scores.max(axis=1, keepdims=True)
    exps = np.exp(scores)
    return exps / exps.sum(axis=1, keepdims=True)


def forward_features(image, filters, bias):
    """image -> conv (fast) -> ReLU -> 2x2 pool -> flatten -> one 1D vector."""
    return max_pool(relu(conv_forward_fast(image, filters, bias)), 2).reshape(-1)


def dense_forward(vec, W1, b1, W2, b2):
    """the dense head: vector -> W1 -> ReLU -> W2 -> 10 scores."""
    h = relu(vec @ W1.T + b1)
    return h @ W2.T + b2


def net_forward(images, p, dropout=0.0, rng=None, run=None, training=False):
    """Full CNN forward for a BATCH of images, THREE conv layers. Returns scores and a
    cache of every intermediate the backward pass needs. dropout (training only) zeros
    dense-hidden units; inference passes dropout=0.0.

    conv1 -> pool -> conv2 -> pool -> conv3 -> flatten -> dense. The third conv has NO
    pool after it: pooling grows the receptive field fast but destroys resolution, and
    two pools already shrink 32x32 down to 6x6. conv3 widens the view (10x10 -> 18x18)
    while KEEPING the grid at 4x4, instead of a third pool crushing it to 2x2.

    Batch norm sits between each linear step and its ReLU (conv -> BN -> ReLU). When BN
    is on, the conv biases and b1 are gone: BN subtracts the mean, which would cancel any
    bias exactly, so beta does that job. BN keys are sequential: conv1=1, conv2=2,
    conv3=3, dense=4. z = the value entering a ReLU.
    images (B,32,32,3) -> scores (B,10)."""
    use_bn = "gamma1" in p
    bnc = {}

    z1, pt1 = conv_forward_fast(images, p["filters1"], 0.0 if use_bn else p["cbias1"], True)
    if use_bn:
        z1, bnc["1"] = bn_forward(z1, p["gamma1"], p["beta1"], run["1"], training)
    r1 = relu(z1)
    p1 = max_pool(r1, 2)                                        # pool1  (B,15,15,K1)

    z2, pt2 = conv_forward_fast(p1, p["filters2"], 0.0 if use_bn else p["cbias2"], True)
    if use_bn:
        z2, bnc["2"] = bn_forward(z2, p["gamma2"], p["beta2"], run["2"], training)
    r2 = relu(z2)
    p2 = max_pool(r2, 2)                                        # pool2  (B,6,6,K2)

    z3, pt3 = conv_forward_fast(p2, p["filters3"], 0.0 if use_bn else p["cbias3"], True)  # conv3, NO pool
    if use_bn:
        z3, bnc["3"] = bn_forward(z3, p["gamma3"], p["beta3"], run["3"], training)
    r3 = relu(z3)                                              # (B,4,4,K3)

    vec = r3.reshape(len(images), -1)                          # flatten 4x4xK3, keep batch axis
    z4 = vec @ p["W1"].T + (0.0 if use_bn else p["b1"])        # (B, H)
    if use_bn:
        z4, bnc["4"] = bn_forward(z4, p["gamma4"], p["beta4"], run["4"], training)
    h = relu(z4)
    if dropout > 0.0:                                          # inverted dropout on the hidden layer
        keep = 1.0 - dropout
        r = rng if rng is not None else np.random
        mask = (r.random_sample(h.shape) < keep).astype(np.float32) / keep
        h = h * mask                                           # a fresh mask per image
    else:
        mask = None
    scores = h @ p["W2"].T + p["b2"]                           # (B, 10)
    cache = (images, z1, r1, p1, z2, r2, p2, z3, r3, vec, z4, h, mask, bnc, pt1, pt2, pt3)
    return scores, cache


def net_backward(cache, d_scores, p):
    """Full CNN backward through THREE conv layers, batched. Every weight is shared
    across the batch, so each weight gradient is a SUM over images: that sum is
    exactly what the matmuls below do along the batch axis (d_scores already carries
    the /B, so the result is the batch average). Returns a dict of gradients.
    Each BN sits just under its ReLU, so the chain per block is: (pool backward ->) ReLU
    gate -> BN backward -> conv backward. conv3 has no pool, so its chain skips that step.
    d_scores (B,10) -> one gradient per param in p."""
    images, z1, r1, p1, z2, r2, p2, z3, r3, vec, z4, h, mask, bnc, pt1, pt2, pt3 = cache
    use_bn = "gamma1" in p
    g = {}
    # ---- dense head ----
    g["W2"] = d_scores.T @ h                        # sums outer(blame, input) over the batch
    g["b2"] = d_scores.sum(axis=0)                  # bias grad = blame, summed over images
    d_h = d_scores @ p["W2"]                        # (B,10) @ (10,H) -> (B,H)
    if mask is not None:
        d_h = d_h * mask                            # dropout backward
    d_z4 = d_h * (z4 > 0)                            # hidden ReLU gate
    if use_bn:                                      # BN4 backward: blame at the dense pre-activation
        d_z4, g["gamma4"], g["beta4"] = bn_backward(d_z4, bnc["4"])
    else:
        g["b1"] = d_z4.sum(axis=0)
    g["W1"] = d_z4.T @ vec
    d_vec = d_z4 @ p["W1"]                          # (B,H) @ (H,flat) -> (B,flat)
    # ---- conv block 3 (no pool) ----
    d_r3 = d_vec.reshape(r3.shape)                  # flatten backward -> (B,4,4,K3)
    d_z3 = d_r3 * (z3 > 0)                           # conv3 ReLU gate (no pool step above it)
    if use_bn:
        d_z3, g["gamma3"], g["beta3"] = bn_backward(d_z3, bnc["3"])
    gf3, gb3 = conv_backward(d_z3, p2, p["filters3"], pt3)               # grad for conv3's filters (reuse patches)
    g["filters3"] = gf3
    if not use_bn:
        g["cbias3"] = gb3
    d_p2 = conv_backward_input(d_z3, p2.shape, p["filters3"])            # blame down to pool2
    # ---- conv block 2 ----
    d_r2 = max_pool_backward(d_p2, r2, 2)           # pool2 backward
    d_z2 = d_r2 * (z2 > 0)                           # conv2 ReLU gate
    if use_bn:
        d_z2, g["gamma2"], g["beta2"] = bn_backward(d_z2, bnc["2"])
    gf2, gb2 = conv_backward(d_z2, p1, p["filters2"], pt2)               # grad for conv2's filters (reuse patches)
    g["filters2"] = gf2
    if not use_bn:
        g["cbias2"] = gb2                           # with BN this bias does not exist
    d_p1 = conv_backward_input(d_z2, p1.shape, p["filters2"])            # blame down to pool1
    # ---- conv block 1 ----
    d_r1 = max_pool_backward(d_p1, r1, 2)           # pool1 backward
    d_z1 = d_r1 * (z1 > 0)                           # conv1 ReLU gate
    if use_bn:
        d_z1, g["gamma1"], g["beta1"] = bn_backward(d_z1, bnc["1"])
    gf1, gb1 = conv_backward(d_z1, images, p["filters1"], pt1)  # conv1 first, no input grad (reuse patches)
    g["filters1"] = gf1
    if not use_bn:
        g["cbias1"] = gb1
    return g


def loss_and_dscores(scores, labels):
    """Mean cross-entropy over the batch, and the blame at the scores (probs - onehot).
    The /B makes the returned gradient the batch AVERAGE, which is what the old loop
    did by hand with `gsum[name] / len(idx)`.
    scores (B,10); labels (B,) -> loss (float), d_scores (B,10)."""
    B = len(labels)
    rows = np.arange(B)
    probs = softmax(scores)
    loss = -np.log(probs[rows, labels] + 1e-9).mean()
    d = probs.copy()
    d[rows, labels] -= 1.0                       # subtract the onehot: only the true class
    return float(loss), d / B


def load_split(split, per_class):
    """Load images as grids: X (N, 32, 32, 3), y (N,)."""
    xs, ys = [], []
    for ci, name in enumerate(CLASSES):
        for path in sorted((CIFAR_DIR / split / name).glob("*.png"))[:per_class]:
            xs.append(load_image_grid(path))
            ys.append(ci)
    return np.stack(xs), np.array(ys, dtype=np.int64)


def accuracy(X, y, p, run=None, chunk=250):
    """Batched inference. Chunked so the im2col patches never blow up memory.
    training=False, so BN uses its running stats and dropout is off."""
    correct = 0
    for s in range(0, len(y), chunk):
        scores, _ = net_forward(X[s:s + chunk], p, run=run)
        correct += int((scores.argmax(axis=1) == y[s:s + chunk]).sum())
    return correct / len(y)


def selftest(use_bn=True):
    """Directional gradient check on a tiny random net. Returns the worst relative
    error, which guards the vectorized pool and BN against silent mistakes.
    Runs with training=True so BN uses batch stats, which is the path that has
    gradients. The running stats are dummies here; the check never reads them.

    Deliberately float64, unlike training. A finite difference asks how much the loss
    moves when a weight is nudged, and in float32 that difference is so close to the
    resolution of the number format that the noise swamps the answer (errors of 1e-2
    that move around with eps and prove nothing). float64 has room to measure it, so
    real errors land near 1e-7 and the threshold can be tight enough to catch bugs."""
    rng = np.random.RandomState(3)
    imgs = rng.randn(4, 24, 24, 3)                        # a batch; 24x24 survives 3 convs + 2 pools
    labels = np.array([3, 7, 1, 8])
    K1, K2, K3, Hh = 3, 4, 5, 8
    p = {"filters1": rng.randn(K1, 3, 3, 3) * 0.2,
         "filters2": rng.randn(K2, 3, 3, K1) * 0.2,
         "filters3": rng.randn(K3, 3, 3, K2) * 0.2}
    p1 = max_pool(relu(conv_forward_fast(imgs, p["filters1"], 0.0)), 2)
    p2 = max_pool(relu(conv_forward_fast(p1, p["filters2"], 0.0)), 2)
    r3 = relu(conv_forward_fast(p2, p["filters3"], 0.0))  # conv3, no pool
    flat = int(np.prod(r3.shape[1:]))                     # per-image size, batch axis excluded
    p["W1"] = rng.randn(Hh, flat) * np.sqrt(2.0 / flat)
    p["W2"] = rng.randn(10, Hh) * np.sqrt(2.0 / Hh)
    p["b2"] = np.zeros(10)
    sizes = (("1", K1), ("2", K2), ("3", K3), ("4", Hh))  # conv1,conv2,conv3,dense
    if use_bn:                                            # gamma/beta replace the biases
        for k, n in sizes:                               # off their defaults, so a wrong
            p["gamma" + k] = 1.0 + rng.randn(n) * 0.1     # gradient cannot hide at gamma=1
            p["beta" + k] = rng.randn(n) * 0.1
        run = {k: {"mean": np.zeros(n), "var": np.ones(n)} for k, n in sizes}
    else:                                                 # no BN -> ordinary biases
        p["cbias1"], p["cbias2"], p["cbias3"] = np.zeros(K1), np.zeros(K2), np.zeros(K3)
        p["b1"] = np.zeros(Hh)
        run = None
    fwd = lambda pp: net_forward(imgs, pp, run=run, training=True)
    scores, cache = fwd(p)
    _, d_scores = loss_and_dscores(scores, labels)
    grads = net_backward(cache, d_scores, p)
    full_loss = lambda pp: loss_and_dscores(fwd(pp)[0], labels)[0]
    eps, worst = 1e-6, 0.0
    for name in p:
        direction = rng.randn(*p[name].shape)
        pp = {k: (val.copy() if k == name else val) for k, val in p.items()}
        pp[name] += eps * direction; hi = full_loss(pp)
        pp[name] -= 2 * eps * direction; lo = full_loss(pp)
        num = (hi - lo) / (2 * eps)                       # measured: how the loss moved
        ana = float(np.sum(grads[name] * direction))      # predicted: from our formulas
        worst = max(worst, abs(num - ana) / (abs(num) + abs(ana) + 1e-12))
    return worst


def main():
    ap = argparse.ArgumentParser(description="Train a from-scratch CNN on CIFAR-10.")
    ap.add_argument("--filters", type=int, default=16, help="conv1 filters")
    ap.add_argument("--filters2", type=int, default=32, help="conv2 filters")
    ap.add_argument("--filters3", type=int, default=64, help="conv3 filters (no pool after)")
    ap.add_argument("--hidden", type=int, default=100, help="dense hidden units")
    ap.add_argument("--train-per-class", type=int, default=500)
    ap.add_argument("--test-per-class", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.03, help="peak lr, at epoch 1")
    ap.add_argument("--lr-schedule", choices=["cosine", "none"], default="cosine",
                    help="cosine (default) decays lr to ~0 by the last epoch; none = constant")
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--dropout", type=float, default=0.1,
                    help="fraction of dense-hidden units to drop each batch (0 = off)")
    ap.add_argument("--batchnorm", type=int, default=1, help="1 = on (default), 0 = off")
    ap.add_argument("--augment", type=int, default=1,
                    help="1 = random flip + shift on the training batches (default), 0 = off")
    ap.add_argument("--shift", type=int, default=4, help="max augmentation shift in pixels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-file", default="cnn_model.npz")
    args = ap.parse_args()
    rng = np.random.RandomState(args.seed)
    use_bn = bool(args.batchnorm)

    worst = selftest(use_bn)                             # float64, so 1e-4 is a real threshold
    print(f"gradient self-test: worst rel_err {worst:.1e}  "
          f"({'OK' if worst < 1e-4 else 'WARNING, check the math'})\n")

    print("Loading data as grids...")
    Xtr, ytr = load_split("train", args.train_per_class)
    Xte, yte = load_split("test", args.test_per_class)
    print(f"  {len(ytr)} train, {len(yte)} test images "
          f"({Xtr.shape[1]}x{Xtr.shape[2]}x{Xtr.shape[3]})")

    f, K1, K2, K3, Hh = 3, args.filters, args.filters2, args.filters3, args.hidden
    p = {"filters1": (rng.randn(K1, f, f, 3) * np.sqrt(2.0 / (f * f * 3))).astype(np.float32),
         "filters2": (rng.randn(K2, f, f, K1) * np.sqrt(2.0 / (f * f * K1))).astype(np.float32),
         "filters3": (rng.randn(K3, f, f, K2) * np.sqrt(2.0 / (f * f * K2))).astype(np.float32)}
    p1 = max_pool(relu(conv_forward_fast(Xtr[:1], p["filters1"], 0.0)), 2)
    p2 = max_pool(relu(conv_forward_fast(p1, p["filters2"], 0.0)), 2)
    r3 = relu(conv_forward_fast(p2, p["filters3"], 0.0))   # conv3, no pool
    flat = int(np.prod(r3.shape[1:]))                # per-image size, batch axis excluded
    p["W1"] = (rng.randn(Hh, flat) * np.sqrt(2.0 / flat)).astype(np.float32)
    p["W2"] = (rng.randn(len(CLASSES), Hh) * np.sqrt(2.0 / Hh)).astype(np.float32)
    p["b2"] = np.zeros(len(CLASSES), np.float32)
    sizes = (("1", K1), ("2", K2), ("3", K3), ("4", Hh))   # conv1,conv2,conv3,dense
    if use_bn:                                       # gamma starts at 1 and beta at 0, so a
        for k, nf in sizes:                          # fresh BN starts as pure normalize
            p["gamma" + k] = np.ones(nf, np.float32)
            p["beta" + k] = np.zeros(nf, np.float32)
        run = init_running(dict(sizes))
    else:                                            # no BN -> the ordinary biases come back
        p["cbias1"] = np.zeros(K1, np.float32)
        p["cbias2"] = np.zeros(K2, np.float32)
        p["cbias3"] = np.zeros(K3, np.float32)
        p["b1"] = np.zeros(Hh, np.float32)
        run = None
    n_weights = sum(v.size for v in p.values())
    print(f"  CNN: conv{K1} -> pool -> conv{K2} -> pool -> conv{K3} -> flatten {flat} -> "
          f"{Hh} -> {len(CLASSES)}   {n_weights} weights   dropout={args.dropout}   "
          f"batchnorm={'on' if use_bn else 'off'}   "
          f"augment={f'flip+shift{args.shift}' if args.augment else 'off'}\n")

    vel = {name: np.zeros_like(v) for name, v in p.items()}
    n = len(ytr)
    # A fixed slice of the TRAINING set, scored exactly like the test set (dropout off,
    # BN on running stats, no augmentation). The train_acc from inside the loop is not
    # comparable to test_acc: it is measured with dropout ON, so it understates the fit
    # and the train/test gap it implies is a lie. The gap is the instrument we steer by.
    probe = rng.choice(n, size=min(2000, n), replace=False)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr = lr_at(args.lr, epoch, args.epochs, args.lr_schedule)
        order = rng.permutation(n)
        loss_sum = 0.0
        for start in range(0, n, args.batch_size):
            idx = order[start:start + args.batch_size]
            Xb, yb = Xtr[idx], ytr[idx]                 # the whole batch, one array
            if args.augment:
                Xb = augment(Xb, rng, args.shift)       # fresh flip/shift every epoch
            scores, cache = net_forward(Xb, p, args.dropout, rng,      # ONE forward
                                        run=run, training=True)
            loss, d_scores = loss_and_dscores(scores, yb)
            loss_sum += loss * len(idx)                 # loss is the batch mean, undo it to sum
            g = net_backward(cache, d_scores, p)        # ONE backward, already batch-averaged
            for name in p:                              # momentum update
                vel[name] = args.momentum * vel[name] + g[name]
                p[name] -= lr * vel[name]               # lr decays across the run
        tr = accuracy(Xtr[probe], ytr[probe], p, run)   # honest, comparable to test
        te = accuracy(Xte, yte, p, run)
        print(f"epoch {epoch:2d}  lr {lr:.4f}  loss {loss_sum / n:.3f}  train {tr:.3f}  "
              f"test {te:.3f}  gap {tr - te:+.3f}  ({time.time() - t0:.1f}s)")

    save = dict(p)
    if use_bn:                                          # inference needs the running stats too
        for k, d in run.items():
            save[f"run{k}_mean"], save[f"run{k}_var"] = d["mean"], d["var"]
    np.savez(args.model_file, **save)
    print(f"\nSaved model to {args.model_file}")


if __name__ == "__main__":
    main()
