"""
A real ResNet for CIFAR-10. STEP 14.

"ResNet" = Residual Network. It is a CNN, plus ONE addition per block:

    out = F(x) + x          instead of         out = F(x)

That single "+ x" is the skip (or shortcut) connection. Two things it buys:
  1. "Do nothing" becomes easy. To pass its input through untouched a block only needs
     F(x) = 0 (push weights to zero), instead of learning an exact identity mapping.
     So adding layers can no longer make training WORSE.
  2. Blame gets a highway. d_out/d_x = dF/dx + 1, and that +1 carries the gradient back
     undiminished no matter how deep the stack is.

Structure (the standard CIFAR ResNet shape, not the ImageNet one):

    stem      conv3x3 -> BN -> ReLU                   32x32
    stage 1   N basic blocks,  W channels             32x32
    stage 2   N basic blocks, 2W channels, stride 2   16x16
    stage 3   N basic blocks, 4W channels, stride 2    8x8
    head      global average pool -> linear -> 10

Depth = 6N + 2 conv layers.  --blocks 3 gives ResNet-20, --blocks 9 gives ResNet-56.

What differs from train_torch.py, and why (each is standard for ResNets):
  * padding=1 on every 3x3 conv, so the grid size is PRESERVED (32->32, not 32->30).
    Depth this large would otherwise shrink the image away to nothing.
  * stride-2 convs instead of max-pool for downsampling. The conv learns HOW to
    downsample; a pool always just takes the max.
  * global average pooling instead of flatten -> big dense layer. Averaging each
    channel's whole map to one number removes ~500k dense weights and overfits far less.
  * dropout defaults OFF. BN + weight decay + augmentation already regularize these nets,
    and ResNet papers do not use dropout.

Run:  python train_resnet.py --device mps --blocks 3 --epochs 60 --lr 0.4
"""

import argparse
import copy
import math
import os
import pickle
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

CIFAR_DIR = Path("cifar10_images")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def load_split(split, per_class):
    """PNGs -> X (N,3,32,32) float in 0..1, y (N,). NCHW for PyTorch.

    Decoding 60k PNGs costs ~9s per process, which is a fifth of a whole training run and
    was silently inflating every wall-clock number. The decoded tensors are cached to disk
    on first use and reloaded in ~0.1s after that. Delete cache_*.pt to rebuild.
    """
    cache = CIFAR_DIR / f"cache_{split}_{per_class}.pt"
    if cache.exists():
        d = torch.load(cache)                      # stored as uint8: 4x smaller on disk,
        return d["X"].float().div_(255.0), d["y"]  # and the divide costs ~0.05s
    xs, ys = [], []
    for ci, name in enumerate(CLASSES):
        for path in sorted((CIFAR_DIR / split / name).glob("*.png"))[:per_class]:
            img = Image.open(path).convert("RGB").resize((32, 32))
            xs.append(np.frombuffer(img.tobytes(), np.uint8).reshape(32, 32, 3))
            ys.append(ci)
    Xb = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous()   # uint8 NCHW
    y = torch.tensor(ys, dtype=torch.long)
    torch.save({"X": Xb, "y": y}, cache)
    return Xb.float().div_(255.0), y


def load_cifar100(split):
    """CIFAR-100: the same 60k 32x32 images as CIFAR-10, cut into 100 classes instead.

    This is not more data, it is the SAME data split ten ways: 500 training images per
    class instead of 5000. So it isolates a different question from CINIC's -- not "does
    more evidence help" but "does this architecture have the capacity to separate ten
    times as many concepts from a tenth of the evidence each". Expect a large absolute
    drop; the useful comparison is against published CIFAR-100 numbers, not against our
    CIFAR-10 result.
    """
    root = Path("extra_data/cifar-100-python")
    if not root.exists():
        with tarfile.open("extra_data/cifar-100-python.tar.gz") as t:
            t.extractall("extra_data")
    with open(root / ("train" if split == "train" else "test"), "rb") as f:
        d = pickle.load(f, encoding="bytes")
    X = torch.from_numpy(d[b"data"].reshape(-1, 3, 32, 32))       # already NCHW uint8
    y = torch.tensor(d[b"fine_labels"], dtype=torch.long)
    return X.float().div_(255.0), y


def load_extra_test(spec, per_class=0):
    """A test set no tuning decision has ever touched. Same (X in 0..1, y) contract.

    Every accuracy in this project was read off the SAME 10k CIFAR-10 test set, and every
    config choice was made by looking at it, so that number is a selection-biased estimate
    of generalization rather than a clean one. "cifar10.1" is the standard control for
    exactly that: 2000 images Recht et al. collected from the same TinyImages pool by the
    same procedure and released after CIFAR-10 was saturated. Class order is identical.

    Anything else is read as a directory of <class>/*.png|jpg, which is the CINIC-10
    layout. per_class=0 means take everything.
    """
    if spec == "cifar10.1":
        Xb = torch.from_numpy(np.load("extra_data/cifar10.1_data.npy"))     # (N,32,32,3)
        y = torch.from_numpy(np.load("extra_data/cifar10.1_labels.npy")).long()
        return Xb.permute(0, 3, 1, 2).contiguous().float().div_(255.0), y
    root = Path(spec)
    cache = root.parent / f"cache_{root.name}_{per_class}.pt"
    if cache.exists():
        d = torch.load(cache)
        return d["X"].float().div_(255.0), d["y"]
    xs, ys = [], []
    for ci, name in enumerate(CLASSES):
        paths = sorted(p for e in ("*.png", "*.jpg") for p in (root / name).glob(e))
        for path in (paths[:per_class] if per_class else paths):
            img = Image.open(path).convert("RGB").resize((32, 32))
            xs.append(np.frombuffer(img.tobytes(), np.uint8).reshape(32, 32, 3))
            ys.append(ci)
    Xb = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(ys, dtype=torch.long)
    torch.save({"X": Xb, "y": y}, cache)
    return Xb.float().div_(255.0), y


def augment(x, gen, max_shift=4, cutout=0, rotate=0.0, alt_flip=None):
    """Random horizontal flip + rotation + random shift + optional cutout, per image.

    alt_flip, when given as (image_ids, epoch), replaces the per-image coin flip with a
    DETERMINISTIC alternating schedule. With a true coin flip, an image lands the same way
    two epochs running about half the time, and those repeats teach nothing new. Splitting
    the images by a hash and flipping the complementary half each epoch guarantees every
    image is seen both ways across any two consecutive epochs, so the same number of
    forward passes carries strictly more information.
    """
    B, C, H, W = x.shape
    if alt_flip is None:
        flip = torch.rand(B, device=x.device, generator=gen) < 0.5
    else:
        ids, epoch = alt_flip
        # Knuth multiplicative hash, then take a HIGH bit: the low bits of ids*odd keep the
        # parity of ids itself, which would just split the set into evens and odds.
        flip = (((ids * 2654435761) >> 16) % 2 == 0) ^ bool(epoch % 2)
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    if rotate > 0:
        # Tilt each image by its own random angle. This teaches ROTATION INVARIANCE, an
        # invariance flip and shift cannot express. Done with an affine grid: build a
        # rotation matrix per image, then resample. Corners are filled by reflection so
        # the net never learns "black wedge = rotated".
        ang = (torch.rand(B, device=x.device, generator=gen) * 2 - 1) * (rotate * math.pi / 180)
        cos, sin = torch.cos(ang), torch.sin(ang)
        zero = torch.zeros_like(cos)
        theta = torch.stack([torch.stack([cos, -sin, zero], 1),
                             torch.stack([sin, cos, zero], 1)], 1)      # (B,2,3)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False, padding_mode="reflection")
    if max_shift > 0:
        s = max_shift
        padded = F.pad(x, (s, s, s, s), mode="reflect")
        dy = torch.randint(0, 2 * s + 1, (B,), device=x.device, generator=gen)
        dx = torch.randint(0, 2 * s + 1, (B,), device=x.device, generator=gen)
        ar = torch.arange(H, device=x.device)
        b_i = torch.arange(B, device=x.device)[:, None, None, None]
        c_i = torch.arange(C, device=x.device)[None, :, None, None]
        h_i = (dy[:, None] + ar)[:, None, :, None]
        w_i = (dx[:, None] + ar)[:, None, None, :]
        x = padded[b_i, c_i, h_i, w_i]
    if cutout > 0:
        # Erase one random square per image. The centre may sit near an edge, so the
        # box gets clipped, which is the standard behaviour (sometimes less is erased).
        # This stops the net identifying a class from ONE patch: with the dog's face
        # blanked it must also learn ears, legs and texture.
        half = cutout // 2
        cy = torch.randint(0, H, (B,), device=x.device, generator=gen)
        cx = torch.randint(0, W, (B,), device=x.device, generator=gen)
        rows = torch.arange(H, device=x.device)[None, :]
        cols = torch.arange(W, device=x.device)[None, :]
        in_r = (rows >= cy[:, None] - half) & (rows < cy[:, None] + half)   # (B,H)
        in_c = (cols >= cx[:, None] - half) & (cols < cx[:, None] + half)   # (B,W)
        x = x.masked_fill((in_r[:, None, :, None] & in_c[:, None, None, :]), 0.0)
    return x


# Op table for rand_augment. Order matters only in that the geometric family must stay
# contiguous at the end, because the whole family is folded into one affine matrix.
RA_OPS = ("identity", "autocontrast", "brightness", "color", "contrast", "sharpness",
          "posterize", "solarize", "rotate", "shear-x", "shear-y", "translate-x",
          "translate-y")
RA_IDX = {name: i for i, name in enumerate(RA_OPS)}


def rand_augment(x, gen, n_ops=1, magnitude=-1.0):
    """TrivialAugment / RandAugment on GPU: every image gets its own randomly chosen op.

    Why this and not another loss-side regulariser: at 500 images per class the net
    memorises the training set outright (train 0.99, test 0.72), so the binding constraint
    is EVIDENCE, not capacity or optimisation. Softening the loss cannot manufacture
    evidence -- which is exactly why mixup bought so little here, at any dose. These ops
    can, because each one emits a genuinely new labelled image.

    magnitude < 0 is TrivialAugment: strength drawn uniformly per image, no hyperparameter
    to tune. A value in 0..1 pins it, which is RandAugment with a fixed m.

    Two things are deliberate, both because this GPU is launch-bound rather than
    compute-bound (measured: ~23 GB/s of a 264 GB/s peak):

      no masks   Selecting each op's subset with .nonzero()/.any() would force a host sync
                 per op, 13 per step. Instead each photometric op runs on the WHOLE batch
                 and is chosen per image with torch.where -- more arithmetic, no stalls.
      one grid   All five geometric ops are special cases of one 2x3 affine, so they are
                 folded into a single matrix and cost ONE grid_sample between them rather
                 than five. Images that drew a photometric op get the identity matrix.

    Ops chain safely: an image is only ever modified by the op it drew, so every later op
    still sees that image's original pixels.
    """
    B = x.shape[0]
    dev = x.device
    lum = torch.tensor([0.299, 0.587, 0.114], device=dev)[:, None, None]
    for _ in range(max(1, n_ops)):
        pick = torch.randint(0, len(RA_OPS), (B,), device=dev, generator=gen)
        m = (torch.rand(B, device=dev, generator=gen) if magnitude < 0
             else torch.full((B,), float(magnitude), device=dev))
        one = torch.ones(B, device=dev)
        sgn = torch.where(torch.rand(B, device=dev, generator=gen) < 0.5, -one, one)
        m4 = m[:, None, None, None]

        def sel(name, out):
            return torch.where((pick == RA_IDX[name])[:, None, None, None], out, x)

        gray = (x * lum).sum(1, keepdim=True)
        lo, hi = x.amin((2, 3), keepdim=True), x.amax((2, 3), keepdim=True)
        x = sel("autocontrast", ((x - lo) / (hi - lo).clamp_min(1e-5)).clamp(0, 1))
        f = 1 + sgn[:, None, None, None] * m4 * 0.9      # PIL enhancer range, 0.1 .. 1.9
        x = sel("brightness", (x * f).clamp(0, 1))
        x = sel("color", (gray + (x - gray) * f).clamp(0, 1))
        mean = gray.mean((2, 3), keepdim=True)
        x = sel("contrast", (mean + (x - mean) * f).clamp(0, 1))
        blur = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3, 1)
        x = sel("sharpness", (blur + (x - blur) * f).clamp(0, 1))
        lv = torch.pow(2.0, 8 - (m4 * 4).floor()) - 1    # 8 bits down to 4
        x = sel("posterize", torch.round(x * lv) / lv)   # round, so 0 and 1 stay exact
        # strictly ">" like PIL: at m=0 the threshold is 1.0 and NOTHING inverts, whereas
        # "x < thresh" would flip every pure-white pixel at zero strength.
        x = sel("solarize", torch.where(x > 1 - m4, 1 - x, x))

        # One affine for the whole geometric family. Identity wherever a non-geometric op
        # was drawn, so those images pass through the resample unchanged.
        rot = pick == RA_IDX["rotate"]
        ang = sgn * m * (30 * math.pi / 180)
        cos = torch.where(rot, torch.cos(ang), one)
        sin = torch.where(rot, torch.sin(ang), torch.zeros_like(one))
        shear, trans = sgn * m * 0.3, sgn * m * 0.25
        sx = (pick == RA_IDX["shear-x"]) * shear
        sy = (pick == RA_IDX["shear-y"]) * shear
        tx = (pick == RA_IDX["translate-x"]) * trans
        ty = (pick == RA_IDX["translate-y"]) * trans
        theta = torch.stack([torch.stack([cos, -sin + sx, tx], 1),
                             torch.stack([sin + sy, cos, ty], 1)], 1)      # (B,2,3)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False, padding_mode="reflection")
    return x


@torch.no_grad()
def whiten_stem(model, X, samples=20000, gen=None):
    """Initialise the stem's 3x3 filters from the EIGENVECTORS of the training data's own
    patch covariance, then freeze them.

    A random first layer has to discover, by gradient descent, that images are made of
    edges and colour gradients. That answer is already sitting in the data: take every
    3x3x3 patch, compute the 27x27 covariance matrix, and its eigenvectors ARE the
    directions along which patches vary most. They come out looking like edge and colour-
    opponent detectors, which is what the layer would have learned anyway. Scaling each by
    1/sqrt(eigenvalue) also whitens the output, so every filter's response has unit
    variance and no direction dominates the next layer.

    Freezing costs nothing and saves a little: the stem is the FIRST layer, so with its
    weight frozen and the input needing no gradient, backward stops before it entirely and
    the conv weight-gradient at 32x32 is never computed.

    Each eigenvector is used TWICE, as +v and -v. Two reasons. A ReLU follows the stem, so
    a filter only passes the positive half of its own response and needs its negation to
    carry the other half. And the 3x3x3 patch covariance is nearly rank-12 in practice
    (measured on CIFAR-10: the top 12 of 27 directions hold 100% of the variance, and the
    last 7 eigenvalues come out NEGATIVE from floating-point error), so asking for 24
    distinct directions would fill half the stem with numerical noise amplified by
    1/sqrt(lambda) into norms of ~1e4. Twelve real directions, both signs, is the honest
    version of the same idea.

    Needs ceil(out_channels/2) <= 3*k*k directions to fill the layer.
    """
    conv = model.stem[0]
    k, cin = conv.kernel_size[0], conv.in_channels
    dim, half = cin * k * k, (conv.out_channels + 1) // 2
    if half > dim:
        return False
    idx = torch.randint(0, len(X), (min(samples, len(X)),), generator=gen)
    patches = F.unfold(X[idx].float(), k)                 # (N, 27, L)
    patches = patches.permute(0, 2, 1).reshape(-1, dim)   # every patch, as a 27-vector
    patches = patches - patches.mean(0, keepdim=True)
    cov = (patches.T @ patches) / (len(patches) - 1)
    val, vec = torch.linalg.eigh(cov)                     # ascending
    val, vec = val.flip(0)[:half], vec.flip(1)[:, :half]  # strongest directions first
    # Scale by 1/sqrt(eigenvalue) so every filter's response has unit variance. The floor is
    # relative to the leading eigenvalue, so a flat direction cannot blow the norm up.
    v = (vec / val.clamp_min(val[0] * 1e-4).sqrt()).T
    w = torch.cat([v, -v])[:conv.out_channels]
    conv.weight.copy_(w.reshape(-1, cin, k, k).to(conv.weight.dtype))
    conv.weight.requires_grad_(False)
    return True


def mix_batch(x, y, mode, alpha, rng):
    """Mixup / CutMix: combine each image with another image from the SAME batch, and
    combine their labels in the same proportion.

    lam comes from a Beta distribution: mostly near 0 or 1 (a light touch), occasionally
    near 0.5 (a true 50/50 blend). Returns the mixed images plus everything the loss
    needs to split the blame between the two labels.

    mixup : blend pixels        x = lam*x + (1-lam)*x_other
    cutmix: paste a patch       a box covering (1-lam) of the area is replaced

    The labels are NOT blended into a soft vector. Instead the LOSS is blended, which
    is mathematically the same for cross-entropy and needs no change to the label format.
    """
    lam = float(rng.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)     # who each image pairs with
    if mode == "mixup":
        x = lam * x + (1.0 - lam) * x[perm]
    else:                                                  # cutmix
        H, W = x.shape[2], x.shape[3]
        ratio = np.sqrt(1.0 - lam)                         # box side as a fraction
        bh, bw = int(H * ratio), int(W * ratio)
        cy, cx = rng.randint(H), rng.randint(W)
        y1, y2 = np.clip([cy - bh // 2, cy + bh // 2], 0, H)
        x1, x2 = np.clip([cx - bw // 2, cx + bw // 2], 0, W)
        x = x.clone()
        x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
        # the box got clipped at the edges, so recompute lam from the AREA actually used
        lam = 1.0 - ((y2 - y1) * (x2 - x1) / (H * W))
    return x, y, y[perm], lam


class MaskedConv2d(nn.Conv2d):
    """A 3x3 conv whose kernel is multiplied by a fixed 0/1 MASK, so only the chosen cells
    carry trainable weight; the zeroed cells contribute nothing and never learn. Edit MASK
    to change the shape. Default is a skewed 6-of-9 pattern."""
    MASK = [[1, 1, 0],
            [1, 1, 0],
            [0, 1, 1]]

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.register_buffer("mask", torch.tensor(self.MASK, dtype=torch.float32).view(1, 1, 3, 3))

    def forward(self, x):
        return self._conv_forward(x, self.weight * self.mask, self.bias)


class DeformConv2d(nn.Module):
    """From-scratch deformable conv v1 (3x3). A small conv predicts a (dy,dx) offset for each
    of the 9 kernel taps at every output pixel; we bilinearly sample the input at those shifted
    positions with grid_sample (so it runs on MPS). Offsets start at zero, so a fresh layer is
    exactly a normal conv and learns to bend its sampling grid from there. groups ignored."""

    MAX_OFF = 0.0        # >0 bounds offsets to +/- MAX_OFF pixels via tanh (set from argparse)

    def __init__(self, c_in, c_out, stride=1, groups=1):
        super().__init__()
        self.stride = stride
        self.weight = nn.Parameter(torch.empty(c_out, c_in, 3, 3))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")
        self.offset = nn.Conv2d(c_in, 2 * 9, 3, stride=stride, padding=1)   # 18 = (dy,dx) x 9 taps
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self, x):
        N, C, H, W = x.shape
        s = self.stride
        off = self.offset(x)                                    # (N,18,Ho,Wo)
        Ho, Wo = off.shape[-2], off.shape[-1]
        off = off.reshape(N, 9, 2, Ho, Wo)
        if self.MAX_OFF > 0:
            off = self.MAX_OFF * torch.tanh(off)     # cannot sample off the feature map
        dev = x.device
        iy = torch.arange(Ho, device=dev).view(1, 1, Ho, 1).float()
        ix = torch.arange(Wo, device=dev).view(1, 1, 1, Wo).float()
        ky = torch.arange(9, device=dev).div(3, rounding_mode="floor").float().view(1, 9, 1, 1)
        kx = torch.arange(9, device=dev).remainder(3).float().view(1, 9, 1, 1)
        y = iy * s - 1 + ky + off[:, :, 0]                      # input y for each tap (pad=1)
        xx = ix * s - 1 + kx + off[:, :, 1]
        gy = 2 * y / (H - 1) - 1                                 # normalise to [-1,1]
        gx = 2 * xx / (W - 1) - 1
        grid = torch.stack([gx, gy], -1).reshape(N, 9 * Ho, Wo, 2)
        samp = F.grid_sample(x, grid, align_corners=True, padding_mode="zeros")  # (N,C,9*Ho,Wo)
        O = self.weight.shape[0]
        samp = samp.reshape(N, C, 9, Ho, Wo).contiguous().reshape(N, C * 9, Ho * Wo)
        w = self.weight.reshape(O, C * 9)                       # taps + in-channels flattened
        out = torch.matmul(w.unsqueeze(0), samp)                # (1,O,C9) @ (N,C9,HoWo)
        return out.reshape(N, O, Ho, Wo)


def make_conv(kind, c_in, c_out, stride, groups, k=3):
    """The main conv inside a BasicBlock, in one of four flavours.

    k is the kernel size, normally 3. EVEN sizes (2, 4) work but need care: they have no
    centre tap, so 'keep the grid the same size' needs (k-1)/2 pixels of padding on one
    side and k/2 on the other. That asymmetry also means the output sits half a pixel off
    from the input, and stacking such layers makes the feature map drift, which is why odd
    kernels are the norm. On a bandwidth-bound net a larger k is partly discounted
    (measured: 4x4 costs 1.28x a 3x3 while doing 1.78x the multiplies) because the
    activation traffic is identical and only the weights grow.
    """
    if kind == "masked":
        return MaskedConv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False, groups=groups)
    if kind == "dilated":   # taps spread apart: same 9 weights see a 5x5 area. pad=2 keeps size
        return nn.Conv2d(c_in, c_out, 3, stride=stride, padding=2, dilation=2, bias=False, groups=groups)
    if kind == "deform":
        return DeformConv2d(c_in, c_out, stride, groups)
    if k % 2:
        return nn.Conv2d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False, groups=groups)
    return nn.Sequential(                       # even k: pad by hand, unevenly
        nn.ZeroPad2d(((k - 1) // 2, k // 2, (k - 1) // 2, k // 2)),
        nn.Conv2d(c_in, c_out, k, stride=stride, bias=False, groups=groups))


class SEDeep(nn.Module):
    """Squeeze-and-Excitation. Channel attention: look at the whole feature map, decide how
    much each channel matters FOR THIS IMAGE, and scale it.

        (C,H,W) --mean over H,W--> C summaries --C->h->C--> C gates in 0..1 --multiply-->

    The data itself never passes through the narrow middle; only its summary does, and what
    comes back out is one volume knob per channel. Unlike a conv weight (fixed after
    training) the gates are recomputed for every image, which is what makes this attention."""

    def __init__(self, c, r=16):
        super().__init__()
        h = max(4, c // r)                      # the bottleneck width
        self.fc1 = nn.Linear(c, h)
        self.fc2 = nn.Linear(h, c)

    def forward(self, x, ctx=None):
        s = x.mean(dim=(2, 3))                  # squeeze: (B,C,H,W) -> (B,C)
        g = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * g[:, :, None, None]          # scale


class SEEarly(nn.Module):
    """Same gating, but the gates are predicted from the STEM's summary instead of from this
    layer's own features. The stem knows only low-level global facts (average colour,
    brightness, edge density), never 'there is fur here'. Its output does not depend on the
    current feature map, so the gates could in principle be computed ahead of time.

    At width 16 gating a 64-channel stage this is exactly a 16 -> 4 -> 64 dense net."""

    def __init__(self, c_ctx, c, r=16):
        super().__init__()
        h = max(4, c // r)
        self.fc1 = nn.Linear(c_ctx, h)
        self.fc2 = nn.Linear(h, c)

    def forward(self, x, ctx):
        g = torch.sigmoid(self.fc2(F.relu(self.fc1(ctx))))
        return x * g[:, :, None, None]


class ContextNet(nn.Module):
    """A small SEPARATE network that reads the raw image and summarises it into c_ctx numbers.
    Those numbers gate every block in the main net, so this is a second network steering the
    first one (the FiLM / hypernetwork idea). It sees the image only, never the main net's
    features, so its output can be computed independently of everything downstream.

    One conv then a global average: it can pick up colour, brightness and coarse texture, but
    nothing semantic like 'there is fur here'."""

    def __init__(self, c_ctx):
        super().__init__()
        self.conv = nn.Conv2d(3, c_ctx, 3, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(c_ctx)

    def forward(self, img):
        return F.relu(self.bn(self.conv(img))).mean(dim=(2, 3))     # (B, c_ctx)


def make_se(kind, c_out, c_ctx):
    if kind == "deep":
        return SEDeep(c_out)
    if kind == "early":
        return SEEarly(c_ctx, c_out)
    return None


class BasicBlock(nn.Module):
    """The residual block. THE whole idea of ResNet is the one '+ identity' line below.

        x ─────────────────────────────┐  (the skip: x travels around the convs)
        │                              │
        conv3x3 -> BN -> ReLU          │
        │                              │
        conv3x3 -> BN                  │
        │                              │
        + ◄────────────────────────────┘
        │
        ReLU -> out

    The shapes on the two sides of the '+' must match. When this block changes the
    channel count or halves the grid (stride 2), the skip cannot be the raw x, so a
    1x1 conv reshapes it. That is called a PROJECTION SHORTCUT."""

    def __init__(self, c_in, c_out, stride=1, groups=1, conv="dense", se="off", c_ctx=0, k=3):
        super().__init__()
        # groups>1 = GROUPED CONV (ResNeXt "cardinality"): split channels into independent
        # lanes. `conv` picks the 3x3 flavour: dense / masked / dilated / deform. Only the
        # 3x3 convs change; the 1x1 shortcut below stays a plain dense conv.
        self.conv1 = make_conv(conv, c_in, c_out, stride, groups, k)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = make_conv(conv, c_out, c_out, 1, groups, k)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.se = make_se(se, c_out, c_ctx)     # None when se="off"
        # identity path: usable as-is only if shape is unchanged, else project it
        if stride != 1 or c_in != c_out:
            self.short = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                                       nn.BatchNorm2d(c_out))
        else:
            self.short = nn.Identity()          # literally passes x through

    def forward(self, x, ctx=None):
        identity = self.short(x)                # the value that skips the convs
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.se is not None:                 # recalibrate the branch before merging
            out = self.se(out, ctx)
        return F.relu(out + identity)           # <-- ResNet, in one operator


class ResNet(nn.Module):
    """stem -> 3 stages of BasicBlocks -> global average pool -> linear."""

    def __init__(self, blocks=3, width=32, dropout=0.0, groups=1, tie=0, conv="dense",
                 conv_stages="123", se="off", se_ctx=0, stem_stride=1, kernel="3",
                 stage_mult="1,2,4", n_classes=10):
        super().__init__()
        w = width
        self.se_mode = se
        # early gating needs a context vector. se_ctx=0 -> reuse the stem's own summary
        # (w numbers, free). se_ctx=N -> a separate ContextNet reads the image and makes N.
        self.ctxnet = ContextNet(se_ctx) if (se == "early" and se_ctx > 0) else None
        se_ctx = (se_ctx or w) if se == "early" else 0
        # conv_stages picks WHICH stages get the special conv; the rest stay dense. Deformable
        # nets normally apply it only to the last stage, where the grid is small (8x8) and the
        # features are semantic enough for "where should I look" to mean something.
        def kind(s):
            return conv if str(s) in conv_stages else "dense"
        # stem_stride=2 halves the grid immediately, so EVERY stage runs one size smaller
        # (32->16->8->4). Much cheaper, but the final grid is only 4x4.
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, stride=stem_stride, padding=1, bias=False),
                                  nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        # blocks may be one number (same for every stage) or three (one per stage). Stage 1
        # runs at full resolution and is the most expensive per block, so trimming it
        # specifically buys the most speed.
        b1, b2, b3 = (blocks, blocks, blocks) if isinstance(blocks, int) else blocks
        # kernel size per stage: one number for all three, or three comma-separated
        ks = [v for v in str(kernel).split(",")]
        k1, k2, k3 = (ks * 3)[:3]
        # Channel count per stage, as a multiple of --width. The default 1,2,4 is the
        # standard "double the channels when you halve the grid" rule. It is not sacred:
        # stage 3 runs on an 8x8 grid and moves a quarter of stage 1's activation bytes, so
        # capacity is far cheaper there, and that is also where it was measured to help.
        m1, m2, m3 = ([int(v) for v in str(stage_mult).split(",")] * 3)[:3]
        c1, c2, c3 = w * m1, w * m2, w * m3
        self.stage1 = self._stage(w, c1, b1, 1, groups, tie, kind(1), se, se_ctx, k1)    # 32x32
        self.stage2 = self._stage(c1, c2, b2, 2, groups, tie, kind(2), se, se_ctx, k2)   # 16x16
        self.stage3 = self._stage(c2, c3, b3, 2, groups, tie, kind(3), se, se_ctx, k3)   # 8x8
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(c3, n_classes)
        for name, m in self.named_modules():                       # He init
            if ".se." in name + ".":                               # SE keeps PyTorch's default
                continue                                           # init, so gates start ~0.5
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                nn.init.zeros_(m.bias)
        # Start every block as a pass-through: zeroing the LAST BN's gamma makes
        # F(x) = 0, so out = 0 + x = x exactly. A fresh deep net then behaves like a
        # shallow one and learns its corrections from there.
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.bn2.weight)
        # The He loop above just re-randomised each deform offset predictor; put it back to
        # zero so every deform layer STARTS as an ordinary conv (no bend) and learns from there.
        for m in self.modules():
            if isinstance(m, DeformConv2d):
                nn.init.zeros_(m.offset.weight)
                nn.init.zeros_(m.offset.bias)

    @staticmethod
    def _share_params(dst, src):
        """Point dst's parameters at src's tensor OBJECTS, so the two modules are backed by
        one set of weights. Walks nested names, so it also covers deform's offset predictor."""
        for name, p in src.named_parameters():
            owner, parts = dst, name.split(".")
            for q in parts[:-1]:
                owner = getattr(owner, q)
            setattr(owner, parts[-1], p)

    @classmethod
    def _stage(cls, c_in, c_out, n, stride, groups=1, tie=0, conv="dense", se="off", c_ctx=0, k=3):
        """n blocks; only the FIRST changes shape (stride / channel count).

        tie=1  blocks 2..n are literally ONE shared block reused. Everything is shared,
               including BatchNorm - which is the problem: activations compound with each
               reuse, so one BN calibration has to serve n different distributions.
        tie=2  blocks 2..n share only the CONV weights; each position keeps its own BN
               (gamma, beta and running stats), so each can calibrate to what it receives.
               Costs a few hundred extra params, ~1% of the saving.

        k is one kernel size for the whole stage, or a "3/3/5" spec giving one per block.
        Per-block is the cheap way to interpolate between two kernel sizes: unlike splitting
        a single layer's channels between 3x3 and 5x5, it adds no extra kernel launches."""
        ks = [int(v) for v in str(k).split("/")]
        ks = (ks * n)[:n] if len(ks) == 1 else ks + [ks[-1]] * (n - len(ks))
        k = ks[0]
        layers = [BasicBlock(c_in, c_out, stride, groups, conv, se, c_ctx, ks[0])]
        if tie == 1 and n > 1:
            shared = BasicBlock(c_out, c_out, 1, groups, conv, se, c_ctx, ks[1])  # ONE instance...
            layers += [shared] * (n - 1)                     # ...placed n-1 times (same object)
        elif tie == 2 and n > 1:
            first = BasicBlock(c_out, c_out, 1, groups, conv, se, c_ctx, ks[1])
            layers.append(first)
            for _ in range(n - 2):
                b = BasicBlock(c_out, c_out, 1, groups, conv, se, c_ctx, ks[1])  # own BN, borrowed convs
                cls._share_params(b.conv1, first.conv1)
                cls._share_params(b.conv2, first.conv2)
                layers.append(b)
        else:
            layers += [BasicBlock(c_out, c_out, 1, groups, conv, se, c_ctx, ks[i])
                   for i in range(1, n)]
        # ModuleList, not Sequential: blocks take a second argument (the context vector).
        # Naming is identical (stage1.0, stage1.1, ...) so checkpoints stay compatible.
        return nn.ModuleList(layers)

    def forward(self, x):
        # For se="early" the context is computed ONCE, from the image (ContextNet) or from
        # the stem summary, and handed to every block. It never depends on a later feature map.
        ctx = self.ctxnet(x) if self.ctxnet is not None else None
        x = self.stem(x)
        if self.se_mode == "early" and ctx is None:
            ctx = x.mean(dim=(2, 3))
        for stage in (self.stage1, self.stage2, self.stage3):
            for block in stage:
                x = block(x, ctx)
        # global average pooling: each channel's 8x8 map -> ONE number, its average.
        # Replaces flatten + a huge dense layer, and is naturally shift-invariant.
        x = F.adaptive_avg_pool2d(x, 1).reshape(x.size(0), -1)   # reshape, not flatten:
        return self.fc(self.drop(x))                             # works on non-contiguous layouts


# Test-time augmentation views, as (dy, dx, flip). Ordered by how much each one earns,
# so views=2 is just identity+mirror and larger values add translations on top.
# Every entry must be LABEL-PRESERVING: a mirrored cat is a cat, a cat shifted 2px is a
# cat. Vertical flips and rotations are not on this list because CIFAR-10 contains no
# upside-down cars, so those views would be off-distribution and would only add noise.
# The shifts are +/-2px, well inside the +/-4px the net was trained on.
# APPEND ONLY past index 6: accuracy() takes TTA_VIEWS[:views], so every result ever
# measured at 2/4/6 views stays bit-identical. The diagonal pair below extends the plan
# to 10 because CIFAR-100 was measured still gaining at 4 views (+0.0090 from 2->4, after
# +0.0136 from 0->2) where CIFAR-10 had already flattened by 6.
TTA_VIEWS = [(0, 0, False), (0, 0, True),
             (2, 2, False), (2, 2, True),
             (-2, -2, False), (-2, -2, True),
             (2, -2, False), (2, -2, True),
             (-2, 2, False), (-2, 2, True)]


def _shift_batch(x, dy, dx, pad=2):
    """Translate the whole batch by (dy, dx), refilling the edge by reflection -- the same
    way augment() does it, so the view looks like something seen during training."""
    if dy == 0 and dx == 0:
        return x
    p = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    H, W = x.shape[-2], x.shape[-1]
    return p[..., pad + dy:pad + dy + H, pad + dx:pad + dx + W]


@torch.no_grad()
def recalibrate_bn(model, X, batches=50, batch_size=256, gen=None):
    """Re-estimate every BatchNorm's running_mean / running_var at FULL resolution.

    BN keeps two kinds of numbers. gamma and beta are LEARNED by SGD. running_mean and
    running_var are merely ESTIMATED: during train() BN normalises by the current batch's
    statistics and nudges the running buffers toward them, and during eval() it uses those
    buffers instead (at test time there may be only one image, so there is no batch to
    measure). Those buffers depend on INPUT RESOLUTION -- a 24x24 input gives different
    activation statistics than a 32x32 one -- so a schedule that trains small and tests
    big is normalising with the wrong numbers.

    Note this is pointless when training already ENDS at full resolution: with momentum
    0.1 and 196 steps, a single full-res epoch leaves 0.9^196 = 1e-9 of the old estimate,
    so the buffers are already correct. It only earns its keep when the last epochs run
    below 32x32 and we want the cheaper epoch without the mismatch.

    Weights are untouched -- no gradients are computed. Only the buffers move, which is
    why it costs one forward pass per batch instead of a full training step.

    Calibrating on CLEAN images, not augmented ones: these buffers get used on the clean
    test set, so we want the statistics of clean full-res activations.
    """
    bns = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if not bns:
        return
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()   # discard the low-res estimates, including the step count
        m.momentum = None         # None = exact cumulative average over the batches below,
                                  # rather than an EMA that would still lag
    model.train()
    n = len(X)
    for _ in range(batches):
        idx = torch.randint(0, n, (batch_size,), device=X.device, generator=gen)
        model(X[idx])
    for m, mom in zip(bns, saved):
        m.momentum = mom
    model.eval()


@torch.no_grad()
def accuracy(model, X, y, device, chunk=1000, views=1, scales=(0,)):
    """Inference mode: dropout off, BN on running stats, no augmentation.

    views>1 runs several label-preserving versions of each image and SUMS the logits.
    Each view is an equally valid answer to the same question, so the signal is identical
    across them while the model's per-view noise is not: summing adds the signal and
    partly cancels the noise. Costs one extra forward pass per view, at eval time only,
    so training speed is untouched.

    scales adds a second axis of views: 0 means native, N means resize to NxN first.
    Global average pooling accepts any grid, and progressive resizing means this net was
    TRAINED at 8/16/20/24/28/32, so a 28x28 view is a genuinely different opinion rather
    than a nudged copy -- and it costs (28/32)^2 = 0.77 of a full-res pass. Shift first,
    then resize, which is the order the training pipeline uses.

    All views for one scale go through the net as a SINGLE concatenated batch. This GPU is
    kernel-launch bound at these sizes (measured: 196 steps of 256 beats 391 of 128 on the
    cheap epochs), so one call of chunk*views beats views calls of chunk.
    """
    model.eval()
    plan = TTA_VIEWS[:views]
    correct = 0
    for s in range(0, len(y), chunk):
        xb = X[s:s + chunk].to(device)
        stack = []
        for dy, dx, flip in plan:
            v = _shift_batch(xb, dy, dx)
            if flip:
                v = torch.flip(v, dims=[3])          # dim 3 = width, so left-right
            stack.append(v)
        big = torch.cat(stack, 0) if len(stack) > 1 else stack[0]
        out = None
        for sc in scales:
            v = big if not sc else F.interpolate(big, size=(sc, sc), mode="bilinear",
                                                 align_corners=False)
            o = model(v).reshape(len(plan), len(xb), -1).sum(0)
            out = o if out is None else out + o
        correct += int((out.argmax(1).cpu() == y[s:s + chunk]).sum())
    return correct / len(y)


class EMA:
    """Exponential moving average of the weights, evaluated instead of the live model.

        w_ema  <-  decay * w_ema  +  (1 - decay) * w

    SGD's last steps still jitter around the minimum rather than sitting in it. The
    average of that jitter lands closer to the centre than any single point on it, which
    is why this helps most on SHORT schedules where there is no time for the LR to anneal
    the noise away. Cost is one extra copy of the weights and one lerp per step.

    The decay sets a time constant of roughly 1/(1-decay) steps: 0.999 averages the last
    ~1000 steps, 0.995 the last ~200. With ~196 steps per epoch, 0.999 reaches back about
    5 epochs, which on a 13-epoch run drags in weights from a much higher learning rate.
    0.995 (about one epoch) is the safer starting point here.

    BN running statistics are COPIED rather than averaged: they are already running
    averages of the batch statistics, so averaging them a second time only makes them
    staler than the weights they are meant to normalise.
    """

    def __init__(self, model, decay):
        self.decay = decay
        self.step = 0
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        # Decay WARMUP. The shadow starts as a copy of the random initialisation, and a
        # decay of d leaves d^steps of that initialisation in the average forever. Over a
        # 13-epoch run (~2550 steps) d=0.995 leaves 3e-6 of it, which is nothing, but
        # d=0.999 leaves 0.078 -- almost 8% random noise in the final weights. Ramping the
        # decay from 0.1 up to its target keeps the shadow glued to the live model early,
        # so nothing from the initialisation survives.
        self.step += 1
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def sync_buffers(self, model):
        for s, b in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(b)


class FlatSGD(torch.optim.Optimizer):
    """Nesterov SGD over ONE flat buffer per param group: 164 launches become ~12.

    torch.optim.SGD dispatches ~4 tiny GPU kernels per parameter tensor -- 164 launches
    per step on this net, 0.654 ms of pure launch tax -- and the multi-tensor variants
    (foreach/fused) expand right back into per-tensor kernels on MPS, saving nothing.
    Here each group's params, grads and momentum live in one flat buffer apiece; the
    tensors the model holds are VIEWS into them, so autograd accumulates gradients
    straight into the flat grad buffer, and the update is 4 whole-buffer in-place ops.

    Why native ops and not a hand-written Metal kernel: a custom kernel does this in
    ONE launch and benches 21x faster in isolation, but the first custom dispatch in a
    step forces MPS to break its batched command buffer, a measured ~0.75 ms toll that
    eats the entire win (full run came out SLOWER). Native ops stay inside the MPS
    stream and pay nothing.

    Freezing note: a frozen param's slice would otherwise keep receiving weight decay
    (its grad stays zero but wd*p does not), so the freeze code must call rebuild(),
    which re-packs only the still-trainable params, carries momentum over, and gives
    frozen params standalone storage again.
    """

    def __init__(self, groups, lr, momentum, nesterov):
        if not nesterov or momentum <= 0:
            raise ValueError("FlatSGD implements the nesterov+momentum path only")
        super().__init__(groups, dict(lr=lr, momentum=momentum, weight_decay=0.0))
        self._build(keep_momentum=False)

    def _build(self, keep_momentum=True):
        for g in self.param_groups:
            prev, prev_fb = g.get("_slices", {}), g.get("_fb")
            live = [p for p in g["params"] if p.requires_grad]
            total = sum(p.numel() for p in live)
            if not total:
                g["_fp"], g["_slices"] = None, {}
                continue
            dev = live[0].device
            fp, fg, fb = (torch.zeros(total, device=dev) for _ in range(3))
            slices, o = {}, 0
            for p in live:
                n = p.numel()
                fp[o:o + n] = p.detach().reshape(-1)
                if keep_momentum and id(p) in prev:
                    s = prev[id(p)][0]
                    fb[o:o + n] = prev_fb[s:s + n]
                p.data = fp[o:o + n].view_as(p)
                p.grad = fg[o:o + n].view_as(p)
                slices[id(p)] = (o, n)
                o += n
            for p in g["params"]:                    # params that just froze: detach them
                if not p.requires_grad and id(p) in prev:
                    p.data = p.data.clone()          # off the retiring buffer
                    p.grad = None
            g["_fp"], g["_fg"], g["_fb"], g["_slices"] = fp, fg, fb, slices

    def rebuild(self):
        self._build(keep_momentum=True)

    def zero_grad(self, set_to_none=True):
        # set_to_none would destroy the views autograd accumulates into; zero instead.
        for g in self.param_groups:
            if g["_fp"] is not None:
                g["_fg"].zero_()

    @torch.no_grad()
    def step(self, closure=None):
        # Same op order as torch's nesterov SGD, applied to whole buffers. Mutating the
        # grad buffer is fine: zero_grad wipes it before the next backward anyway.
        for g in self.param_groups:
            if g["_fp"] is None:
                continue
            fp, fg, fb = g["_fp"], g["_fg"], g["_fb"]
            if g["weight_decay"]:
                fg.add_(fp, alpha=g["weight_decay"])
            fb.mul_(g["momentum"]).add_(fg)
            fg.add_(fb, alpha=g["momentum"])         # nesterov look-ahead
            fp.add_(fg, alpha=-g["lr"])


def main():
    ap = argparse.ArgumentParser(description="A CIFAR-10 ResNet.")
    ap.add_argument("--blocks", default="3",
                    help="blocks per stage. One number = same for all three (depth 6N+2). "
                         "Three comma-separated numbers set each stage, e.g. '1,3,3' trims "
                         "the expensive full-resolution stage 1")
    ap.add_argument("--width", type=int, default=32, help="channels in stage 1")
    ap.add_argument("--groups", type=int, default=1,
                    help="grouped conv on the 3x3 layers (ResNeXt cardinality); "
                         "width must be divisible by it. 1 = normal dense conv")
    ap.add_argument("--tie", type=int, default=0, choices=[0, 1, 2],
                    help="weight sharing across positions 2..N of each stage. Same depth and "
                         "compute, far fewer unique parameters. 0=off, 1=share the whole block "
                         "(BN too), 2=share only the convs, own BatchNorm per position")
    ap.add_argument("--conv", default="dense", choices=["dense", "masked", "dilated", "deform"],
                    help="3x3 conv flavour: dense (normal), masked (fixed 0/1 kernel mask), "
                         "dilated (5x5 view, 9 weights), deform (learned sampling offsets, slow)")
    ap.add_argument("--se", default="off", choices=["off", "deep", "early"],
                    help="channel attention. deep = standard Squeeze-and-Excitation (gates "
                         "from this layer's own features). early = gates predicted from the "
                         "STEM summary instead, so they do not depend on the current features")
    ap.add_argument("--se-ctx", type=int, default=0,
                    help="se=early only: width of the context vector. 0 reuses the stem "
                         "summary (free); N>0 builds a separate ContextNet on the raw image, "
                         "e.g. 64 makes the gate net 64->4->64, matching se=deep's shape")
    ap.add_argument("--offset-lr-scale", type=float, default=0.1,
                    help="deform only: lr multiplier for the offset predictors. At the full "
                         "lr the sampling offsets diverge off the feature map")
    ap.add_argument("--offset-max", type=float, default=0.0,
                    help="deform only: hard-bound offsets to +/- this many pixels via tanh "
                         "(0 = unbounded). 2.0 is a safe belt-and-braces setting")
    ap.add_argument("--conv-stages", default="123",
                    help="which stages use --conv; others stay dense. e.g. '3' = last stage only "
                         "(the standard placement for deformable conv, and much cheaper)")
    ap.add_argument("--train-per-class", type=int, default=5000)
    ap.add_argument("--test-per-class", type=int, default=1000)
    ap.add_argument("--randaug", type=int, default=0,
                    help="ops per image from the RandAugment/TrivialAugment table "
                         "(autocontrast, brightness, color, contrast, sharpness, "
                         "posterize, solarize, rotate, shear, translate). 0 = off, 1 = "
                         "TrivialAugment, 2+ = RandAugment N. Unlike mixup this creates "
                         "new EVIDENCE, which is the actual constraint at 500 img/class")
    ap.add_argument("--randaug-m", type=float, default=-1.0,
                    help="fixed op strength in 0..1. The default -1 draws it uniformly "
                         "per image (TrivialAugment), which has no tuning knob and matches "
                         "or beats a tuned RandAugment in the literature")
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"],
                    help="cifar100 is the SAME 60k images cut into 100 classes, so 500 "
                         "train images per class instead of 5000: a capacity test, not a "
                         "bigger dataset. Sizes the head automatically")
    ap.add_argument("--train-extra", default="",
                    help="a .pt of {X: uint8 NCHW, y} to CONCATENATE onto the training set, "
                         "e.g. extra_data/cinic_imagenet.pt from prep_cinic.py (210k "
                         "ImageNet-derived images on the same 10 classes, CIFAR-free by "
                         "construction so the CIFAR-10 test set stays clean)")
    ap.add_argument("--extra-test", default="",
                    help="comma list of held-out test sets to score AFTER training, using "
                         "the winning weights: 'cifar10.1' (2000 images, never tuned "
                         "against, the honest generalization read) or a directory laid out "
                         "as <class>/*.png. Reported alongside the CIFAR-10 test number so "
                         "the selection bias from tuning on that set is visible")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", default="256",
                    help="one number, or a comma list with one entry per --lowres stage plus "
                         "one for the full-res tail, e.g. '256,256,256,128'. The low-res epochs "
                         "are kernel-launch bound, so a big batch is cheap there while a small "
                         "one buys extra optimizer steps where they actually cost nothing. "
                         "A short list is padded with its last value")
    ap.add_argument("--lr", type=float, default=0.4, help="peak lr")
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "onecycle"],
                    help="cosine: start at --lr and anneal to 0 over the run. onecycle: warm "
                         "UP to --lr over the first 30%% then anneal, stepped every batch. "
                         "The warmup lets a higher peak lr be used safely, which is what "
                         "reaches a target accuracy in fewer epochs (super-convergence). "
                         "Only worth it with a HIGHER --lr than cosine would tolerate")
    ap.add_argument("--stem-stride", type=int, default=1, choices=[1, 2],
                    help="2 = downsample in the stem, so all stages run one size smaller "
                         "(32->16->8->4). Cheapest architectural cut, costs final resolution")
    ap.add_argument("--lowres", default="0",
                    help="PROGRESSIVE RESIZING: shrink the training images for the opening "
                         "epochs (16 is ~2.2x faster per epoch), then finish at full 32x32. "
                         "Works because global average pooling accepts any grid size; "
                         "evaluation is always at full resolution. Accepts a comma list for "
                         "multiple stages, e.g. --lowres 16,24 --lowres-epochs 8,6")
    ap.add_argument("--lowres-epochs", default="0",
                    help="how many epochs at each --lowres size; the rest run at 32x32")
    ap.add_argument("--warmup-pct", type=float, default=0.3,
                    help="onecycle only: fraction of the run spent ramping up to --lr. "
                         "0.3 is the default but costs a lot on a short schedule")
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--nesterov", type=int, default=0,
                    help="Nesterov momentum: measure the gradient AFTER the momentum step "
                         "instead of before, so overshoot gets corrected. Costs nothing")
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0,
                    help="spread this much of each label's mass evenly over the other 9 "
                         "classes, so the target is 0.9/0.011 instead of 1/0. Stops the net "
                         "chasing infinite confidence on examples it already has right. "
                         "0.1 is standard and costs nothing")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="decay for an exponential moving average of the weights (0 = off). "
                         "Try 0.995 on short runs, 0.999 on long ones. Reported ALONGSIDE "
                         "the raw accuracy, so one run measures both")
    ap.add_argument("--bn-recal", type=int, default=0,
                    help="after training, re-estimate the BatchNorm running statistics from "
                         "this many batches of CLEAN full-resolution training images (50 is "
                         "plenty, ~0.5s). Weights are not touched. Only useful when the last "
                         "epochs ran BELOW 32x32: one full-res epoch already refreshes the "
                         "statistics on its own. Reported before AND after, so one run "
                         "measures the effect")
    ap.add_argument("--tta-views", type=int, default=2, choices=[1, 2, 4, 6],
                    help="how many test-time views to average at the FINAL eval. 2 = image "
                         "+ mirror, 4 and 6 add +/-2px translations. Each view is one extra "
                         "forward pass over the test set (~0.44s), paid once, and costs "
                         "nothing during training")
    ap.add_argument("--whiten-stem", type=int, default=0, choices=[0, 1],
                    help="initialise the stem's filters from the eigenvectors of the data's "
                         "own 3x3 patch covariance and FREEZE them, instead of learning them "
                         "from random. The answer is already in the data, and freezing the "
                         "first layer means backward never enters it")
    ap.add_argument("--bn-lr-scale", type=float, default=1.0,
                    help="lr multiplier for BatchNorm's learnable bias (beta). A single "
                         "global lr is tuned for conv weights and starves the BN biases, "
                         "which are doing per-channel work of a completely different scale")
    ap.add_argument("--bn-freeze-scale", type=int, default=0, choices=[0, 1],
                    help="freeze BatchNorm's learnable scale (gamma) at 1. It barely moves "
                         "during training and mostly just interacts badly with a shared lr")
    ap.add_argument("--alt-flip", type=int, default=0, choices=[0, 1],
                    help="deterministic alternating horizontal flip instead of a per-image "
                         "coin flip, so every image is seen both ways every two epochs")
    ap.add_argument("--tta-scales", default="",
                    help="extra resolutions to add as TTA views, e.g. '28' or '28,24'. The "
                         "final report then shows every view count at native scale AND at "
                         "native+these, on the SAME weights, so the comparison carries no "
                         "seed noise. A 28x28 view costs 0.77 of a full-res pass")
    ap.add_argument("--eval-every", type=int, default=1,
                    help="only run the test set every Nth epoch (the last epoch is always "
                         "evaluated). Eval costs ~0.44s per epoch no matter the training "
                         "resolution, which is 11%% of a 24x24 epoch and 23%% of a 20x20 one")
    ap.add_argument("--dropout", type=float, default=0.0, help="ResNets normally use none")
    ap.add_argument("--augment", type=int, default=1)
    ap.add_argument("--shift", default="4",
                    help="max random translation in pixels. One number, or a comma list with "
                         "one entry per --lowres stage plus one for the full-res tail. "
                         "Augmentation runs at 32x32 and the DOWNSCALE happens after, so the "
                         "effective shift an 8x8 epoch actually sees is shift*8/32 -- a "
                         "quarter of what you asked for. A staged list compensates: "
                         "'8,4,3,3,2,2' holds the effective shift near 2px at every rung. "
                         "A short list is padded with its last value")
    ap.add_argument("--rotate", type=float, default=0.0,
                    help="random rotation, +/- this many degrees (10 is a good start, 0 = off)")
    ap.add_argument("--cutout", type=int, default=0,
                    help="erase a random NxN square from each image (16 is standard, 0 = off)")
    ap.add_argument("--mixup", type=float, default=0.0,
                    help="Beta alpha for mixup, blends two images and their labels (0.2-1.0 typical)")
    ap.add_argument("--cutmix", type=float, default=0.0,
                    help="Beta alpha for cutmix, pastes a patch of another image (1.0 typical)")
    ap.add_argument("--mix-prob", type=float, default=0.5,
                    help="chance a batch gets mixup/cutmix applied at all")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--amp", default="bf16", choices=["off", "fp16", "bf16"],
                    help="mixed precision: run convs in 16-bit, keep weights/updates in fp32. "
                         "~2x faster on MPS. bf16 has fp32's exponent range so gradients "
                         "cannot underflow the way fp16 can")
    ap.add_argument("--flat-opt", type=int, default=0, choices=[0, 1],
                    help="replace torch.optim.SGD with FlatSGD: params/grads/momentum in "
                         "one flat buffer per group, updated by 4 whole-buffer ops "
                         "instead of 4 ops per tensor. Same update to float rounding. "
                         "Requires --nesterov 1")
    ap.add_argument("--compile", type=int, default=0, choices=[0, 1, 2],
                    help="torch.compile the TRAINING forward/backward (eval stays eager). "
                         "1 = with the MPS workaround (inductor layout_optimization off; "
                         "without it inductor forces channels_last and MPS conv backward "
                         "is 10-13x slower NHWC). 2 = stock inductor, the known-slow "
                         "control. Every new (resolution, batch) shape recompiles, so the "
                         "progressive-resizing schedule pays ~6 compilations")
    ap.add_argument("--kernel", default="3",
                    help="conv kernel size, one number for all three stages or three "
                         "comma-separated (e.g. '2,3,3'). EVEN sizes work but have no centre "
                         "tap, so padding is asymmetric and the output drifts half a pixel "
                         "per layer. Measured cost vs 3x3 at 32x32: 2x2 0.66x, 4x4 1.28x, "
                         "5x5 1.77x -- larger kernels are partly discounted here because the "
                         "activation traffic does not change, only the weights. A stage entry "
                         "may be a per-BLOCK spec with slashes: '3,3,3/3/5' gives stage 3's "
                         "three blocks kernels 3, 3 and 5. Do NOT try to mix kernel sizes "
                         "inside ONE layer by splitting its channels: measured here, that is "
                         "slower than making the whole layer 5x5 while giving half the "
                         "capacity, because of the extra launches and the concat")
    ap.add_argument("--eval-at-train-res", type=int, default=0, choices=[0, 1],
                    help="evaluate the test set at the CURRENT training resolution instead "
                         "of 32x32. Mid-run, the two differ and BatchNorm's running stats are "
                         "calibrated for the training size, so a 32x32 score at epoch 3 is "
                         "mostly measuring that mismatch. Diagnostic only -- the final report "
                         "is always at full resolution")
    ap.add_argument("--bench-only", type=int, default=0,
                    help="build the model, time this many fwd+bwd steps at 32x32 and 24x24, "
                         "print one line and exit without training. Uses the same argument "
                         "parsing as a real run, so the timing is guaranteed to match the "
                         "model those flags actually build")
    ap.add_argument("--stop-after", type=int, default=0,
                    help="run the FULL --epochs schedule but stop after this many epochs and "
                         "report (0 = off). For screening: '--epochs 12 --stop-after 3' is the "
                         "first quarter of a 12-epoch run, whereas '--epochs 3' would be a "
                         "3-epoch cosine annealed to zero, which is a different trajectory. "
                         "Measured caveat: at epoch 3 the loss separates BROKEN configs from "
                         "working ones (r=-0.86 across all configs) but says nothing about "
                         "which working config wins (r=+0.01 among the competitive ones)")
    ap.add_argument("--lr-scale", default="1",
                    help="lr multiplier per --lowres stage (one number, or a comma list "
                         "padded with its last value). Exists because --batch-size is now a "
                         "per-stage schedule: with a fixed lr, an epoch at batch 1024 gives "
                         "each image an eighth of the step it gets at batch 128. The linear "
                         "scaling rule says the lr should track the batch, so a plan of "
                         "'1024,1024,512,128' wants roughly '8,8,4,1'")
    ap.add_argument("--stage-mult", default="1,2,4",
                    help="channels per stage as a multiple of --width (default 1,2,4 = the "
                         "usual double-when-you-halve rule). Stage 3 sits on an 8x8 grid and "
                         "moves a quarter of stage 1's bytes, so capacity is far cheaper "
                         "there. Keep every product divisible by 8: non-aligned widths cost "
                         "8-17%% extra in the Metal kernels")
    ap.add_argument("--freeze-after", type=int, default=0,
                    help="after this epoch, stop training the early layers (0 = never). "
                         "Measured on this net: the residual gates in stages 1-2 reach 96%% "
                         "of final strength by epoch 7 while stage 3 keeps opening to "
                         "epoch 10, so the EXPENSIVE stages finish first. Freezing an early "
                         "layer removes its weight-gradient AND stops the input-gradient "
                         "travelling further back, so backward ends at the first trainable "
                         "stage: 55%% of the step time at 32x32")
    ap.add_argument("--freeze-upto", default="stage2",
                    choices=["stem", "stage1", "stage2", "stage3"],
                    help="how much --freeze-after freezes, inclusive. Costs and savings at "
                         "32x32: stem 7%%, +stage1 28%%, +stage2 55%%, +stage3 70%%")
    ap.add_argument("--snapshot-dir", default="",
                    help="save the weights after EVERY epoch into this directory, as "
                         "epoch01.pt, epoch02.pt ... Diagnostic only: lets you watch what "
                         "each part of the net is doing over the run without re-training, "
                         "and unlike separate short runs it keeps one single lr schedule")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-file", default="resnet_model.pt")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = args.device
    if dev == "auto":
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(dev)

    print("Loading data as grids...")
    if args.dataset == "cifar100":
        n_classes = 100
        Xtr, ytr = load_cifar100("train")
        Xte, yte = load_cifar100("test")
    else:
        n_classes = 10
        Xtr, ytr = load_split("train", args.train_per_class)
        Xte, yte = load_split("test", args.test_per_class)
    print(f"  {len(ytr)} train, {len(yte)} test images ({tuple(Xtr.shape[1:])} NCHW)"
          f"  {n_classes} classes, {len(ytr) // n_classes}/class")
    if args.train_extra:
        d = torch.load(args.train_extra)
        Xtr = torch.cat([Xtr, d["X"].float().div_(255.0)])
        ytr = torch.cat([ytr, d["y"]])
        # An epoch now covers this many more images, so at a fixed --epochs the run costs
        # proportionally more. Equal-compute comparisons need --epochs cut by the same factor.
        print(f"  + {len(d['y'])} extra images from {args.train_extra}: "
              f"{len(ytr)} total, {len(ytr) // len(CLASSES)}/class, "
              f"{len(ytr) / (len(ytr) - len(d['y'])):.1f}x the data and the epoch cost")

    DeformConv2d.MAX_OFF = args.offset_max
    bl = [int(v) for v in str(args.blocks).split(",")]
    blocks = bl[0] if len(bl) == 1 else bl
    b1, b2, b3 = (bl * 3)[:3] if len(bl) == 1 else bl
    model = ResNet(blocks, args.width, args.dropout, args.groups,
                   args.tie, args.conv, args.conv_stages, args.se, args.se_ctx,
                   args.stem_stride, args.kernel, args.stage_mult, n_classes).to(device)
    # Compiled wrapper shares model's parameters/buffers, so eval, EMA, snapshots and
    # save all keep using the eager `model` untouched.
    train_model = model
    if args.compile:
        if args.compile == 1:
            torch._inductor.config.layout_optimization = False
        train_model = torch.compile(model)
    depth = 2 * (b1 + b2 + b3) + 2
    n_weights = sum(p.numel() for p in model.parameters())
    w = args.width
    m1, m2, m3 = ([int(v) for v in str(args.stage_mult).split(",")] * 3)[:3]
    kk = ([v for v in str(args.kernel).split(",")] * 3)[:3]
    kt = ["" if k == "3" else f"k{k}" for k in kk]
    print(f"  ResNet-{depth}: stem{w} -> {b1}x[{w*m1}{kt[0]}] -> {b2}x[{w*m2}{kt[1]}] -> "
          f"{b3}x[{w*m3}{kt[2]}] -> avgpool -> {n_classes}   {n_weights} weights   "
          f"groups={args.groups}{['', '  TIED(full)', '  TIED(convs,own-BN)'][args.tie]}{'' if args.conv=='dense' else '  conv=%s@%s' % (args.conv, args.conv_stages)}"
          f"{'' if args.se=='off' else '  se=%s%s' % (args.se, '/ctx%d' % args.se_ctx if args.se_ctx else '')}   "
          f"dropout={args.dropout}   wd={args.weight_decay}   batchnorm=on   "
          f"augment={'flip+shift%s' % args.shift if args.augment else 'off'}"
          f"{'+randaug%d%s' % (args.randaug, '' if args.randaug_m < 0 else '@m%.2f' % args.randaug_m) if args.randaug else ''}"
          f"{'+rot%g' % args.rotate if args.rotate else ''}"
          f"{'+cutout%d' % args.cutout if args.cutout else ''}"
          f"{'+mixup%.1f' % args.mixup if args.mixup else ''}"
          f"{'+cutmix%.1f' % args.cutmix if args.cutmix else ''}   "
          f"device={dev}   batch={args.batch_size}   amp={args.amp}   sched={args.schedule}\n")

    if args.bench_only:
        # Time the model these flags actually build, then add up the REAL schedule: every
        # epoch at its own resolution and batch size, with the frozen epochs timed frozen.
        # Hardcoding "12 epochs of the champion plan" would misprice any config that changes
        # --epochs, --lowres or --freeze-after.
        import gc
        amp_dtype = {"off": None, "fp16": torch.float16, "bf16": torch.bfloat16}[args.amp]
        lf = nn.CrossEntropyLoss()
        rs = [int(v) for v in str(args.lowres).split(",") if int(v) > 0]
        rc = [int(v) for v in str(args.lowres_epochs).split(",") if int(v) > 0]
        plan = list(zip(rs, rc))
        bp = [int(v) for v in str(args.batch_size).split(",")]
        bp += [bp[-1]] * (len(plan) + 1 - len(bp))
        order = ["stem", "stage1", "stage2", "stage3"]
        keep = order[:order.index(args.freeze_upto) + 1]

        def epoch_spec(ep):
            r, seen, st = 32, 0, len(plan)
            for i, (size, count) in enumerate(plan):
                if ep <= seen + count:
                    r, st = size, i
                    break
                seen += count
            return r, bp[st], bool(args.freeze_after and ep > args.freeze_after)

        cache, total = {}, 0.0
        for ep in range(1, args.epochs + 1):
            r, bs, frozen = epoch_spec(ep)
            if (r, bs, frozen) not in cache:
                for nm, prm in model.named_parameters():
                    prm.requires_grad_(not (frozen and any(nm.startswith(f) for f in keep)))
                ps = [q for q in model.parameters() if q.requires_grad]
                bt = 9e9
                for _ in range(3):
                    gc.collect()
                    if dev == "mps":
                        torch.mps.empty_cache()
                    o = torch.optim.SGD(ps, lr=0.1, momentum=0.9, nesterov=True)
                    x = torch.randn(bs, 3, r, r, device=device)
                    yb = torch.randint(0, 10, (bs,), device=device)
                    for i in range(args.bench_only + 3):
                        if i == 3:
                            if dev == "mps":
                                torch.mps.synchronize()
                            t = time.time()
                        o.zero_grad(set_to_none=True)
                        with torch.autocast(dev, dtype=amp_dtype, enabled=amp_dtype is not None):
                            loss = lf(train_model(x), yb)
                        loss.backward()
                        o.step()
                    if dev == "mps":
                        torch.mps.synchronize()
                    bt = min(bt, (time.time() - t) / args.bench_only)
                cache[(r, bs, frozen)] = bt * ((50000 + bs - 1) // bs)
            total += cache[(r, bs, frozen)]
        for prm in model.parameters():
            prm.requires_grad_(True)
        print(f"BENCH params={n_weights} epochs={args.epochs} est={total:.1f}")
        return

    # Offset predictors get their OWN, much smaller lr and no weight decay. They control
    # WHERE the deform conv samples, so a full-size step relocates the receptive field
    # violently and the offsets diverge (measured: offsets grew past the 8x8 map, killing
    # the run). Standard DCN practice is a reduced offset lr.
    if args.whiten_stem:
        ok = whiten_stem(model, Xtr, gen=torch.Generator().manual_seed(args.seed))
        print(f"  stem: {'whitened from patch covariance and frozen' if ok else 'NOT whitened (too many filters for a 3x3x3 patch)'}")
    bn = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    if args.bn_freeze_scale:
        # Must SET gamma to 1 before freezing, not just freeze it where it lies. Every
        # block's second BN is zero-initialised (the zero-init residual trick, so a block
        # starts as a clean identity and opens up as it trains), and freezing that at 0
        # would wire every residual branch permanently shut -- leaving the stem plus a
        # chain of bare shortcuts, which scores about 54%. Note this necessarily DISCARDS
        # zero-init residual: the two ideas cannot both hold.
        for m in bn:
            m.weight.requires_grad_(False)     # clear the flag first: an in-place write to
            m.weight.fill_(1.0)                # a leaf that requires grad is an error
        print("  BN scale (gamma) set to 1 and frozen  (disables zero-init residual)")
    bn_bias = {id(m.bias) for m in bn}

    offset = [p for n, p in model.named_parameters() if ".offset." in n]
    rest = [(n, p) for n, p in model.named_parameters()
            if ".offset." not in n and p.requires_grad and id(p) not in bn_bias]
    decay = [p for _, p in rest if p.dim() > 1]
    no_decay = [p for _, p in rest if p.dim() <= 1]
    groups = [{"params": decay, "weight_decay": args.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    # BN's bias gets its own group so --bn-lr-scale can give it a stride of its own. It
    # shifts whole channels after normalisation, an operation on a completely different
    # scale from a conv weight, and a single global lr cannot serve both well.
    groups.append({"params": [m.bias for m in bn if m.bias.requires_grad],
                   "weight_decay": 0.0, "lr": args.lr * args.bn_lr_scale})
    if offset:
        groups.append({"params": offset, "weight_decay": 0.0,
                       "lr": args.lr * args.offset_lr_scale})
    if args.flat_opt:
        opt = FlatSGD(groups, lr=args.lr, momentum=args.momentum,
                      nesterov=bool(args.nesterov))
    else:
        opt = torch.optim.SGD(groups, lr=args.lr, momentum=args.momentum,
                              nesterov=bool(args.nesterov))
    # [(size, epochs), ...] for the opening stages; anything past them runs at full res.
    res_sizes = [int(v) for v in str(args.lowres).split(",") if int(v) > 0]
    res_counts = [int(v) for v in str(args.lowres_epochs).split(",") if int(v) > 0]
    res_plan = list(zip(res_sizes, res_counts))
    # One batch size per resolution stage, plus one for the full-res tail. Padded with the
    # last value, so a single number keeps the old behaviour everywhere.
    bs_plan = [int(v) for v in str(args.batch_size).split(",")]
    bs_plan += [bs_plan[-1]] * (len(res_plan) + 1 - len(bs_plan))
    # Same shape as bs_plan: one shift per resolution stage, padded with the last value.
    sh_plan = [int(v) for v in str(args.shift).split(",")]
    sh_plan += [sh_plan[-1]] * (len(res_plan) + 1 - len(sh_plan))
    lrs_plan = [float(v) for v in str(args.lr_scale).split(",")]
    lrs_plan += [lrs_plan[-1]] * (len(res_plan) + 1 - len(lrs_plan))

    n_train = len(ytr)
    steps_per_epoch = (n_train + min(bs_plan) - 1) // min(bs_plan)
    if args.schedule == "onecycle":
        # OneCycle steps every BATCH, not every epoch, so it needs the total step count.
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[g.get("lr", args.lr) for g in opt.param_groups],
            total_steps=args.epochs * steps_per_epoch, pct_start=args.warmup_pct)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    per_batch = args.schedule == "onecycle"
    lossfn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    ema = EMA(model, args.ema) if args.ema > 0 else None
    gen = torch.Generator(device=device).manual_seed(args.seed)
    nprng = np.random.RandomState(args.seed)          # for the Beta draws and box corners
    amp_dtype = {"off": None, "fp16": torch.float16, "bf16": torch.bfloat16}[args.amp]
    mix_modes = ([("mixup")] if args.mixup > 0 else []) + (["cutmix"] if args.cutmix > 0 else [])

    n = len(ytr)
    probe = torch.randperm(n)[:2000]
    Xpr, ypr = Xtr[probe], ytr[probe]
    Xtr_d, ytr_d = Xtr.to(device), ytr.to(device)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        # Progressive resizing: shrink the inputs for the opening epochs, in one or more
        # stages. Augmentation still happens at full resolution; only the tensor fed to the
        # net is downscaled. res=0 means full resolution.
        res, seen, stage = 0, 0, len(res_plan)
        for i, (size, count) in enumerate(res_plan):
            if epoch <= seen + count:
                res, stage = size, i
                break
            seen += count
        bs, sh = bs_plan[stage], sh_plan[stage]
        # CosineAnnealingLR derives each step RECURSIVELY from the current group lr, so a
        # scale left in place would compound epoch over epoch. Apply it for this epoch's
        # steps only and put the schedule's own value back before sched.step().
        lr_saved = [g["lr"] for g in opt.param_groups]
        if lrs_plan[stage] != 1.0:
            for g in opt.param_groups:
                g["lr"] *= lrs_plan[stage]
            lr = opt.param_groups[0]["lr"]
        if args.freeze_after and epoch == args.freeze_after + 1:
            # Flipping requires_grad is all that is needed: with set_to_none=True these
            # params get grad None and SGD skips them, and autograd stops building the
            # graph below the first trainable stage. BN's running_mean/var are BUFFERS, not
            # parameters, so the frozen stages keep re-estimating their statistics as the
            # input resolution climbs -- only the learned weights stop moving.
            order_of = ["stem", "stage1", "stage2", "stage3"]
            keep = order_of[:order_of.index(args.freeze_upto) + 1]
            for name, p in model.named_parameters():
                if any(name.startswith(f) for f in keep):
                    p.requires_grad_(False)
            if args.flat_opt:
                opt.rebuild()      # re-pack flat buffers so wd/momentum stop touching them
            print(f"  frozen through {args.freeze_upto}: "
                  f"{sum(p.numel() for p in model.parameters() if not p.requires_grad)} "
                  f"of {sum(p.numel() for p in model.parameters())} weights")
        model.train()
        order = torch.randperm(n, device=device)
        # Accumulate the loss ON THE GPU. Calling .item() every step would force the CPU
        # to stop and wait for the GPU to finish, stalling the pipeline ~195 times an
        # epoch. One sync at the end of the epoch is enough.
        loss_sum = torch.zeros((), device=device)
        for s in range(0, n, bs):
            idx = order[s:s + bs]
            xb, yb = Xtr_d[idx], ytr_d[idx]
            if args.augment:
                # RandAugment runs FIRST, on the clean image: its geometric ops resample,
                # and resampling a cutout hole would smear the erased region back in.
                if args.randaug:
                    xb = rand_augment(xb, gen, args.randaug, args.randaug_m)
                xb = augment(xb, gen, sh, args.cutout, args.rotate,
                             (idx, epoch) if args.alt_flip else None)
            # mixup / cutmix need the LABELS too, so they happen here, not in augment()
            mode = None
            if mix_modes and nprng.rand() < args.mix_prob:
                mode = mix_modes[nprng.randint(len(mix_modes))]
                alpha = args.mixup if mode == "mixup" else args.cutmix
                xb, ya, yb2, lam = mix_batch(xb, yb, mode, alpha, nprng)
            if res:
                xb = F.interpolate(xb, size=(res, res), mode="bilinear", align_corners=False)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = train_model(xb)
                if mode is None:
                    loss = lossfn(out, yb)
                else:   # blend the LOSS in the same proportion as the images were blended
                    loss = lam * lossfn(out, ya) + (1.0 - lam) * lossfn(out, yb2)
            loss.backward()
            opt.step()
            if ema is not None:
                ema.update(model)
            loss_sum += loss.detach() * len(idx)     # stays on the GPU, no sync
            if per_batch:
                sched.step()
        for g, v in zip(opt.param_groups, lr_saved):     # undo the per-stage scale
            g["lr"] = v
        if not per_batch:
            sched.step()
        epoch_loss = loss_sum.item() / n             # ONE sync, here
        head = f"epoch {epoch:2d}  lr {lr:.4f}  loss {epoch_loss:.3f}"
        if epoch in (args.epochs, args.stop_after) or epoch % args.eval_every == 0:
            er = res if (args.eval_at_train_res and res) else 0
            tr = accuracy(model, Xpr, ypr, device, scales=(er,))
            te = accuracy(model, Xte, yte, device, scales=(er,))
            head += f"  train {tr:.3f}  test {te:.3f}  gap {tr - te:+.3f}"
        else:
            head += f"{'':32s}"
        if args.stop_after and epoch >= args.stop_after:
            print(head + f"  ({time.time() - t0:.1f}s)"
                  f"{'  [%dx%d]' % (res, res) if res else ''}  STOPPED")
            break
        if args.snapshot_dir:
            os.makedirs(args.snapshot_dir, exist_ok=True)
            torch.save(model.state_dict(),
                       os.path.join(args.snapshot_dir, f"epoch{epoch:02d}.pt"))
        print(head + f"  ({time.time() - t0:.1f}s)"
              f"{'  [%dx%d]' % (res, res) if res else ''}"
              f"{'  b%d' % bs if len(set(bs_plan)) > 1 else ''}"
              f"{'  s%d' % sh if len(set(sh_plan)) > 1 else ''}")

    # All three levers act at EVAL time, so one training run measures every combination.
    # The EMA shadow needs the live BN statistics: it averaged the weights, not the buffers.
    if ema is not None:
        ema.sync_buffers(model)
    steps = [v for v in (2, 4, 6, 8, 10) if v <= args.tta_views]
    extra = [int(v) for v in str(args.tta_scales).split(",") if v.strip()]
    # (label, scales) sets. Native always first so it is the reference; each extra scale
    # gets its own set, and if there are several we also try all of them together.
    scale_sets = [("", (0,))] + [(f" @32+{s}", (0, s)) for s in extra]
    if len(extra) > 1:
        scale_sets.append((" @32+" + "+".join(str(s) for s in extra), (0, *extra)))
    best, best_name, best_model = -1.0, "", model

    def report(tag, suffix=""):
        """Print plain / TTA / EMA for the model as it stands, and track the winner."""
        nonlocal best, best_name, best_model
        print(f"\n{tag}")
        rows = [("plain", model, 1, (0,))]
        for lab, sc in scale_sets:
            rows += [(f"+ TTA {v} views{lab}", model, v, sc) for v in steps]
        if ema is not None:
            rows += [("EMA", ema.shadow, 1, (0,))]
            rows += [(f"EMA + TTA {v} views", ema.shadow, v, (0,)) for v in steps]
        base = None
        for name, m, v, sc in rows:
            a = accuracy(m, Xte, yte, device, views=v, scales=sc)
            if base is None:
                base = a
                print(f"  {name:27s} {a:.4f}")
            else:
                print(f"  {name:27s} {a:.4f}  ({a - base:+.4f})")
            if a > best:
                best, best_name, best_model = a, name + suffix, m

    report("final test accuracy:")
    if args.bn_recal > 0:
        recalibrate_bn(model, Xtr_d, args.bn_recal, bs_plan[-1], gen)
        if ema is not None:
            ema.sync_buffers(model)          # the shadow's buffers are now stale too
        report(f"after BN recalibration ({args.bn_recal} batches, clean 32x32):",
               " + bn-recal")

    # Scored with the weights that WON on CIFAR-10 test, which is the honest thing to do:
    # picking the best row on the held-out set would launder the same selection bias this
    # is meant to expose.
    for spec in [s.strip() for s in args.extra_test.split(",") if s.strip()]:
        Xex, yex = load_extra_test(spec)
        if int(yex.max()) >= n_classes:      # e.g. --dataset cifar100 --extra-test cifar10.1
            print(f"\nskipping {spec}: {int(yex.max()) + 1} labels but the head has "
                  f"{n_classes} outputs -- the label spaces do not match")
            continue
        print(f"\nheld-out {spec}: {len(yex)} images, weights fixed to '{best_name}'")
        rows = [("plain", 1)] + [(f"+ TTA {v} views", v) for v in steps]
        accs = []
        for name, v in rows:
            a = accuracy(best_model, Xex, yex, device, views=v)
            accs.append(a)
            print(f"  {name:27s} {a:.4f}" +
                  (f"  ({a - accs[0]:+.4f})" if len(accs) > 1 else ""))
        print(f"  {'CIFAR-10 test was':27s} {best:.4f}  "
              f"({max(accs) - best:+.4f} on the same weights)")

    torch.save(best_model.state_dict(), args.model_file)
    print(f"\nSaved model to {args.model_file}  (weights from: {best_name})")


if __name__ == "__main__":
    main()
