"""
The SAME CNN as train_cnn.py, ported to PyTorch. STEP 13.

Architecture, unchanged:
  image -> [conv -> BN -> ReLU -> pool] x2 -> conv -> BN -> ReLU -> flatten
        -> W1 -> BN -> ReLU -> dropout -> W2

Every line here replaces something we hand-built. The mapping:

  our im2col + GEMM + conv_backward      ->  nn.Conv2d
  our bn_forward + bn_backward (3-term)  ->  nn.BatchNorm2d / nn.BatchNorm1d
  our relu + the (z > 0) gate            ->  nn.ReLU
  our max_pool + max_pool_backward       ->  nn.MaxPool2d
  our dropout mask (fwd AND bwd)         ->  nn.Dropout
  our softmax + cross-entropy            ->  nn.CrossEntropyLoss
  our ENTIRE net_backward                ->  loss.backward()
  our momentum update loop               ->  optim.SGD(momentum=0.9).step()
  our lr_at() cosine                     ->  CosineAnnealingLR
  our augment()                          ->  augment() below, same math in torch

One real shape difference: our NumPy net used NHWC (batch, height, width, channels).
PyTorch convs want NCHW (batch, channels, height, width), so images are permuted once
at load time. Same data, different axis order.

Run:  python train_torch.py --device mps --batch-size 256 --epochs 35
"""

import argparse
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
    """PNGs -> X (N,3,32,32) float in 0..1, y (N,). NCHW for PyTorch."""
    xs, ys = [], []
    for ci, name in enumerate(CLASSES):
        for path in sorted((CIFAR_DIR / split / name).glob("*.png"))[:per_class]:
            img = Image.open(path).convert("RGB").resize((32, 32))
            a = np.frombuffer(img.tobytes(), np.uint8).reshape(32, 32, 3)
            xs.append(a)
            ys.append(ci)
    X = torch.from_numpy(np.stack(xs)).float().div_(255.0)   # (N,32,32,3)
    X = X.permute(0, 3, 1, 2).contiguous()                   # -> (N,3,32,32) NCHW
    return X, torch.tensor(ys, dtype=torch.long)


def augment(x, gen, max_shift=4):
    """Random horizontal flip + random shift, per image. Same as our NumPy augment(),
    written in torch so it can run on the GPU with the batch.
    Encodes an INVARIANCE (a mirrored horse is still a horse), it adds no information.
    x (B,3,32,32) -> (B,3,32,32)"""
    B, C, H, W = x.shape
    flip = torch.rand(B, device=x.device, generator=gen) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)      # mirror left-right
    if max_shift > 0:
        s = max_shift
        # reflect-pad then crop at a random offset = a random shift.
        # reflect, not zeros, so we never invent black bars the net could key on.
        padded = F.pad(x, (s, s, s, s), mode="reflect")
        dy = torch.randint(0, 2 * s + 1, (B,), device=x.device, generator=gen)
        dx = torch.randint(0, 2 * s + 1, (B,), device=x.device, generator=gen)
        ar = torch.arange(H, device=x.device)
        b_i = torch.arange(B, device=x.device)[:, None, None, None]
        c_i = torch.arange(C, device=x.device)[None, :, None, None]
        h_i = (dy[:, None] + ar)[:, None, :, None]                 # (B,1,H,1)
        w_i = (dx[:, None] + ar)[:, None, None, :]                 # (B,1,1,W)
        x = padded[b_i, c_i, h_i, w_i]                             # gather all crops at once
    return x


class Net(nn.Module):
    """conv32 -> pool -> conv64 -> pool -> conv128 -> flatten -> 256 -> 10.

    bias=False on every layer followed by BN: BN subtracts the mean, which would cancel
    any bias exactly, so BN's own beta does that job. This is the same reason our NumPy
    version dropped cbias1/cbias2/cbias3/b1 when batchnorm was on."""

    def __init__(self, k1=32, k2=64, k3=128, hidden=256, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv2d(3, k1, 3, bias=False)      # 32x32 -> 30x30
        self.bn1 = nn.BatchNorm2d(k1)
        self.conv2 = nn.Conv2d(k1, k2, 3, bias=False)     # 15x15 -> 13x13
        self.bn2 = nn.BatchNorm2d(k2)
        self.conv3 = nn.Conv2d(k2, k3, 3, bias=False)     # 6x6 -> 4x4, NO pool after
        self.bn3 = nn.BatchNorm2d(k3)
        flat = k3 * 4 * 4
        self.fc1 = nn.Linear(flat, hidden, bias=False)
        self.bn4 = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(dropout)                   # our mask, fwd AND bwd
        self.fc2 = nn.Linear(hidden, 10)                  # b2 survives: nothing normalizes it
        for m in self.modules():                          # He init = sqrt(2/fan_in)
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)   # block 1
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)   # block 2
        x = F.relu(self.bn3(self.conv3(x)))                    # block 3, no pool
        x = x.flatten(1)                                       # keep the batch axis
        x = self.drop(F.relu(self.bn4(self.fc1(x))))
        return self.fc2(x)


@torch.no_grad()
def accuracy(model, X, y, device, chunk=1000):
    """Inference mode: dropout off, BN on running stats, no augmentation.
    model.eval() is what flips both of those, exactly like our training=False flag."""
    model.eval()
    correct = 0
    for s in range(0, len(y), chunk):
        xb = X[s:s + chunk].to(device, non_blocking=True)
        pred = model(xb).argmax(1).cpu()
        correct += int((pred == y[s:s + chunk]).sum())
    return correct / len(y)


def main():
    ap = argparse.ArgumentParser(description="The same CNN, in PyTorch.")
    ap.add_argument("--filters", type=int, default=32)
    ap.add_argument("--filters2", type=int, default=64)
    ap.add_argument("--filters3", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--train-per-class", type=int, default=5000)
    ap.add_argument("--test-per-class", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1, help="peak lr, at epoch 1")
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight-decay", type=float, default=5e-4,
                    help="pull weights toward zero each step (L2). 0 = off")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--augment", type=int, default=1)
    ap.add_argument("--shift", type=int, default=4)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-file", default="torch_model.pt")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = args.device
    if dev == "auto":
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(dev)

    print("Loading data as grids...")
    Xtr, ytr = load_split("train", args.train_per_class)
    Xte, yte = load_split("test", args.test_per_class)
    print(f"  {len(ytr)} train, {len(yte)} test images ({tuple(Xtr.shape[1:])} NCHW)")

    model = Net(args.filters, args.filters2, args.filters3, args.hidden, args.dropout).to(device)
    n_weights = sum(p.numel() for p in model.parameters())
    print(f"  CNN: conv{args.filters} -> pool -> conv{args.filters2} -> pool -> "
          f"conv{args.filters3} -> flatten {args.filters3 * 16} -> {args.hidden} -> 10   "
          f"{n_weights} weights   dropout={args.dropout}   wd={args.weight_decay}   "
          f"batchnorm=on   augment={'flip+shift%d' % args.shift if args.augment else 'off'}   "
          f"device={dev}   batch={args.batch_size}\n")

    # Weight decay pulls every weight slightly toward zero each step, so the net only
    # keeps a large weight if the data really pays for it. Smaller weights = a smoother
    # function = less memorizing. It is applied to conv/linear WEIGHTS only: BN's
    # gamma/beta and the output bias are shifts and scales, not feature detectors, and
    # shrinking them just fights the normalization we added on purpose.
    decay = [p for n, p in model.named_parameters() if p.dim() > 1]      # conv + linear weights
    no_decay = [p for n, p in model.named_parameters() if p.dim() <= 1]  # BN gamma/beta, biases
    # our momentum update (vel = m*vel + grad; p -= lr*vel) is exactly SGD's default
    opt = torch.optim.SGD([{"params": decay, "weight_decay": args.weight_decay},
                           {"params": no_decay, "weight_decay": 0.0}],
                          lr=args.lr, momentum=args.momentum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    lossfn = nn.CrossEntropyLoss()          # log_softmax + NLL = our softmax + cross-entropy
    gen = torch.Generator(device=device).manual_seed(args.seed)

    n = len(ytr)
    probe = torch.randperm(n)[:2000]        # fixed train slice, scored like the test set
    Xpr, ypr = Xtr[probe], ytr[probe]
    Xtr_d, ytr_d = Xtr.to(device), ytr.to(device)   # 50k CIFAR images fit easily in 64GB

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr = opt.param_groups[0]["lr"]
        model.train()                       # dropout ON, BN uses batch stats
        order = torch.randperm(n, device=device)
        loss_sum = 0.0
        for s in range(0, n, args.batch_size):
            idx = order[s:s + args.batch_size]
            xb, yb = Xtr_d[idx], ytr_d[idx]
            if args.augment:
                xb = augment(xb, gen, args.shift)
            opt.zero_grad(set_to_none=True)
            loss = lossfn(model(xb), yb)
            loss.backward()                 # <- our entire net_backward, one line
            opt.step()                      # <- our momentum update loop
            loss_sum += loss.item() * len(idx)   # .item() detaches: we want the number, not a graph node
        sched.step()
        tr = accuracy(model, Xpr, ypr, device)
        te = accuracy(model, Xte, yte, device)
        print(f"epoch {epoch:2d}  lr {lr:.4f}  loss {loss_sum / n:.3f}  train {tr:.3f}  "
              f"test {te:.3f}  gap {tr - te:+.3f}  ({time.time() - t0:.1f}s)")

    torch.save(model.state_dict(), args.model_file)
    print(f"\nSaved model to {args.model_file}")


if __name__ == "__main__":
    main()
