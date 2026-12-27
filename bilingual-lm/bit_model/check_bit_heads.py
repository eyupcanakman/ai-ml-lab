"""Which output heads can say "the next character is e OR s"? (2026-10-09)

The trained char model's trunk is frozen (results/bitlm8/char.pt); its last
vector h at every position is computed once, and only the heads are
trained, on the same features, then scored on the same val positions:

  softmax     h -> 68 scores -> softmax over characters (baseline)
  bits        h -> 7 sigmoids, one per bit of the character's code
  bits_mlp64  h -> 8 -> MLP (64 hidden) -> 7 sigmoids  (the narrow head)
  bits_mlp512 h -> MLP (512 hidden) -> 7 sigmoids      (a much bigger one)
  mix K       h -> K groups of 7 sigmoids + a softmax over the K groups:
              P(code) = sum_k w_k * prod_b P_k(bit b); one pass

Every head's loss is -log P(true character's code), in nats per character.
Decoding: threshold 0.5 per bit (mix: the most likely group's bits).

    .venv/bin/python check_bit_heads.py [--device mps]
"""
import argparse
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from build_bit_model import DATA, build_codes
from build_token_model import TokenModel


class Bits(nn.Module):
    def __init__(self, H, L, hidden=0, narrow=0):
        super().__init__()
        if narrow:                       # narrow head: 8 values, then MLP
            self.f = nn.Sequential(nn.Linear(H, narrow), nn.GELU(),
                                   nn.Linear(narrow, hidden), nn.GELU(),
                                   nn.Linear(hidden, L))
        elif hidden:
            self.f = nn.Sequential(nn.Linear(H, hidden), nn.GELU(),
                                   nn.Linear(hidden, L))
        else:
            self.f = nn.Linear(H, L)

    def logp(self, h, tab):
        """log P(code) for every character's code -> (N, V)."""
        z = self.f(h)                                         # (N, L)
        return F.logsigmoid(z) @ tab.T + F.logsigmoid(-z) @ (1 - tab).T

    def decode(self, h):
        return self.f(h) > 0


class Mix(nn.Module):
    def __init__(self, H, L, K):
        super().__init__()
        self.K, self.L = K, L
        self.f = nn.Linear(H, K * L + K)

    def logp(self, h, tab):
        o = self.f(h)
        z = o[:, :self.K * self.L].view(-1, self.K, self.L)
        lw = F.log_softmax(o[:, self.K * self.L:], -1)        # (N, K)
        lp = F.logsigmoid(z) @ tab.T + F.logsigmoid(-z) @ (1 - tab).T
        return torch.logsumexp(lw[..., None] + lp, 1)         # (N, V)

    def decode(self, h):
        o = self.f(h)
        z = o[:, :self.K * self.L].view(-1, self.K, self.L)
        k = o[:, self.K * self.L:].argmax(-1)
        return z[torch.arange(len(z)), k] > 0


class Soft(nn.Module):
    def __init__(self, H, V):
        super().__init__()
        self.f = nn.Linear(H, V)

    def logp(self, h, tab):
        return F.log_softmax(self.f(h), -1)


def features(model, data, T, n_win, dev, seed, skip=64):
    """Trunk vectors h and next-char targets at positions skip..T-1 of
    n_win windows (random windows, or every window when seed is None)."""
    if seed is None:
        starts = torch.arange(0, len(data) - T - 1, T - skip)[:n_win]
    else:
        g = torch.Generator().manual_seed(seed)
        starts = torch.randint(0, len(data) - T - 1, (n_win,), generator=g)
    hs, ys = [], []
    model.return_h = True
    with torch.no_grad():
        for i in range(0, len(starts), 64):
            ix = starts[i:i + 64, None] + torch.arange(T)
            x = torch.from_numpy(np.asarray(data[ix.numpy()], np.int64))
            y = torch.from_numpy(np.asarray(data[ix.numpy() + 1], np.int64))
            hs.append(model(x.to(dev))[:, skip:].float().flatten(0, 1).cpu())
            ys.append(y[:, skip:].reshape(-1))
    model.return_h = False
    return torch.cat(hs), torch.cat(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/bitlm8/char.pt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--train-windows", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=6)
    a = ap.parse_args()
    dev = a.device
    torch.manual_seed(0)
    ck = torch.load(a.ckpt, weights_only=False, map_location="cpu")
    args, itos = ck["args"], ck["itos"]
    V, T = len(itos), args["ctx_chars"]
    model = TokenModel(V, args["hidden"], args["hidden"], T, args["slots"],
                       args["blocks"], args["heads"], 32, 4, swiglu=True,
                       nope_heads=1, canon=True, tie=True, qk_norm=True,
                       vres=True)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    train = np.load(f"{DATA}_train.npy", mmap_mode="r")
    val = np.load(f"{DATA}_val.npy")[:args["eval_chars"]]
    htr, ytr = features(model, train, T, a.train_windows, dev, seed=1)
    hva, yva = features(model, val, T, 10**9, dev, seed=None)
    H = htr.shape[1]
    print(f"features: train {len(ytr):,} positions, val {len(yva):,}, "
          f"width {H}", flush=True)
    codes = build_codes("fixed", np.ones(V))
    L = len(codes[0])
    tab = torch.tensor(codes, dtype=torch.float32, device=dev)
    pat = {tuple(c): k for k, c in enumerate(codes)}
    # the original trained head, as a reference for the re-fit softmax
    with torch.no_grad():
        lp = F.log_softmax(model.head(hva.to(dev)).float(), -1)
        ref = -lp.gather(1, yva.to(dev)[:, None]).mean().item()
    print(f"original trained head on these features: {ref:.4f} nats/char")

    heads = [("softmax", Soft(H, V)), ("bits", Bits(H, L)),
             ("bits_mlp64", Bits(H, L, hidden=64, narrow=8)),
             ("bits_mlp512", Bits(H, L, hidden=512)),
             ("mix4", Mix(H, L, 4)), ("mix16", Mix(H, L, 16)),
             ("mix64", Mix(H, L, 64))]
    htr_d, ytr_d = htr.to(dev), ytr.to(dev)
    hva_d, yva_d = hva.to(dev), yva.to(dev)
    steps = a.epochs * math.ceil(len(ytr) / 4096)
    print(f"{'head':<12} {'params':>8} {'val nats/char':>14} "
          f"{'next char right':>16} {'decoded = no char':>18}")
    for name, head in heads:
        head.to(dev)
        opt = torch.optim.Adam(head.parameters(), lr=3e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for step in range(steps):
            i = torch.randint(0, len(ytr_d), (4096,), device=dev)
            lp = head.logp(htr_d[i], tab)
            loss = -lp.gather(1, ytr_d[i, None]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            lp = head.logp(hva_d, tab)
            nll = -lp.gather(1, yva_d[:, None]).mean().item()
            if name == "softmax":
                dec = lp.argmax(-1).cpu()
                none = 0.0
            else:
                bits = head.decode(hva_d).long().cpu().tolist()
                dec = torch.tensor([pat.get(tuple(b), -1) for b in bits])
                none = (dec < 0).float().mean().item()
            right = (dec == yva).float().mean().item()
        n_par = sum(p.numel() for p in head.parameters())
        print(f"{name:<12} {n_par:>8,} {nll:>14.4f} {right:>16.2%} "
              f"{none:>18.2%}", flush=True)


if __name__ == "__main__":
    main()
