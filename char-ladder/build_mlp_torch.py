"""Rung 2 ported to PyTorch, with shared character features built in.

WHAT PYTORCH REPLACES, piece by piece -- nothing here is conceptually new:

    tensor            a numpy array that can live on the GPU
    autograd          records every forward operation, then applies the chain
                      rule backwards automatically: the gradients we have been
                      deriving by hand since rung 1. Checked below against
                      central differences, the exact ritual as always.
    nn.Embedding      the row-lookup W[ids] we have now built three times
    nn.Linear         x @ W + b
    F.cross_entropy   softmax + pick the true char + negative log, fused
    torch.optim.Adam  the m/v update rule traced by hand in demo_adam_3x3x3.py
    mps device        the Mac's GPU via Metal, float32

THE ONE NEW ARCHITECTURAL IDEA: the numpy MLP gave every
(character, distance) pair its own private 256-wide row. Here every character
gets ONE shared vector of --emb features, reused at every distance. With 5
features per char and 10 chars that is 50 inputs -> 50x256. That shared table
is called an EMBEDDING. With V=68 the saving is modest; with a 50,000-token
vocabulary it is the difference between possible and not. Sharing also means
whatever is learned about a character at distance 1 transfers to distance 4.

    .venv/bin/python build_mlp_torch.py                          # ctx 4, emb 24, H 256
    .venv/bin/python build_mlp_torch.py --ctx 8 --steps 30000    # wider AND longer
    .venv/bin/python build_mlp_torch.py --emb 5                  # the 5-feature version
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from build_charpos_model import CAP, story_positions
from prep_stories import load_corpus


class MLP(nn.Module):
    def __init__(self, V, k, E, H, n_pos, layers=1):
        super().__init__()
        self.char_emb = nn.Embedding(V, E)       # ONE table, shared by all k slots
        self.pos_emb = nn.Embedding(n_pos, E)
        self.fc1 = nn.Linear((k + 1) * E, H)
        self.mid = nn.ModuleList(nn.Linear(H, H) for _ in range(layers - 1))
        self.fc2 = nn.Linear(H, V)

    def forward(self, chars, pos):               # chars (B, k) ints, pos (B,) ints
        x = self.char_emb(chars).flatten(1)      # (B, k, E) -> (B, k*E)
        x = torch.cat([x, self.pos_emb(pos)], 1) # append position features
        x = torch.relu(self.fc1(x))
        for m in self.mid:                       # extra hidden layers, if any
            x = torch.relu(m(x))
        return self.fc2(x)


def make_features(ids, k):
    """chars[:, d] = the character (d+1) back; plus position and target."""
    pos = np.minimum(story_positions(ids), CAP)
    L = len(ids)
    chars = np.stack([ids[k - d:L - d].astype(np.int64) for d in range(1, k + 1)], 1)
    return chars, pos[k:], ids[k:].astype(np.int64)


def evaluate(model, chars, pos, nxt, batch=1 << 16):
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for s in range(0, len(nxt), batch):
            logits = model(chars[s:s + batch], pos[s:s + batch])
            tot += F.cross_entropy(logits, nxt[s:s + batch], reduction="sum").item()
    model.train()
    return tot / len(nxt)


def autograd_check(V, k, E, H, n_pos, L, chars, pos, nxt, eps=1e-6):
    """Trust, then verify: autograd's gradient vs nudging weights by hand."""
    m = MLP(V, k, E, H, n_pos, L).double()
    F.cross_entropy(m(chars, pos), nxt).backward()
    rng = np.random.default_rng(0)
    worst = 0.0
    for p in m.parameters():
        flat, grad = p.data.view(-1), p.grad.view(-1)
        for _ in range(2):
            i = int(rng.integers(len(flat)))
            orig = flat[i].item()
            with torch.no_grad():
                flat[i] = orig + eps
                lp = F.cross_entropy(m(chars, pos), nxt).item()
                flat[i] = orig - eps
                lm = F.cross_entropy(m(chars, pos), nxt).item()
                flat[i] = orig
            num, ana = (lp - lm) / (2 * eps), grad[i].item()
            worst = max(worst, abs(num - ana) / max(1e-12, abs(num) + abs(ana)))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=4, help="characters of context")
    ap.add_argument("--emb", type=int, default=24, help="features per character")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=1, help="hidden layers (1 = the original)")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="stories_data/char",
                    help="corpus prefix: stories_data/char, stories_data/char_big, enwik8_data/char")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    k, E, H, L = args.ctx, args.emb, args.hidden, args.layers

    dev = ("mps" if torch.backends.mps.is_available() else "cpu") \
        if args.device == "auto" else args.device
    torch.manual_seed(args.seed)
    train, val, itos = load_corpus(args.data)
    V, n_pos = len(itos), CAP + 1
    print(f"corpus {args.data}: {len(train):,} train / {len(val):,} val chars, vocab {V}")

    # training context windows are gathered on the fly from the raw id array, so
    # corpus size is bounded by RAM for the ids, not by an (N, k) context matrix
    pos_tr = np.minimum(story_positions(train), CAP).astype(np.int64)
    c_va, p_va, x_va = make_features(val, k)         # val is small: materialised

    # the same verification ritual as every rung, before trusting autograd
    bi = np.random.default_rng(0).integers(k, len(train), 256)
    cb = np.stack([train[bi - d].astype(np.int64) for d in range(1, k + 1)], 1)
    err = autograd_check(V, k, E, H, n_pos, L,
                         torch.from_numpy(cb), torch.from_numpy(pos_tr[bi]),
                         torch.from_numpy(train[bi].astype(np.int64)))
    model = MLP(V, k, E, H, n_pos, L).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"device {dev}, ctx {k}, {E} features/char, hidden {H} x{L}: {n_par:,} parameters")
    print(f"autograd vs numerical gradient: {err:.2e} "
          f"{'OK' if err < 1e-5 else 'FAILED'}\n")

    to = lambda a: torch.from_numpy(a).to(dev)
    ids_t, pos_t = to(train.astype(np.int64)), to(pos_tr)
    c_va, p_va, x_va = to(c_va), to(p_va), to(x_va)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t0 = time.time()
    for step in range(args.steps + 1):
        lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.randint(k, len(ids_t), (args.batch_size,), device=dev)
        chars = torch.stack([ids_t[idx - d] for d in range(1, k + 1)], 1)
        loss = F.cross_entropy(model(chars, pos_t[idx]), ids_t[idx])
        opt.zero_grad()
        loss.backward()          # every gradient in the model, one call
        opt.step()               # the Adam update, all parameters
        if step % (args.steps // 4) == 0 or step == args.steps:
            va = evaluate(model, c_va, p_va, x_va)
            print(f"step {step:>6}  lr {lr:8.5f}  train {loss.item():.4f}  "
                  f"val {va:.4f}  ppl {math.exp(va):.2f}")
    print(f"{args.steps} steps in {time.time() - t0:.1f}s")

    suffix = f"_l{L}" if L > 1 else ""
    dtag = "" if args.data == "stories_data/char" else "_" + Path(args.data).parts[0].split("_")[0] + Path(args.data).name.replace("char", "")
    out = Path(args.out or f"models/mlp_torch{dtag}_ctx{k}_e{E}_h{H}{suffix}.pt")
    out.parent.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "V": V, "k": k, "E": E, "H": H,
                "layers": L, "n_pos": n_pos, "steps": args.steps, "lr": args.lr,
                "data": args.data}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
