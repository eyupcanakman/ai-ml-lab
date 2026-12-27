"""Rung 2: a hidden layer between the features and the 68 outputs.

Forward pass, per example -- same features as the additive model, one new step:

    pre    = W1[c-1] + W1[68 + c-2] + ... + W1[K*68 + pos] + b1     (H numbers)
    hidden = relu(pre)                                              (H numbers)
    logits = hidden @ W2 + b2                                       (68 numbers)

Remove the relu and set H=68, W2=identity, and this IS the additive model. The
relu is the entire upgrade, because it makes AND-gates expressible: a hidden
unit whose W1 rows give +v for "'h' one back" and +v for "'t' two back" with
bias -1.5v fires only when BOTH hold -- a 'th' detector. No sum of per-feature
logits can do that, and the additive experiments priced that gap at ~0.28 nats.

The backward pass is the CIFAR MLP's, feature-lookup edition:

    dlogits = predicted - actual                (unchanged since rung 1)
    dW2 = hidden.T @ dlogits                    (ordinary matmul gradient)
    dhidden = dlogits @ W2.T, zeroed where pre < 0     (relu gate)
    dW1 = one-hot.T @ dhidden per feature block (rung 1's lookup gradient, again)

W1 stays tiny (340 x H at ctx 4) because features are per-character, so the
dense one-hot trick from rung 1 works here -- no sparse scatter needed.

    .venv/bin/python build_mlp_model.py                     # ctx 4 + pos, H 256
    .venv/bin/python build_mlp_model.py --ctx 2 --no-pos    # trigram's exact info
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np

from build_additive_model import features
from build_charpos_model import CAP
from prep_stories import load_corpus


def net(params, V, chars, p, use_pos):
    W1, b1, W2, b2 = params
    pre = W1[chars[0]].copy()
    for d in range(1, len(chars)):
        pre += W1[d * V + chars[d]]
    if use_pos:
        pre += W1[len(chars) * V + p]
    pre += b1
    hidden = np.maximum(pre, 0.0)
    return pre, hidden, hidden @ W2 + b2


def loss_and_grads(params, V, chars, p, nxt, use_pos):
    W1, b1, W2, b2 = params
    B, k = len(nxt), len(chars)
    pre, hidden, logits = net(params, V, chars, p, use_pos)
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    pr = e / e.sum(1, keepdims=True)
    loss = -np.log(pr[np.arange(B), nxt]).mean()

    dlog = pr
    dlog[np.arange(B), nxt] -= 1.0
    dlog /= B
    dW2 = hidden.T @ dlog
    db2 = dlog.sum(0)
    dh = (dlog @ W2.T) * (pre > 0)              # relu passes gradient only where it fired
    db1 = dh.sum(0)
    dW1 = np.zeros_like(W1)
    for d in range(k):
        oh = np.zeros((B, V))
        oh[np.arange(B), chars[d]] = 1.0
        dW1[d * V:(d + 1) * V] = oh.T @ dh
    if use_pos:
        oh = np.zeros((B, CAP + 1))
        oh[np.arange(B), p] = 1.0
        dW1[k * V:k * V + CAP + 1] = oh.T @ dh
    return loss, [dW1, db1, dW2, db2]


def evaluate(params, V, ids, k, use_pos=True, batch=1 << 18):
    chars, p, nxt = features(ids, k)
    tot = 0.0
    for s in range(0, len(nxt), batch):
        _, _, logits = net(params, V, [c[s:s + batch] for c in chars],
                           p[s:s + batch], use_pos)
        z = logits - logits.max(1, keepdims=True)
        xx = nxt[s:s + batch]
        tot += (np.log(np.exp(z).sum(1)) - z[np.arange(len(xx)), xx]).sum()
    return tot / len(nxt)


def grad_check(params, V, chars, p, nxt, rng, use_pos, eps=1e-5):
    _, grads = loss_and_grads(params, V, chars, p, nxt, use_pos)
    used = np.unique(np.concatenate(
        [d * V + chars[d] for d in range(len(chars))]
        + ([len(chars) * V + p] if use_pos else [])))
    worst = 0.0
    for t, (P, G) in enumerate(zip(params, grads)):
        for _ in range(3):
            if t == 0:                            # W1: probe rows the batch touched
                idx = (int(rng.choice(used)), int(rng.integers(P.shape[1])))
            else:
                idx = tuple(int(rng.integers(s)) for s in P.shape)
            orig = P[idx]
            P[idx] = orig + eps
            lp = loss_and_grads(params, V, chars, p, nxt, use_pos)[0]
            P[idx] = orig - eps
            lm = loss_and_grads(params, V, chars, p, nxt, use_pos)[0]
            P[idx] = orig
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(num - G[idx]) / max(1e-12, abs(num) + abs(G[idx])))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=0.0, help="0 = optimiser default")
    ap.add_argument("--opt", default="sgd", choices=["sgd", "adam"])
    ap.add_argument("--no-pos", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    use_pos, k, H = not args.no_pos, args.ctx, args.hidden

    train, val, itos = load_corpus()
    V = len(itos)
    rng = np.random.default_rng(args.seed)
    chars, p, nxt = features(train, k)
    rows = k * V + (CAP + 1 if use_pos else 0)
    n_par = rows * H + H + H * V + V
    print(f"W1 {rows}x{H}, W2 {H}x{V}: {n_par:,} parameters")

    b = rng.integers(0, len(nxt), 256)
    fan_in = k + int(use_pos)
    rnd = [rng.normal(0, fan_in ** -0.5, (rows, H)), rng.normal(0, 0.1, H),
           rng.normal(0, (2 / H) ** 0.5, (H, V)), rng.normal(0, 0.1, V)]
    err = grad_check(rnd, V, [c[b] for c in chars], p[b], nxt[b], rng, use_pos)
    print(f"gradient check (2 layers + relu): {err:.2e} "
          f"{'OK' if err < 1e-5 else 'FAILED'}")

    # W2, b2 start at zero -> logits all zero -> first loss is exactly log(V).
    # W1 random so hidden units differ; W2 learns to read them, then W1 refines.
    params = [rng.normal(0, fan_in ** -0.5, (rows, H)), np.zeros(H),
              np.zeros((H, V)), np.zeros(V)]
    base_lr = args.lr or (0.01 if args.opt == "adam" else 10.0)
    print(f"optimiser {args.opt}, lr {base_lr}\n")
    m = [np.zeros_like(P) for P in params]
    v = [np.zeros_like(P) for P in params]
    b1_, b2_, eps_ = 0.9, 0.999, 1e-8
    t0 = time.time()
    for step in range(args.steps + 1):
        idx = rng.integers(0, len(nxt), args.batch_size)
        loss, grads = loss_and_grads(params, V, [c[idx] for c in chars],
                                     p[idx], nxt[idx], use_pos)
        lr = base_lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for i, (P, G) in enumerate(zip(params, grads)):
            if args.opt == "sgd":
                P -= lr * G
            else:
                m[i] = b1_ * m[i] + (1 - b1_) * G
                v[i] = b2_ * v[i] + (1 - b2_) * G * G
                mh = m[i] / (1 - b1_ ** (step + 1))
                vh = v[i] / (1 - b2_ ** (step + 1))
                P -= lr * mh / (np.sqrt(vh) + eps_)
        if step % (args.steps // 4) == 0 or step == args.steps:
            va = evaluate(params, V, val, k, use_pos)
            print(f"step {step:>6}  lr {lr:8.4f}  train {loss:.4f}  "
                  f"val {va:.4f}  ppl {math.exp(va):.2f}")
    print(f"{args.steps} steps in {time.time() - t0:.1f}s")

    out = Path(args.out or f"models/mlp_ctx{k}{'' if use_pos else '_nopos'}_h{H}.npz")
    out.parent.mkdir(exist_ok=True)
    np.savez(out, W1=params[0], b1=params[1], W2=params[2], b2=params[3],
             k=k, H=H, use_pos=use_pos, cap=CAP, steps=args.steps,
             lr=base_lr, opt=args.opt, seed=args.seed)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
