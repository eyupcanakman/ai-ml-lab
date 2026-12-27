"""Rung 1: the neural bigram. The same model as rung 0, LEARNED instead of counted.

Rung 0 got the answer by tallying. This rung throws that away and reaches the same
answer by gradient descent, which is a strictly worse way to solve THIS problem and the
only way to solve the problems above it.

    counting:          one pass over the data, exact optimum, no hyperparameters
    gradient descent:  thousands of passes, approximate, needs a learning rate

So the point is not the result. The point is that the machinery generalises: counting
dies at order 4 (11.6 GB of table, 99% of it empty), while gradient descent does not
care how the logits were produced. Everything from rung 2 onward changes only the line
that computes the logits. This file exists to prove that line is correct while the model
is still simple enough to check against a known answer.

Written in NumPy with hand-derived gradients, same as train_classifier.py on CIFAR, and
gradient-checked against numerical differences for the same reason.

    python train_bigram.py
    python train_bigram.py --steps 20000 --lr 8
    python train_bigram.py --weight-decay 0.01
"""
import argparse
import math
import time

import numpy as np

from count_lm import contexts, sample, story_start
from prep_stories import load_corpus


def forward(W, ctx, nxt):
    """logits -> softmax -> cross-entropy, and the gradient dL/dW.

    THE MODEL IS ONE LINE: logits = W[ctx].

    That looks like table lookup, not a neural network, and it is both. Feeding a
    one-hot vector through a linear layer picks out one row of the weight matrix:

        onehot(4) @ W  =  [0,0,0,0,1,0,...] @ W  =  W[4]

    so an embedding lookup IS a linear layer whose input is one-hot, just skipping the
    multiply-by-zero. That equivalence is why the backward pass below is the ordinary
    gradient of a matmul, and it is asserted in check_equivalence().
    """
    B = len(nxt)
    logits = W[ctx]                                    # (B, V)

    # Subtract the row max before exponentiating. Mathematically a no-op (softmax is
    # shift-invariant), numerically essential: exp(800) is inf, exp(0) is 1.
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(1, keepdims=True)                    # (B, V) predicted distribution
    loss = -np.log(p[np.arange(B), nxt]).mean()

    # THE GRADIENT OF SOFTMAX + CROSS-ENTROPY, which collapses to a subtraction:
    #
    #     dL/dlogits = predicted - actual
    #
    # The softmax Jacobian and the log in the loss cancel almost everything. Read it as
    # "push down whatever you predicted, push up the character that actually occurred",
    # and note it is zero exactly when the prediction is already right.
    dlogits = p
    dlogits[np.arange(B), nxt] -= 1.0
    dlogits /= B

    # Backward through the lookup. Every example touched exactly one row of W, so each
    # row accumulates the gradients of the examples that used it. Written as the matmul
    # backward it is onehot.T @ dlogits, which BLAS does far faster than a scatter loop.
    oh = np.zeros((B, W.shape[0]))
    oh[np.arange(B), ctx] = 1.0
    dW = oh.T @ dlogits
    return loss, dW


def check_equivalence(W, ctx, V):
    """Assert that the lookup and the one-hot matmul really are the same operation."""
    oh = np.zeros((len(ctx), V))
    oh[np.arange(len(ctx)), ctx] = 1.0
    assert np.allclose(W[ctx], oh @ W), "embedding lookup != one-hot matmul"


def grad_check(W, ctx, nxt, rng, n=10, eps=1e-5):
    """Nudge one weight, see if the loss moves by the amount the gradient predicted.

    The gradient above was derived by hand, so it gets verified by hand, exactly like
    every layer in the CIFAR project. A relative error near 1e-9 means the derivation is
    right; anything above ~1e-5 means it is not.
    """
    _, dW = forward(W.copy(), ctx, nxt)
    worst = 0.0
    live = np.unique(ctx)                  # only rows this batch actually touched
    for _ in range(n):
        i, j = int(rng.choice(live)), int(rng.integers(W.shape[1]))
        Wp, Wm = W.copy(), W.copy()
        Wp[i, j] += eps
        Wm[i, j] -= eps
        num = (forward(Wp, ctx, nxt)[0] - forward(Wm, ctx, nxt)[0]) / (2 * eps)
        ana = dW[i, j]
        worst = max(worst, abs(num - ana) / max(1e-12, abs(num) + abs(ana)))
    return worst


def evaluate(W, ids, V, order=1, batch=1 << 20):
    ctx, nxt = contexts(ids, V, order)
    tot, n = 0.0, 0
    for s in range(0, len(nxt), batch):     # chunked so the (B,V) array stays small
        c, x = ctx[s:s + batch], nxt[s:s + batch]
        z = W[c] - W[c].max(1, keepdims=True)
        tot += (np.log(np.exp(z).sum(1)) - z[np.arange(len(x)), x]).sum()
        n += len(x)
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=0.0,
                    help="0 = pick the default for the chosen optimiser. The SGD default "
                         "of 200 looks absurd and is not: the gradient for a row is "
                         "divided by the whole batch size but only the examples using "
                         "that context contribute to it, so a context occurring 0.01%% of "
                         "the time gets an effective learning rate of 0.0001 * lr")
    ap.add_argument("--opt", default="sgd", choices=["sgd", "adam"])
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=2)
    args = ap.parse_args()

    train, val, itos = load_corpus()
    V = len(itos)
    rng = np.random.default_rng(args.seed)
    ctx_tr, nxt_tr = contexts(train, V, 1)

    # ---- the reference answer, from rung 0 -------------------------------------------
    N = np.bincount(ctx_tr * V + nxt_tr, minlength=V * V).reshape(V, V)
    Pc = N + 0.01
    Pc = Pc / Pc.sum(1, keepdims=True)
    count_val = -np.log(Pc[contexts(val, V, 1)[0], contexts(val, V, 1)[1]]).mean()
    print(f"rung 0 reference: counting gives val loss {count_val:.4f} "
          f"(ppl {math.exp(count_val):.2f}) in ONE pass\n")

    # ---- correctness before speed ----------------------------------------------------
    W = rng.normal(0, 0.1, (V, V))
    b = rng.integers(0, len(nxt_tr), 512)
    check_equivalence(W, ctx_tr[b], V)
    err = grad_check(W, ctx_tr[b], nxt_tr[b], rng)
    print(f"lookup == one-hot matmul: OK")
    print(f"gradient check: worst relative error {err:.2e} "
          f"{'OK' if err < 1e-5 else 'FAILED'}\n")

    # ---- train -----------------------------------------------------------------------
    # W starts at zeros, so every logit is 0, so softmax is uniform, so the first loss is
    # exactly log(V). That is a free sanity check on the whole forward pass.
    W = np.zeros((V, V))
    print(f"loss at init: {forward(W, ctx_tr[:4096], nxt_tr[:4096])[0]:.4f}  "
          f"(log({V}) = {math.log(V):.4f}, uniform as expected)\n")
    base_lr = args.lr or (3.0 if args.opt == "adam" else 200.0)
    print(f"optimiser {args.opt}, lr {base_lr}")
    print(f"{'step':>7} {'lr':>6} {'train':>8} {'val':>8} {'ppl':>7} {'vs count':>9}")
    t0 = time.time()
    m, v = np.zeros_like(W), np.zeros_like(W)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for step in range(args.steps + 1):
        idx = rng.integers(0, len(nxt_tr), args.batch_size)
        loss, dW = forward(W, ctx_tr[idx], nxt_tr[idx])
        lr = base_lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))   # cosine to 0
        # Weight decay pulls every logit toward 0, i.e. toward a uniform prediction. It
        # is this rung's answer to smoothing, though not the same function: smoothing
        # adds pseudo-counts, decay shrinks log-odds.
        dW = dW + args.weight_decay * W
        if args.opt == "sgd":
            W -= lr * dW
        else:
            # Adam divides every weight's step by the running size of its own gradient,
            # so the step is roughly +/- lr no matter how large or small the gradient is.
            #
            # MEASURED: that LOSES here, and badly. Best Adam (lr 3) lands +0.0385 from
            # the counted answer where SGD (lr 600) lands +0.0003. Two reasons, and both
            # are specific to this rung rather than general facts about Adam:
            #   - Bounding the step at ~lr bounds total travel at lr*steps. These weights
            #     must reach logits spanning ~14 units (P from 0.999 down to 1e-6), and
            #     Adam cannot cover that in 8000 noisy steps at any stable lr.
            #   - The problem is convex and every row has the same curvature shape, so
            #     there is no ill-conditioning for Adam's adaptivity to fix. It is paying
            #     a cost for a service this problem does not need.
            # Keep the option: the comparison is the lesson. Adam is not free accuracy.
            m = b1 * m + (1 - b1) * dW
            v = b2 * v + (1 - b2) * dW * dW
            mh = m / (1 - b1 ** (step + 1))          # de-bias: m starts at 0 and lags
            vh = v / (1 - b2 ** (step + 1))
            W -= lr * mh / (np.sqrt(vh) + eps)
        if step % (args.steps // 10) == 0 or step == args.steps:
            v = evaluate(W, val, V)
            print(f"{step:>7} {lr:6.3f} {loss:8.4f} {v:8.4f} {math.exp(v):7.2f} "
                  f"{v - count_val:+9.4f}")
    print(f"\n{args.steps} steps in {time.time() - t0:.1f}s")

    # ---- did gradient descent rediscover the count table? ----------------------------
    z = W - W.max(1, keepdims=True)
    Pn = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    rows = N.sum(1)
    common = rows > 10000
    print(f"\nlearned distribution vs counted distribution, max |difference| per row:")
    print(f"  contexts seen >10,000 times ({common.sum():2d} rows): "
          f"{np.abs(Pn - Pc)[common].max():.5f}")
    print(f"  contexts seen <10,000 times ({(~common).sum():2d} rows): "
          f"{np.abs(Pn - Pc)[~common].max():.5f}")
    print("  Rare rows lag, and it costs almost nothing: they are rare, so they barely")
    print("  enter the average. The entire residual gap to counting lives in rows that")
    print("  the objective hardly weighs. Counting had no such asymmetry -- it saw every")
    print("  example exactly once, at full weight, in one pass.")

    print(f"\n{'context':>9}  {'counted':>34}  {'learned':>34}")
    for c in " qth":
        i = itos.index(c)
        top = Pc[i].argsort()[::-1][:4]
        f = lambda P: " ".join(f"{itos[j]!r}{100 * P[i][j]:5.1f}%" for j in top)
        print(f"  after {c!r:2s}  {f(Pc):>34}  {f(Pn):>34}")

    for k in range(args.samples):
        s = sample(Pn, itos, V, 1, story_start(train, V, 1, rng), rng)
        print(f"\n[{k}] {s[:300]}")


if __name__ == "__main__":
    main()
