"""Adam on a complete, fully-printable network: 3 inputs -> 3 hidden -> 3 outputs.

    .venv/bin/python demo_adam_3x3x3.py

DEFINITIONS FIRST
  model    next-char predictor on the 3-letter corpus "bananabanana".
           vocabulary a, b, n. One-hot of the previous char (3 numbers) ->
           W1 (3x3) -> relu -> hidden (3 numbers) -> W2 (3x3) -> logits (3).
           18 weights total. Same architecture as rung 2, shrunk.
  batch    ALL 11 (prev, next) pairs of the corpus, every step. No sampling,
           so gradients are deterministic and every number below reproduces.
  g        gradient of the loss for one weight this step
  m, v     that weight's OWN running averages: m of g (direction, sign kept),
           v of g^2 (size, sign squared away). 18 weights = 18 private (m, v).
  m_hat    m / (1 - 0.9^t): undoes the start-at-zero shrinkage. Same for v_hat.
  step     what Adam moves the weight: lr * m_hat / sqrt(v_hat), lr = 0.05
  t        step number, starting at 1
"""
import numpy as np

itos = ["a", "b", "n"]
stoi = {c: i for i, c in enumerate(itos)}
text = "bananabanana"
ctx = np.array([stoi[c] for c in text[:-1]])
nxt = np.array([stoi[c] for c in text[1:]])
V = H = 3
B1, B2, EPS, LR = 0.9, 0.999, 1e-8, 0.05

print(f'corpus "{text}": {len(nxt)} pairs')
cnt = np.zeros((V, V))
for c, n in zip(ctx, nxt):
    cnt[c, n] += 1
print("counted targets (rung 0 on this corpus):")
for i, c in enumerate(itos):
    tgt = "  ".join(f"P({itos[j]}|{c})={cnt[i, j] / cnt[i].sum():.2f}"
                    for j in range(V) if cnt[i, j])
    print(f"  after '{c}' ({int(cnt[i].sum())} pairs):  {tgt}")

rng = np.random.default_rng(0)
W1 = rng.normal(0, 0.5, (V, H))
W2 = rng.normal(0, 0.5, (H, V))


def forward_backward(W1, W2):
    X = np.eye(V)[ctx]                       # one-hot previous chars, (11, 3)
    pre = X @ W1
    h = np.maximum(pre, 0.0)
    logits = h @ W2
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(1, keepdims=True)
    n = len(nxt)
    loss = -np.log(p[np.arange(n), nxt]).mean()
    d = p
    d[np.arange(n), nxt] -= 1.0
    d /= n
    dW2 = h.T @ d
    dh = (d @ W2.T) * (pre > 0)
    dW1 = X.T @ dh
    return loss, dW1, dW2


def show(name, M, rows, cols):
    print(f"  {name:<28}      " + "   ".join(f"{c:>7}" for c in cols))
    for r, row in zip(rows, M):
        print(f"  {'':<28}{r:>4}  " + "   ".join(f"{x:>7.4f}" for x in row))


# ---- step 1, everything printed ---------------------------------------------------
print("\nSTEP 1 (t=1). Gradients from the full batch:")
loss, dW1, dW2 = forward_backward(W1, W2)
hid = [f"h{i}" for i in range(H)]
show("dW1  (g for each W1 weight)", dW1, itos, hid)
show("dW2  (g for each W2 weight)", dW2, hid, itos)

m2 = (1 - B1) * dW2
v2 = (1 - B2) * dW2 * dW2
mh, vh = m2 / (1 - B1), v2 / (1 - B2)
step = LR * mh / (np.sqrt(vh) + EPS)
print("\n  Adam state for W2 after seeing this one gradient:")
show("m_hat = m/(1-0.9^1) = g", mh, hid, itos)
show("v_hat = g^2", vh, hid, itos)
show("step = lr*m_hat/sqrt(v_hat)", step, hid, itos)
print("  At t=1 every step is EXACTLY +/-lr (0.05): m_hat/sqrt(v_hat) = g/|g| = the")
print("  sign of g. Adam's first move ignores gradient size completely -- compare")
print("  the dW2 entries above, spanning ~100x, all mapped to the same 0.05.\n")

# ---- steps 1-5 for the biggest and smallest W2 gradient ---------------------------
big = np.unravel_index(np.argmax(np.abs(dW2)), dW2.shape)
nz = np.abs(dW2) + (np.abs(dW2) < 1e-12)
small = np.unravel_index(np.argmin(nz), dW2.shape)
print(f"STEPS 1-5, two W2 weights: BIG = W2[{hid[big[0]]},{itos[big[1]]}] "
      f"(|g| {abs(dW2[big]):.4f}), SMALL = W2[{hid[small[0]]},{itos[small[1]]}] "
      f"(|g| {abs(dW2[small]):.4f})")
print(f"  {'t':>2}   {'g BIG':>8} {'step BIG':>9}   {'g SMALL':>8} {'step SMALL':>10}")
w1c, w2c = W1.copy(), W2.copy()
m1, v1 = np.zeros_like(w1c), np.zeros_like(w1c)
m2, v2 = np.zeros_like(w2c), np.zeros_like(w2c)
for t in range(1, 6):
    loss, g1, g2 = forward_backward(w1c, w2c)
    m1, v1 = B1 * m1 + (1 - B1) * g1, B2 * v1 + (1 - B2) * g1 * g1
    m2, v2 = B1 * m2 + (1 - B1) * g2, B2 * v2 + (1 - B2) * g2 * g2
    s1 = LR * (m1 / (1 - B1 ** t)) / (np.sqrt(v1 / (1 - B2 ** t)) + EPS)
    s2 = LR * (m2 / (1 - B1 ** t)) / (np.sqrt(v2 / (1 - B2 ** t)) + EPS)
    print(f"  {t:>2}   {g2[big]:>8.4f} {-s2[big]:>9.4f}   "
          f"{g2[small]:>8.4f} {-s2[small]:>10.4f}")
    w1c -= s1
    w2c -= s2
print("  (step shown with its sign as applied: weight = weight - lr*m_hat/sqrt(v_hat))")
print("  100x apart in gradient, near-identical step sizes: each weight is measured")
print("  against its OWN v.\n")

# ---- train to the end -------------------------------------------------------------
print("TRAINING 400 steps, full batch, Adam lr 0.05:")
m1, v1 = np.zeros_like(W1), np.zeros_like(W1)
m2, v2 = np.zeros_like(W2), np.zeros_like(W2)
for t in range(1, 401):
    loss, g1, g2 = forward_backward(W1, W2)
    m1, v1 = B1 * m1 + (1 - B1) * g1, B2 * v1 + (1 - B2) * g1 * g1
    m2, v2 = B1 * m2 + (1 - B1) * g2, B2 * v2 + (1 - B2) * g2 * g2
    W1 -= LR * (m1 / (1 - B1 ** t)) / (np.sqrt(v1 / (1 - B2 ** t)) + EPS)
    W2 -= LR * (m2 / (1 - B1 ** t)) / (np.sqrt(v2 / (1 - B2 ** t)) + EPS)
    if t in (1, 100, 200, 400):
        print(f"  step {t:>3}  loss {loss:.4f}")

print("\nlearned P(next|char) vs counted:")
for i, c in enumerate(itos):
    pre = np.maximum(np.eye(V)[i] @ W1, 0)
    z = pre @ W2
    p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    learned = "  ".join(f"{itos[j]} {p[j]:.3f}" for j in range(V))
    counted = "  ".join(f"{itos[j]} {cnt[i, j] / cnt[i].sum():.3f}" for j in range(V))
    print(f"  after '{c}':  learned  {learned}")
    print(f"  {'':>10}  counted  {counted}")
