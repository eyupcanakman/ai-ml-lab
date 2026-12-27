"""Poke at the base-V packing from count_lm.py until it stops feeling like a trick.

    .venv/bin/python demo_packing.py

Nothing here is used in training. It exists to make four claims checkable:
  1. packing a context into one integer is just writing a number in base V
  2. it is reversible, so no information is lost and nothing collides
  3. reshape(-1, V) is free, because `ctx * V + nxt` IS numpy's own row-major layout
  4. the table size V^(order+1) is forced by the problem, not by this encoding
"""
import json

import numpy as np

itos = json.load(open("stories_data/char_meta.json"))["itos"]
stoi = {c: i for i, c in enumerate(itos)}
V = len(itos)
print(f"vocabulary V = {V}\n")

# ---- 1 & 2: pack and unpack -------------------------------------------------------
print("PACK: build the index one character at a time, Horner style")
for s in ["th", "qu", "he", "the"]:
    idx = 0
    for c in s:
        idx = idx * V + stoi[c]
        print(f"    saw {c!r:4s} -> idx = idx*{V} + {stoi[c]:2d} = {idx}")
    # unpack: peel digits off the right, exactly like reading a decimal number backwards
    back, tmp = "", idx
    for _ in range(len(s)):
        back, tmp = itos[tmp % V] + back, tmp // V
    print(f"  {s!r} -> {idx}, unpacks back to {back!r}  {'OK' if back == s else 'BROKEN'}\n")

# ---- 3: reshape is free -----------------------------------------------------------
print("RESHAPE: `ctx * V + nxt` is the same formula numpy uses internally")
A = np.arange(V * V).reshape(V, V)          # A[r][c] happens to equal r*V + c
ctx, nxt = stoi["t"], stoi["h"]
flat = ctx * V + nxt
print(f"    context {'t'!r} = {ctx}, next {'h'!r} = {nxt}")
print(f"    flat index          ctx*V + nxt = {flat}")
print(f"    A.reshape(-1)[{flat}]        = {A.reshape(-1)[flat]}")
print(f"    A[{ctx}][{nxt}]                  = {A[ctx][nxt]}")
print(f"    same value: {A.reshape(-1)[flat] == A[ctx][nxt]}   "
      f"shares memory (no copy): {np.shares_memory(A, A.reshape(-1))}\n")

# ---- bincount on a size you can count by hand -------------------------------------
print("BINCOUNT: out[k] = how many times the value k appeared")
x = np.array([2, 5, 2, 2, 0])
print(f"    x = {x.tolist()}")
print(f"    np.bincount(x, minlength=8) = {np.bincount(x, minlength=8).tolist()}")
print("                                    ^        ^           ^")
print("                                  one 0   three 2s     one 5")
print("    minlength forces a slot for every possible value, including the zeros.")
print("    Without it the array would stop at the largest value actually seen and")
print("    the reshape would fail -- and those zeros are exactly what smoothing fixes.\n")

# ---- 4: the explosion is forced, not chosen ---------------------------------------
n_obs = len(np.load("stories_data/char_train.npy"))
print(f"EXPLOSION: one cell per (context, next) pair, against {n_obs:,} observations\n")
print(f"  {'order':>5} {'digits':>7} {'cells':>20} {'memory':>10} {'obs/cell':>10}")
for order in range(1, 7):
    cells = V ** (order + 1)
    mem = cells * 8
    unit = (f"{mem/1e3:.0f} KB" if mem < 1e6 else f"{mem/1e6:.1f} MB" if mem < 1e9
            else f"{mem/1e9:.1f} GB" if mem < 1e12 else f"{mem/1e12:.1f} TB")
    print(f"  {order:>5} {order+1:>7} {cells:>20,} {unit:>10} {n_obs/cells:>10.4f}"
          f"{'   <- refused' if mem > 1.6e9 else ''}")
print("\n  Each extra character of context adds one base-68 digit, so cells x68 while")
print("  the evidence stays at 17M. Order 3 already has more cells than observations.")
