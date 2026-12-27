"""Rung 0 shrunk until the WHOLE model fits on one screen.

    .venv/bin/python demo_rung0.py

Same functions as count_lm.py (imported, not copied), corpus of 40 characters.
The point: at order 1 there is no packing, no reshape trick, nothing clever.
The model is: tally adjacent pairs into a grid, divide each row by its sum.
Everything in count_lm.py beyond that is either scale (17M chars instead of
40), order>1 generalisation, or printing.
"""
import numpy as np

from count_lm import contexts, sample

text = "the cat sat. the dog sat. the cat ran. "
itos = ["."] + sorted(set(text) - {"."})   # '.' gets id 0, same job as SEP in the real corpus
stoi = {c: i for i, c in enumerate(itos)}
V = len(itos)
ids = np.array([stoi[c] for c in text], dtype=np.int64)

print(f"corpus ({len(text)} chars): {text!r}")
print(f"vocabulary V={V}: {''.join(itos)!r}")
print(f"as ids: {ids.tolist()}\n")

# ---- step 1: the training data is every adjacent pair -----------------------------
ctx, nxt = contexts(ids, V, 1)
# at order 1 contexts() does NOTHING clever -- prove it:
assert (ctx == ids[:-1]).all() and (nxt == ids[1:]).all()
print(f"STEP 1  slide a window of 2: {len(nxt)} pairs, each one a training example")
print("   " + " ".join(f"{itos[c]}{itos[n]}" for c, n in zip(ctx[:13], nxt[:13]))
      + " ...   ('th' 'he' 'e ' ' c' ...)\n")

# ---- step 2: the ENTIRE model is this grid ----------------------------------------
N = np.bincount(ctx * V + nxt, minlength=V * V).reshape(V, V)
print(f"STEP 2  tally them. N[row][col] = how often col followed row. THIS IS THE MODEL")
print("        " + "  ".join(f"{c:>2}" for c in itos))
for i, c in enumerate(itos):
    print(f"    {c:>2}  " + "  ".join(f"{n:>2}" if n else " ." for n in N[i]))
print()

# ---- step 3: rows -> probabilities, and the zero problem --------------------------
alpha = 0.1
P = (N + alpha) / (N + alpha).sum(1, keepdims=True)
i = stoi["c"]
print(f"STEP 3  divide each row by its sum -> P(next | current)")
print(f"    row 'c': counts {N[i].tolist()}")
print(f"    'c' was followed by 'a' {N[i, stoi['a']]}x and nothing else, so raw "
      f"P(a|c) = {N[i, stoi['a']]}/{N[i].sum()} = 1.00")
print(f"    but then P(o|c) = 0/2 = 0 exactly, and one zero makes a whole text")
print(f"    infinitely surprising. Add alpha={alpha} to every cell first:")
print(f"    P(a|c) = {P[i, stoi['a']]:.2f}   P(o|c) = {P[i, stoi['o']]:.3f}   (nonzero, tiny)\n")

# ---- step 4: scoring = add up the surprise, character by character -----------------
print(f"STEP 4  score text: each char costs -log2 P(char | previous) bits")
for s in ["the cat", "the dot"]:
    s_ids = np.array([stoi[c] for c in s], dtype=np.int64)
    c_s, n_s = contexts(s_ids, V, 1)
    bits = -np.log2(P[c_s, n_s])
    steps = "  ".join(f"{itos[c]}>{itos[n]} {b:4.1f}" for c, n, b in zip(c_s, n_s, bits))
    print(f"    {s!r}: {steps}   total {bits.sum():5.1f} bits")
print("    'the cat' is cheap (the model saw all of it). 'dot' is not: 'o'>'t'")
print("    never occurred, so only the alpha is speaking there. Averaged over a")
print("    whole corpus, this per-character bill IS the loss from count_lm.py.\n")

# ---- step 5: sampling = run the table in reverse -----------------------------------
print(f"STEP 5  generate: start somewhere, roll a die weighted by the row, feed the")
print(f"        result back in as the next context, stop at id 0 ('.')")
rng = np.random.default_rng(0)
for k in range(6):
    print(f"    [{k}] .{sample(P, itos, V, 1, stoi['.'], rng)}.")
print("\nThat is all of rung 0. count_lm.py = these 5 steps + order>1 + printing.")
