"""Rung 0: a language model built by counting. No neural network, no gradients, no training.

The whole model is one table:

        N[previous_character][next_character] = how many times that pair occurred

Normalise each row so it sums to 1 and you have P(next | previous), which is a complete,
working language model. You can score text with it and you can sample stories from it.

This exists for the same reason the nearest-centroid baseline existed before the linear
classifier: it establishes what the problem actually looks like, and it produces the
number every later rung has to beat. It also introduces three things that stay true for
every model above it:

  1. THE OBJECTIVE. Average negative log probability of the true next character. That is
     cross-entropy, the identical loss the CIFAR classifier used, just over V outputs
     instead of 10 and evaluated at every position instead of once per image.

  2. THE METRIC. exp(loss) is perplexity: how many equally-likely options the model is
     effectively choosing between at each step. Uniform guessing over 68 characters gives
     perplexity 68, so that is the ceiling. loss/ln(2) is bits per character, which is the
     standard number quoted for character-level models.

  3. OVERFITTING, ALREADY. An unsmoothed count table assigns probability exactly zero to
     any pair it never saw, so a single unseen pair in the held-out set makes the loss
     infinite. The fix (add a constant to every count) is a regulariser with a dose knob,
     and it behaves exactly like every regulariser tuned on CIFAR: it makes the
     training number worse and the held-out number better.

    python count_lm.py                 # bigram, the default
    python count_lm.py --order 2       # trigram: two characters of context
    python count_lm.py --order 3 --samples 5
"""
import argparse
import math

import numpy as np

from prep_stories import load_corpus


def contexts(ids, V, order):
    """Pack the `order` characters before each position into one base-V integer.

    A context of ('t','h') with V=68 becomes t*68 + h, a single number in [0, 68^2).
    That turns "look up a row for this multi-character context" into ordinary array
    indexing, and it is also exactly why the table explodes: one more character of
    context multiplies the number of rows by V.
    """
    L = len(ids)
    ctx = np.zeros(L - order, dtype=np.int64)
    for j in range(order):
        ctx = ctx * V + ids[j:L - order + j]
    return ctx, ids[order:].astype(np.int64)


def nll(P, ids, V, order):
    """Average negative log probability of the true next character, in nats."""
    ctx, nxt = contexts(ids, V, order)
    # Index first, THEN take the log: 17M lookups instead of logging the whole table.
    # errstate because log(0) is EXPECTED at alpha=0 and the resulting inf is the result
    # we want to display, not an accident to warn about.
    with np.errstate(divide="ignore"):
        return -np.log(P[ctx, nxt]).mean()


def sample(P, itos, V, order, ctx, rng, max_chars=1200):
    """Walk the table one character at a time, feeding each choice back in as context."""
    out = []
    for _ in range(max_chars):
        # Inverse-CDF sampling: draw u in [0,1) and find where it lands in the running
        # total of the row. A character with probability 0.3 owns 30% of that interval.
        u = rng.random()
        i = int(np.searchsorted(P[ctx].cumsum(), u))
        if i == 0:                      # the separator: this story is over
            break
        out.append(itos[i])
        ctx = (ctx * V + i) % (V ** order)      # slide the window, drop the oldest char
    return "".join(out)


def story_start(ids, V, order, rng):
    """A real story-opening context, taken from the corpus.

    Starting generation from an all-separator context would be wrong for order > 1: that
    combination essentially never occurs in training, so smoothing would leave it nearly
    uniform and the first few characters would be noise. Lifting a genuine boundary
    context from the data costs nothing and starts the model where it has evidence.
    """
    bounds = np.flatnonzero(ids == 0)
    p = int(rng.choice(bounds[bounds >= order - 1]))
    ctx = 0
    for j in range(order):
        ctx = ctx * V + int(ids[p - order + 1 + j])
    return ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, default=1, help="characters of context (1 = bigram)")
    ap.add_argument("--alpha", type=float, default=1.0, help="add-alpha smoothing dose")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-cells", type=int, default=200_000_000)
    ap.add_argument("--inspect", default="",
                    help="score this text character by character and show where the "
                         "model was surprised")
    args = ap.parse_args()

    train, val, itos = load_corpus()
    V = len(itos)
    rng = np.random.default_rng(args.seed)
    rows, cells = V ** args.order, V ** (args.order + 1)

    print(f"corpus     {len(train):,} train / {len(val):,} val characters, vocabulary {V}")
    print(f"order {args.order}    table is {rows:,} contexts x {V} = {cells:,} numbers "
          f"({cells * 8 / 1e6:.1f} MB)")
    if cells > args.max_cells:
        raise SystemExit(
            f"\nrefusing to allocate {cells:,} cells.\n"
            f"This is the point of the exercise: the table grows as V^(order+1), so each\n"
            f"extra character of context costs a factor of {V}. Order {args.order} needs\n"
            f"{cells * 8 / 1e9:.1f} GB and order {args.order + 1} would need "
            f"{cells * V * 8 / 1e9:.0f} GB. Counting cannot go deeper; the next rung must\n"
            f"learn a compressed representation of context instead of tabulating it.")

    # ---- the entire model: one pass of counting -------------------------------------
    ctx, nxt = contexts(train, V, args.order)
    N = np.bincount(ctx * V + nxt, minlength=cells).reshape(rows, V)

    seen_ctx = int((N.sum(1) > 0).sum())
    print(f"           {seen_ctx:,}/{rows:,} contexts ever occurred "
          f"({100 * seen_ctx / rows:.1f}%), {int((N > 0).sum()):,}/{cells:,} pairs "
          f"({100 * (N > 0).sum() / cells:.1f}%)")

    # ---- baselines that cost nothing and bound the result ---------------------------
    uni = N.sum(0) + args.alpha
    uni = uni / uni.sum()
    print(f"\nbaselines  uniform over {V}      loss {math.log(V):.4f}  "
          f"ppl {V:6.2f}  bpc {math.log(V) / math.log(2):.3f}")
    lu = -np.log(uni[val[args.order:].astype(np.int64)]).mean()
    print(f"           unigram (no context) loss {lu:.4f}  ppl {math.exp(lu):6.2f}  "
          f"bpc {lu / math.log(2):.3f}")

    # ---- smoothing sweep: the regularisation lesson, for free ------------------------
    print(f"\n{'alpha':>8}  {'train':>7}  {'val':>7}  {'val ppl':>8}  {'val bpc':>8}")
    for a in (0.0, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
        # invalid= as well as divide=: at alpha 0 a context that never occurred has a
        # row of all zeros, so 0/0 makes it nan rather than merely infinite. That is a
        # sharper failure than an unseen PAIR -- the row is not a distribution at all.
        with np.errstate(divide="ignore", invalid="ignore"):
            Pa = N + a
            Pa = Pa / Pa.sum(1, keepdims=True)
            tr, va = nll(Pa, train, V, args.order), nll(Pa, val, V, args.order)
        mark = "  <- " if a == args.alpha else ""
        if not math.isfinite(va):
            why = ("some held-out pair was never seen" if math.isfinite(tr)
                   else "some context was never seen at all")
            print(f"{a:8.3f}  {tr:7.4f}  {'undefined':>7}  {'':>8}  {'':>8}   {why}")
            continue
        print(f"{a:8.3f}  {tr:7.4f}  {va:7.4f}  {math.exp(va):8.2f}  "
              f"{va / math.log(2):8.3f}{mark}")

    P = N + args.alpha
    P = P / P.sum(1, keepdims=True)

    # ---- read the table with your eyes ----------------------------------------------
    if args.order == 1:
        print("\nwhat follows what (top 5, from the counts):")
        for c in " qtheZ":
            row = P[itos.index(c)]
            top = " ".join(f"{itos[i]!r}{100 * row[i]:5.1f}%" for i in row.argsort()[::-1][:5])
            print(f"  after {c!r:4s} -> {top}")

    # ---- score a specific string, character by character -----------------------------
    if args.inspect:
        ids = np.array([itos.index(c) for c in args.inspect], dtype=np.int64)
        ctx_i, nxt_i = contexts(ids, V, args.order)
        print(f"\nscoring {args.inspect!r} at order {args.order}\n")
        print(f"  {'context':>10}  {'next':>5}  {'P(next|ctx)':>12}  {'bits':>6}  "
              f"{'seen in train':>13}")
        total = 0.0
        for c, n in zip(ctx_i, nxt_i):
            p = P[c, n]
            bits = -math.log2(p)
            total += bits
            back = "".join(itos[(int(c) // V ** k) % V] for k in range(args.order - 1, -1, -1))
            flag = " <-- surprised" if bits > 6 else ""
            print(f"  {back!r:>10}  {itos[n]!r:>5}  {p:12.5f}  {bits:6.2f}  "
                  f"{int(N[c, n]):13,}{flag}")
        print(f"\n  {total:.1f} bits total, {total / len(nxt_i):.2f} bits per character "
              f"(the model averages {args.order and nll(P, val, V, args.order) / math.log(2):.2f} "
              f"on held-out text)")

        # The failure that motivates every rung above this one: a context the table has
        # never seen has an all-zero row, so smoothing leaves it exactly uniform. The
        # model does not degrade gracefully, it simply has nothing to say.
        empty = np.flatnonzero(N.sum(1) == 0)
        if len(empty):
            ctx_val, _ = contexts(val, V, args.order)
            unseen = np.intersect1d(ctx_val, empty)
            if len(unseen):
                c = int(unseen[len(unseen) // 2])
                back = "".join(itos[(c // V ** k) % V] for k in range(args.order - 1, -1, -1))
                top = " ".join(f"{itos[i]!r}{100 * P[c][i]:.2f}%"
                               for i in P[c].argsort()[::-1][:5])
                print(f"\n  {len(unseen):,} contexts occur in held-out text but NEVER in "
                      f"training. Example {back!r}:\n    {top}")
                print(f"    that is exactly uniform ({100 / V:.2f}% each): the row is all "
                      f"zeros and only smoothing is speaking.")

    print(f"\n--- {args.samples} samples at order {args.order}, alpha {args.alpha} ---")
    for k in range(args.samples):
        s = sample(P, itos, V, args.order, story_start(train, V, args.order, rng), rng)
        print(f"\n[{k}] {s[:600]}")


if __name__ == "__main__":
    main()
