"""Build and save the rung 0 model: count every (context, next) pair.

"Training" is a single pass of counting -- there is nothing to iterate, so this
script is short. The saved file holds the raw counts N, not probabilities:
smoothing is a test-time choice, so alpha belongs to test_count_model.py.

    .venv/bin/python build_count_model.py                  # order 1 -> models/count_order1.npz
    .venv/bin/python build_count_model.py --order 3
"""
import argparse
from pathlib import Path

import numpy as np

from count_lm import contexts
from prep_stories import load_corpus


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", type=int, default=1, help="characters of context")
    ap.add_argument("--max-cells", type=int, default=200_000_000)
    ap.add_argument("--out", default="", help="default models/count_order{order}.npz")
    args = ap.parse_args()

    train, val, itos = load_corpus()
    V = len(itos)
    rows, cells = V ** args.order, V ** (args.order + 1)
    if cells > args.max_cells:
        raise SystemExit(f"refusing {cells:,} cells ({cells * 8 / 1e9:.1f} GB): "
                         f"counting cannot go this deep, see count_lm.py")

    ctx, nxt = contexts(train, V, args.order)
    N = np.bincount(ctx * V + nxt, minlength=cells).reshape(rows, V)
    assert N.max() < 2 ** 31          # int32 halves the file and never overflows here

    out = Path(args.out or f"models/count_order{args.order}.npz")
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, N=N.astype(np.int32), order=args.order)
    print(f"counted {len(nxt):,} pairs at order {args.order}: "
          f"{int((N > 0).sum()):,}/{cells:,} cells nonzero "
          f"({100 * (N > 0).sum() / cells:.1f}%)")
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
