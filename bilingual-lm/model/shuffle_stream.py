"""Shuffle the DOCUMENTS of a token stream (documents start at token 0).

Why (DIAG2K, 2026-10-07): the training stream was laid out source by
source, so a batch of 16 random 2048-token spans saw ~16 documents from a
few sources and trained as badly as 16 x 8 consecutive 256-token windows
(ruler10 1.31-1.43 vs 0.86 for 128 random spans). Shuffling documents
across the whole stream makes every window a mix of independent documents
from random sources; with --doc-mask they are also kept separate.

    .venv/bin/python shuffle_stream.py IN.npy OUT.npy [--seed 0]
"""
import argparse
import time

import numpy as np


def shuffle_docs(a, out, seed=0):
    """a, out: uint16 arrays of equal length (out may be a memmap)."""
    starts = np.flatnonzero(a == 0)
    if len(starts) == 0 or starts[0] != 0:
        starts = np.concatenate([[0], starts])          # leading partial doc
    ends = np.append(starts[1:], len(a))
    order = np.random.default_rng(seed).permutation(len(starts))
    i = 0
    for k in order:
        n = ends[k] - starts[k]
        out[i:i + n] = a[starts[k]:ends[k]]
        i += n
    assert i == len(a)
    return len(starts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    a = np.load(args.src)                                # into RAM: fast gather
    out = np.lib.format.open_memmap(args.dst, mode="w+", dtype=a.dtype,
                                    shape=a.shape)
    n = shuffle_docs(a, out, args.seed)
    out.flush()
    # invariant: same multiset of tokens, same number of documents
    assert np.array_equal(np.bincount(a, minlength=65536),
                          np.bincount(np.asarray(out), minlength=65536))
    print(f"{n:,} documents shuffled, {len(a):,} tokens ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
