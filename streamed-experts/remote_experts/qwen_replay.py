"""Replay the Qwen pieces routing logs through a disk cache and a link.

Reads the student's picks on the 64 held-out documents (1,024 tokens each;
48 FineWeb-Edu, 8 FineMath, 4 code, 4 Wikipedia), recorded by
qwen_pieces.py at each eval: (docs, T, 40 layers, 8 pieces), ids 0-1023
per layer. Each token is replayed as if the model were writing the text,
one token at a time, layer by layer, always waiting for its pieces.

Cache: one pool for all layers on disk, least recently used piece evicted
first; a piece is 4-bit (piece_bytes in qwen_pieces.py). Three cases:
  none        nothing kept between tokens: every pick is downloaded
  cold        the cache starts empty at every document
  warm        documents back to back, the cache carries over

Time per token = downloaded bytes / link rate, plus one round trip for
every layer that has a miss (a layer's router must run before its pieces
are known; its misses are fetched in parallel). Disk reads and device
compute are not counted.

    nice -n 10 env OMP_NUM_THREADS=4 .venv/bin/python \\
        remote_experts/qwen_replay.py
"""
import argparse
import json
from collections import OrderedDict

import numpy as np
import torch

import qwen_pieces as qp


def replay(picks, cap, reset_per_doc):
    """picks (D, T, L, k) -> misses (D, T, L): pieces downloaded per layer."""
    D, T, L, k = picks.shape
    keys = picks.astype(np.int64) + (np.arange(L) * 1024)[None, None, :, None]
    miss = np.zeros((D, T, L), dtype=np.int16)
    c = OrderedDict()
    for d in range(D):
        if reset_per_doc:
            c.clear()
        for t in range(T):
            for li in range(L):
                m = 0
                for e in keys[d, t, li].tolist():
                    if e in c:
                        c.move_to_end(e)
                    else:
                        m += 1
                        c[e] = None
                        if len(c) > cap:
                            c.popitem(last=False)
                miss[d, t, li] = m
    return miss


def summarize(miss, pb, mbits, rtt):
    D, T, L = miss.shape
    per_tok = miss.sum(-1).astype(np.float64)              # (D, T)
    layers_missed = (miss > 0).sum(-1).astype(np.float64)  # (D, T)
    out = {"MB_per_token": float(per_tok.mean() * pb / 1e6),
           "hit_rate": float(1 - miss.sum() / (D * T * L * 8)),
           "layers_with_miss": float(layers_missed.mean()),
           "rate": {}}
    for mb in mbits:
        s = per_tok * pb * 8 / (mb * 1e6) + layers_missed * rtt
        out["rate"][str(int(mb))] = {
            "s_per_token": float(s.mean()),
            "median": float(np.median(s)),
            "p90": float(np.percentile(s, 90)),
            "tok_per_s": float(1 / s.mean()),
            "s_bandwidth_only": float((per_tok * pb * 8 / (mb * 1e6)).mean()),
            "s_first_100": float(s[:, :100].mean()),
            "s_after_512": float(s[:, 512:].mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/remote_experts/qwen_pieces/"
                                     "qwen_pieces_s0.pt")
    ap.add_argument("--evals", default="0,6104")
    ap.add_argument("--mbit", default="25,100")
    ap.add_argument("--cache-gb", type=float, default=1.0)
    ap.add_argument("--rtt", type=float, default=0.05)
    ap.add_argument("--out", default="results/remote_experts/qwen_pieces/"
                                     "replay.json")
    a = ap.parse_args()
    res = torch.load(a.res, mmap=True, weights_only=False)
    mbits = [float(x) for x in a.mbit.split(",")]
    pb = qp.piece_bytes(2048, 128)
    cap = int(a.cache_gb * 1e9 // pb)
    print(f"piece {pb} bytes; {a.cache_gb:g} GB cache = {cap} pieces of "
          f"40 x 1024 = 40960; round trip {a.rtt * 1000:.0f} ms")
    report = {"piece_bytes": pb, "cache_pieces": cap, "rtt_s": a.rtt,
              "evals": {}}
    for u in a.evals.split(","):
        picks = res["evals"][u]["log"]["picks"].numpy()
        D, T, L, k = picks.shape
        cases = {"none": np.full((D, T, L), k, dtype=np.int16),
                 "cold": replay(picks, cap, True),
                 "warm": replay(picks, cap, False)}
        report["evals"][u] = {n: summarize(m, pb, mbits, a.rtt)
                              for n, m in cases.items()}
        for n, r in report["evals"][u].items():
            line = " ".join(
                f"{mb} Mbit/s {v['s_per_token']:.2f} s/tok "
                f"(median {v['median']:.2f}, p90 {v['p90']:.2f}, "
                f"bandwidth only {v['s_bandwidth_only']:.2f})"
                for mb, v in r["rate"].items())
            print(f"update {u:>4} {n:4}: {r['MB_per_token']:6.1f} MB/token, "
                  f"hit {r['hit_rate']:.3f}, layers with a miss "
                  f"{r['layers_with_miss']:4.1f}; {line}")
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
