"""Replay routing traces through an expert cache and a network link.

Reads the per-token top-8 experts recorded by traces.py (test half of each
domain, in text order, as if the model were writing that text) and counts
cache misses per token for two cache policies, each with S slots per layer:
  lru     the client's policy: the experts a token used become the most
          recent (in expert-id order), then the layer is trimmed to S
  static  the S experts used most on the domain's calibration half stay in
          RAM for good; every other expert is downloaded when needed and
          dropped after use
Time per token = downloaded bytes / link rate + compute time per token
(measured by client.py with the whole bank cached).

    python3 remote_experts/replay.py --compute-s 0.11
"""
import argparse
import json
from collections import OrderedDict

import numpy as np


def lru_misses(trace, S):
    """trace [T, L, 8] -> misses per token [T]."""
    T, L, _ = trace.shape
    caches = [OrderedDict() for _ in range(L)]
    out = np.zeros(T, dtype=np.int64)
    for t in range(T):
        for li in range(L):
            c = caches[li]
            ids = sorted(set(trace[t, li].tolist()))
            for e in ids:
                if e not in c:
                    out[t] += 1
                c[e] = True
                c.move_to_end(e)
            while len(c) > S:
                c.popitem(last=False)
    return out


def static_misses(trace, counts, S):
    T, L, _ = trace.shape
    pinned = np.zeros((L, counts.shape[1]), dtype=bool)
    for li in range(L):
        pinned[li, np.argsort(-counts[li], kind="stable")[:S]] = True
    hit = pinned[np.arange(L)[None, :, None], trace.astype(np.int64)]
    return (~hit).sum((1, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="models/granite_bank/traces.npz")
    ap.add_argument("--meta", default="models/granite_bank/meta.json")
    ap.add_argument("--mbit", type=float, default=100.0)
    ap.add_argument("--compute-s", type=float, required=True)
    ap.add_argument("--warm", type=int, default=512, help="tokens before scoring")
    ap.add_argument("--k", type=int, default=8,
                    help="experts per token: the first k of the recorded top-8 "
                         "(an approximation: with fewer experts the hidden "
                         "states, and so later choices, shift a little)")
    ap.add_argument("--out", default="results/remote_experts/replay.json")
    a = ap.parse_args()
    meta = json.load(open(a.meta))
    E = meta["experts"]
    rate = a.mbit * 1e6 / 8
    tr = np.load(a.traces)
    doms = sorted({k.rsplit("_", 1)[0] for k in tr.files})
    res = {"mbit": a.mbit, "compute_s": a.compute_s, "k": a.k, "rows": []}
    print(f"{'domain':<9} {'policy':<6} {'slots':>5} {'hit':>6} "
          f"{'int4 MB/t':>9} {'int4 t/s':>8} {'bf16 MB/t':>9} {'bf16 t/s':>8}")
    for d in doms:
        test, cal = tr[d + "_test"][:, :, :a.k], tr[d + "_cal"][:, :, :a.k]
        counts = np.zeros((cal.shape[1], E))
        for li in range(cal.shape[1]):
            counts[li] = np.bincount(cal[:, li].reshape(-1).astype(np.int64),
                                     minlength=E)
        for policy in ("lru", "static"):
            for S in (4, 8, 12, 16, 24):
                m = (lru_misses(test, S) if policy == "lru"
                     else static_misses(test, counts, S))[a.warm:]
                per_tok = m.mean()
                row = {"domain": d, "policy": policy, "slots": S,
                       "cache_experts": S * test.shape[1],
                       "hit_rate": 1 - per_tok / (test.shape[1] * a.k),
                       "misses_per_tok": per_tok}
                for fmt in ("int4", "bf16"):
                    mb = per_tok * meta["bytes_per_expert"][fmt] / 1e6
                    row[f"{fmt}_MB_per_tok"] = mb
                    row[f"{fmt}_tok_s"] = 1 / (mb * 1e6 / rate + a.compute_s)
                res["rows"].append(row)
                print(f"{d:<9} {policy:<6} {S:>5} {row['hit_rate']:6.3f} "
                      f"{row['int4_MB_per_tok']:9.1f} {row['int4_tok_s']:8.2f} "
                      f"{row['bf16_MB_per_tok']:9.1f} {row['bf16_tok_s']:8.2f}",
                      flush=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
