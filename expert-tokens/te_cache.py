"""Expert cache simulation for the small-device target (2026-12-06).

The full expert bank lives on a server; the device keeps the rest of the
model plus a cache of C experts. This script runs a trained checkpoint byte
by byte (te_model.eval_seq, the router alone picks experts) over long
contiguous validation text, records which experts every pass runs, and
replays that trace through two caches per capacity C:
  - LRU: keep the C most recently used experts, fetch on a miss
  - static: pin the C most used experts (counted on the same trace, so an
    optimistic bound), fetch every other expert each time it is used
Each stream is one device: its cache persists across windows (the model's
context is W bytes, so text is fed as consecutive W-byte windows).

Reports per model: loss on the traced text, experts run per byte, and per C
the misses per byte and expert weights fetched per byte.

Usage: python te_cache.py --ckpt run.pt --data DIR --device cuda --out c.json
"""
import argparse
import inspect
import json
from collections import Counter, OrderedDict

import numpy as np
import torch

import te_model as T


def load(path, dev, ema="0.9999"):
    st = torch.load(path, map_location="cpu", weights_only=False)
    keys = inspect.signature(T.Cfg.__init__).parameters
    c = T.Cfg(**{k: v for k, v in st["cfg"].items() if k in keys and k != "self"})
    src = st["ema"].get(ema, st["p"]) if st.get("ema") else st["p"]
    p = {n: t.float().to(dev) for n, t in src.items()}
    sp = st["specs"]
    hp = {k: torch.tensor([s[k] for s in sp], device=dev)
          for k in ("P", "k", "nrand", "margin")}
    return c, p, hp, st["names"]


def lru_misses(seq, C):
    """seq: list of per-byte expert sets (tuples). Misses with an LRU of C."""
    cache, miss = OrderedDict(), 0
    for need in seq:
        for e in need:
            if e in cache:
                cache.move_to_end(e)
            else:
                miss += 1
                cache[e] = True
                if len(cache) > C:
                    cache.popitem(last=False)
    return miss


def static_misses(seq, C, freq):
    pinned = {e for e, _ in freq.most_common(C)}
    return sum(1 for need in seq for e in need if e not in pinned)


def byte_sets(trace, M, B):
    """trace from eval_seq over one window -> per (m, b) a list (one entry
    per byte) of expert-id tuples, in pass order."""
    out = [[[] for _ in range(B)] for _ in range(M)]
    cur = {}
    for b, j, run, go in trace:
        run, go = run.cpu().numpy(), go.cpu().numpy()
        for m in range(M):
            for s in range(B):
                key = (m, s, b)
                if key not in cur:
                    cur[key] = []
                if go[m, s]:
                    cur[key].extend(int(e) for e in run[m, s])
    W = max(k[2] for k in cur) + 1 if cur else 0
    for m in range(M):
        for s in range(B):
            out[m][s] = [tuple(cur.get((m, s, b), [])) for b in range(W)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--streams", type=int, default=16)
    ap.add_argument("--windows", type=int, default=16,
                    help="consecutive W-byte windows per stream")
    ap.add_argument("--caps", default="1,2,4,8,16,32,64")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    c, p, hp, names = load(a.ckpt, dev)
    M, W, B = p["emb"].shape[0], c.W, a.streams
    val = np.load(f"{a.data}/bytes_val.npy")
    rng = np.random.default_rng(a.seed)
    span = a.windows * W + 1
    starts = rng.integers(0, len(val) - span, B)
    seqs = [[[] for _ in range(B)] for _ in range(M)]
    loss_sum, nbytes = torch.zeros(M), 0
    for w in range(a.windows):
        xs = np.stack([val[s + w * W: s + (w + 1) * W] for s in starts])
        ys = np.stack([val[s + w * W + 1: s + (w + 1) * W + 1] for s in starts])
        x = torch.from_numpy(xs.astype(np.int64)).to(dev)[None].expand(M, B, W)
        y = torch.from_numpy(ys.astype(np.int64)).to(dev)[None].expand(M, B, W)
        tr = []
        with torch.no_grad():
            lo, _, _ = T.eval_seq(c, p, hp, x.contiguous(), y.contiguous(),
                                  trace=tr)
        loss_sum += lo.float().sum(dim=(1, 2)).cpu()
        nbytes += B * W
        for m, per in enumerate(byte_sets(tr, M, B)):
            for s in range(B):
                seqs[m][s].extend(per[s])
    each = 3 * c.d * c.h_exp
    caps = [int(v) for v in a.caps.split(",") if int(v) <= max(c.E, 1)]
    if c.E not in caps:
        caps.append(c.E)
    rows = []
    for m in range(M):
        freq = Counter(e for s in range(B) for need in seqs[m][s] for e in need)
        runs = sum(freq.values())
        r = {"model": names[m], "E": c.E, "expert_weights_each": each,
             "loss": round(float(loss_sum[m]) / nbytes, 5),
             "bytes": nbytes, "experts_run_per_byte": round(runs / nbytes, 4),
             "distinct_experts_used": len(freq), "caps": {}}
        for C in caps:
            lm = sum(lru_misses(seqs[m][s], C) for s in range(B))
            sm = sum(static_misses(seqs[m][s], C, freq) for s in range(B))
            r["caps"][C] = {
                "lru_misses_per_byte": round(lm / nbytes, 5),
                "lru_fetch_weights_per_byte": round(lm / nbytes * each, 1),
                "static_misses_per_byte": round(sm / nbytes, 5),
                "static_fetch_weights_per_byte": round(sm / nbytes * each, 1),
                "device_cache_weights": C * each}
        rows.append(r)
        print(json.dumps(r), flush=True)
    json.dump({"ckpt": a.ckpt, "streams": B, "windows": a.windows, "W": W,
               "rows": rows}, open(a.out, "w"), indent=1)
    print("CACHE DONE", flush=True)


if __name__ == "__main__":
    main()
