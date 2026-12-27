"""Inference benchmark for the expert-token designs and the dense baselines
(2026-12-06).

Every design is decoded byte by byte with a cache, the way it would run when
generating text: the expert models through te_model.eval_seq (router picks
each expert pass by pass), the dense models through dense_decode below (same
helpers, one byte at a time, cached attention inputs).

Per design it reports:
  - weights per model, weights that must stay on the device, and expert
    weights needed per byte when nothing is cached (the small-device view:
    the full bank lives on a server)
  - multiply-adds per byte, ALL of them (weights and attention over the
    cache, averaged over positions 0..W-1), counted by torch's FLOP counter
    on one sequence; this includes work the implementation wastes (hidden
    cache slots, every expert run when E <= 64 unless gather is forced)
  - latency per byte at batch 1 (ms), and bytes per second at a large batch
Weights are random (timing and counts do not depend on training; in soft
no-stop mode every byte takes exactly P passes). Each design runs alone.

Usage: python te_bench.py --device cuda --out bench.json [--W 256] [--big 256]
"""
import argparse
import json
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

import te_dense as D
import te_model as T
from te_model import ce, embed, mm, rms, rope, swiglu

BASE = dict(reader="R2", skip="K3", mode="soft", core="post", frac_pos=True,
            no_stop=True)
ABC = dict(core_attn=True, ctx_slots=True, final_attn=True)

# name, kind, config kwargs, passes. Every expert design runs twice: as
# trained (banks of <= 64 experts or narrow experts compute every expert's
# hidden units and keep the chosen ones) and sparse (only the chosen experts'
# weights are fetched and run, as a networked bank would).
DESIGNS = [
    ("dense 5 layers x MLP 176 (270K weights)", "dense", dict(h_mlp=176), 0),
    ("dense 5 layers x MLP 288 (equal weight MACs)", "dense", dict(h_mlp=288), 0),
    ("loop, zero experts, 3 passes", "expert", dict(BASE, zero_experts=True), 3),
    ("loop, tiny experts (hidden 2), 3 passes", "expert", dict(BASE), 3),
    ("loop, expert hidden 16, 3 passes", "expert", dict(BASE, h_exp=16), 3),
    ("loop + A + C, zero experts, 3 passes", "expert", dict(BASE, **ABC, zero_experts=True), 3),
    ("loop + A + C, tiny experts, 3 passes", "expert", dict(BASE, **ABC), 3),
    ("loop + A + C, expert hidden 16, 3 passes", "expert", dict(BASE, **ABC, h_exp=16), 3),
    ("1 pass, tiny experts, top-3", "expert", dict(BASE, top=3), 1),
    ("1 pass, 1 wide expert (hidden 1080)", "expert", dict(BASE, E=1, h_exp=1080), 1),
    ("1 pass, 16 large experts top-2", "expert",
     dict(BASE, E=16, h_exp=540, top=2, weight="full"), 1),
    ("1 pass + A + C, 16 large experts top-2", "expert",
     dict(BASE, **ABC, E=16, h_exp=540, top=2, weight="full"), 1),
]


def variants():
    """(row name, kind, kwargs, passes, sparse) for every benchmark row."""
    for name, kind, kw, P in DESIGNS:
        if kind == "dense":
            yield name, kind, kw, P, False
        else:
            yield name + ", as trained", kind, kw, P, False
            yield name + ", sparse", kind, kw, P, True


@torch.no_grad()
def dense_decode(c, p, x, y):
    """Byte-by-byte dense decoding with cached attention inputs.
    x, y (M, B, W) -> per-byte loss (M, B, W). Equals te_dense parallel loss."""
    M, B, W = x.shape
    H, hd, d, dev = c.heads, c.hd, c.d, x.device
    dt = p["emb"].dtype
    K = [torch.zeros(M * B, H, W, hd, device=dev, dtype=dt) for _ in range(c.layers)]
    V = [torch.zeros(M * B, H, W, hd, device=dev, dtype=dt) for _ in range(c.layers)]
    loss = torch.zeros(M, B, W, device=dev, dtype=dt)
    for b in range(W):
        pos = torch.tensor([b], device=dev)
        s = embed(p, x[:, :, b])                                  # (M, B, d)
        for i in range(c.layers):
            h = rms(s, p[f"a{i}n"])
            q = rope(mm(h, p[f"A{i}"]).view(M, B, 1, H, hd), pos)[:, :, 0]
            k = rope(mm(h, p[f"B{i}"]).view(M, B, 1, H, hd), pos)[:, :, 0]
            K[i][:, :, b] = k.reshape(M * B, H, hd)
            V[i][:, :, b] = mm(h, p[f"C{i}"]).reshape(M * B, H, hd)
            a = (torch.einsum("bhd,bhnd->bhn", q.reshape(M * B, H, hd),
                              K[i][:, :, :b + 1]) * hd ** -0.5).softmax(-1)
            o = torch.einsum("bhn,bhnd->bhd", a, V[i][:, :, :b + 1])
            s = s + mm(o.reshape(M, B, d), p[f"O{i}"])
            s = s + swiglu(rms(s, p[f"m{i}n"]), p[f"m{i}g"], p[f"m{i}u"],
                           p[f"m{i}d"])
        lg = mm(rms(s, p["nf"]), p["emb"].transpose(1, 2))
        loss[:, :, b] = ce(lg, y[:, :, b])
    return loss


def build(kind, kw, P, sparse, W, dev):
    if kind == "dense":
        c = D.Cfg(W=W, **kw)
        p = {n: t.detach() for n, t in D.init_params(c, [0], dev).items()}
        return c, p, lambda x, y: dense_decode(c, p, x, y)
    c = T.Cfg(W=W, P_max=P, **kw)
    if sparse:
        c.gather = True     # only the chosen experts' weights are fetched
    p = {n: t.detach() for n, t in T.init_params(c, [0], dev).items()}
    hp = {"P": torch.tensor([P], device=dev), "k": torch.tensor([4], device=dev),
          "nrand": torch.tensor([0], device=dev),
          "margin": torch.tensor([0.02], device=dev)}
    return c, p, lambda x, y: T.eval_seq(c, p, hp, x, y)[0]


def device_split(kind, c, P):
    """Small-device view: weights that must stay on the device (everything
    but the experts' SwiGLU weights; the router needs every expert's token
    row) and expert weights needed per byte if nothing is cached
    (passes x experts per pass x 3 d h)."""
    if kind == "dense" or c.E == 0:
        return {"device_weights": count(kind, c), "fetch_weights_per_byte_no_cache": 0}
    bank = 3 * c.d * c.h_exp
    per = 0 if c.zero_experts else P * c.top * bank
    return {"device_weights": count(kind, c) - c.E * bank,
            "expert_weights_each": bank,
            "fetch_weights_per_byte_no_cache": per}


def count(kind, c):
    return (D if kind == "dense" else T).count(c)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


def bench(fn, B, W, dev, reps):
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randint(0, 256, (1, B, W), generator=g).to(dev)
    y = torch.randint(0, 256, (1, B, W), generator=g).to(dev)
    with torch.no_grad():
        fn(x, y)                                                 # warm-up
        best = float("inf")
        for _ in range(reps):
            sync(dev)
            t0 = time.perf_counter()
            fn(x, y)
            sync(dev)
            best = min(best, time.perf_counter() - t0)
    return best


def macs_per_byte(fn, W, dev):
    x = torch.randint(0, 256, (1, 1, W), device=dev)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn(x, x)
    return fc.get_total_flops() / 2 / W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--W", type=int, default=256)
    ap.add_argument("--big", type=int, default=256, help="large batch size")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--only", default="", help="substring filter on names")
    ap.add_argument("--out", default="bench.json")
    a = ap.parse_args()
    dev = torch.device(a.device)
    rows = []
    for name, kind, kw, P, sparse in variants():
        if a.only and a.only not in name:
            continue
        c, p, fn = build(kind, kw, P, sparse, a.W, dev)
        r = {"name": name, "weights": count(kind, c),
             **device_split(kind, c, P),
             "macs_per_byte": round(macs_per_byte(fn, a.W, dev))}
        t1 = bench(fn, 1, a.W, dev, a.reps)
        tb = bench(fn, a.big, a.W, dev, a.reps)
        r.update(latency_ms_per_byte=round(t1 / a.W * 1e3, 4),
                 bytes_per_s_batch1=round(a.W / t1, 1),
                 bytes_per_s_big=round(a.big * a.W / tb, 1), big_batch=a.big)
        rows.append(r)
        print(json.dumps(r), flush=True)
        del p, fn
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    json.dump({"W": a.W, "device": str(dev),
               "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else "",
               "rows": rows}, open(a.out, "w"), indent=1)
    print("BENCH DONE", flush=True)


if __name__ == "__main__":
    main()
