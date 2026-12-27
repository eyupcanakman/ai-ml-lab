"""Evaluate a trained te_chain model (2026-12-11).

For every model in the checkpoint, on the first --windows validation windows
(the trainer's eval windows):
  * bits per byte after every pass 1..pmax (all tokens run the same count);
  * per pass: distinct experts picked, share of picks that repeat an expert
    the same token already fetched on an earlier pass, mean size of the
    state update;
  * confidence stop: after pass t >= pmin a token stops when its top-1
    probability reaches the threshold (stopped tokens stay frozen and later
    passes' attention reads them); bits per byte, average passes and the
    per-token inference size at that average, per threshold;
  * pointer ablation: pointer gains set to 0 (routing from the state only),
    bits per byte after every pass.

    python te_chain_eval.py --ckpt run.pt --data /content/te6/fw \
        --out evals_chain.json --device cuda
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

import te_chain as T
from te_model import ce, up


def load(path, dev):
    """Config from the .pt; weights from <path>.final.part (fp32, the raw
    weights the trainer's final eval used) when present, else the bf16 .pt
    (rounding to bf16 can flip borderline expert picks)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = T.Cfg(**ck["cfg"])
    src = ck["p"]
    if os.path.exists(path + ".final.part"):
        src = torch.load(path + ".final.part", map_location="cpu",
                         weights_only=False)["p"]
        print(f"weights: fp32 from {path}.final.part", flush=True)
    else:
        print("weights: bf16 from the .pt (no .final.part)", flush=True)
    p = {n: t.to(dev).float() for n, t in src.items()}
    return c, p, ck.get("names")


def windows(val, tb, W, nwin, chunk, dev):
    for i in range(0, nwin, chunk):
        j = torch.arange(i, min(nwin, i + chunk), device=dev) * W
        w = val[j[:, None] + torch.arange(W + 1, device=dev)].long()
        nb = int(tb[j[:, None] + 1 + torch.arange(W, device=dev)].long().sum())
        yield w[..., :-1], w[..., 1:], nb


@torch.no_grad()
def per_pass(c, p, M, data, stats=True):
    """Loss after every pass (all tokens run pmax passes) + pass stats."""
    P = c.pmax
    curve = torch.zeros(M, P, dtype=torch.float64)
    upd = torch.zeros(M, P, dtype=torch.float64)
    rep = torch.zeros(M, P, dtype=torch.float64)
    opn = torch.zeros(M, P, dtype=torch.float64)    # fetched (open) picks
    seen = (torch.zeros(P, M, c.E, dtype=torch.bool)
            if stats and c.E else None)
    ntok = nbytes = 0
    for x, y, nb in data():
        x, y = x[None].expand(M, *x.shape), y[None].expand(M, *y.shape)
        hist = []

        def hook(t, s0, s1, ids, act):
            curve[:, t] += up(ce(T.head(c, p, s1), y)).sum(dim=(1, 2)).double().cpu()
            upd[:, t] += (s1 - s0).float().norm(dim=-1).sum(dim=(1, 2)).double().cpu()
            if ids is not None and seen is not None:
                ok = ids >= 0             # dynamic count: closed slots are -1
                opn[:, t] += ok.float().sum(dim=(1, 2, 3)).double().cpu()
                if hist:
                    h = torch.cat(hist, -1)
                    r = (ids[..., :, None] == h[..., None, :]).any(-1) & ok
                    rep[:, t] += r.float().sum(dim=(1, 2, 3)).double().cpu()
                hist.append(ids)
                for m in range(M):
                    v = ids[m][ok[m]]
                    seen[t, m, v.cpu()] = True

        T.loop(c, p, x, P, hook=hook)
        ntok += x.shape[1] * x.shape[2]
        nbytes += nb
    bpb = curve / (math.log(2) * nbytes)
    out = {"bpb_after_pass": bpb.tolist(),
           "update_norm_per_pass": (upd / ntok).tolist()}
    if seen is not None:
        out["distinct_experts_per_pass"] = seen.sum(-1).T.tolist()
        # share of fetched picks that repeat this token's earlier picks
        out["repeat_share_per_pass"] = (rep / opn.clamp(min=1)).tolist()
        out["open_picks_per_pass"] = (opn / ntok).tolist()
        out["distinct_experts_all_passes"] = seen.any(0).sum(-1).tolist()
    return out


@torch.no_grad()
def confidence(c, p, M, data, thr):
    """Stop a token after pass t >= pmin once max prob >= thr."""
    tot = torch.zeros(M, dtype=torch.float64)
    passes = torch.zeros(M, dtype=torch.float64)
    experts = torch.zeros(M, dtype=torch.float64)
    ntok = nbytes = 0
    for x, y, nb in data():
        x, y = x[None].expand(M, *x.shape), y[None].expand(M, *y.shape)
        cnt = torch.zeros(x.shape, device=x.device)
        nex = torch.zeros(x.shape, device=x.device)

        def stop(t, s):
            return torch.softmax(up(T.head(c, p, s)), -1).amax(-1) >= thr

        def hook(t, s0, s1, ids, act):
            run = act if act is not None else torch.ones_like(cnt, dtype=torch.bool)
            cnt.add_(run.float())
            if ids is not None:
                nex.add_(((ids >= 0) & run[..., None]).float().sum(-1))

        s = T.loop(c, p, x, c.pmax, stop=stop, hook=hook)
        tot += up(ce(T.head(c, p, s), y)).sum(dim=(1, 2)).double().cpu()
        passes += cnt.sum(dim=(1, 2)).double().cpu()
        experts += nex.sum(dim=(1, 2)).double().cpu()
        ntok += x.shape[1] * x.shape[2]
        nbytes += nb
    avg = (passes / ntok).tolist()
    return {"threshold": thr, "bpb": (tot / (math.log(2) * nbytes)).tolist(),
            "avg_passes": avg,
            "inference_size_at_avg": [T.device_weights(c) + a_ *
                                      T.fetch_per_pass(c) for a_ in avg],
            # measured: fetched picks per token (open slots of running
            # passes) x rows per pick; = the line above for fixed counts
            "experts_per_token": (experts / ntok).tolist(),
            "inference_size_measured": [
                T.device_weights(c) + e_ * T.fetch_per_expert(c)
                for e_ in (experts / ntok).tolist()]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--thresholds",
                    default="0,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.01")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = torch.device(a.device)
    c, p, names = load(a.ckpt, dev)
    M = p["emb"].shape[0]
    val = torch.from_numpy(np.load(f"{a.data}/tokens_val.npy")).to(dev)
    tb = torch.from_numpy(np.load(f"{a.data}/tokbytes_val.npy")).to(dev)

    def data():
        return windows(val, tb, c.W, a.windows, a.chunk, dev)

    print(f"config {c}", flush=True)
    res = {"ckpt": a.ckpt, "names": names, "windows": a.windows,
           "device_weights": T.device_weights(c),
           "fetch_per_pass": T.fetch_per_pass(c)}
    t0 = time.time()
    res["per_pass"] = per_pass(c, p, M, data)
    print(f"per pass done {time.time() - t0:.0f}s", flush=True)
    for m in range(M):
        print(f"model {m} bpb after pass " + " ".join(
            f"{t + 1}:{v:.4f}" for t, v in
            enumerate(res["per_pass"]["bpb_after_pass"][m])), flush=True)
    if c.pmax > c.pmin:
        res["confidence"] = []
        for thr in (float(v) for v in a.thresholds.split(",")):
            r = confidence(c, p, M, data, thr)
            res["confidence"].append(r)
            print(f"threshold {thr}: bpb " + " ".join(
                f"{v:.4f}" for v in r["bpb"]) + " | passes " + " ".join(
                f"{v:.2f}" for v in r["avg_passes"]), flush=True)
    if c.pointers:
        p0 = dict(p)
        p0["pa"] = torch.zeros_like(p["pa"])
        if c.votes:     # the count votes also come from the previous experts
            p0["xp"] = p["xp"].clone()
            p0["xp"][..., -1] = 0.0
        res["pointers_off"] = per_pass(c, p0, M, data, stats=False)
        for m in range(M):
            print(f"model {m} pointers off, bpb after pass " + " ".join(
                f"{t + 1}:{v:.4f}" for t, v in
                enumerate(res["pointers_off"]["bpb_after_pass"][m])),
                flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"saved {a.out} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
