"""Expert usage per benchmark for a trained shared-bank te_pk model (2026-12-10).

For each text set: distinct experts picked, total picks, and the share of
picks that land on experts with zero training updates (per-expert update
counts come from the full checkpoint's "sparse" step counts).

Usage: python te_usage.py --ckpt pk4m.pt --part pk4m.pt.final.part
       --tok tokenizer.json --val /content/fw/tokens_val.npy --out u.json
"""
import argparse
import json

import numpy as np
import torch
from tokenizers import Tokenizer

import te_evals as EV
import te_pk as T


@torch.no_grad()
def usage(c, p, seqs, dev, trained, bs=64):
    counts = torch.zeros(1, c.E + 1, device=dev)
    by_len = {}
    for q in seqs:                      # equal lengths per batch: no padding
        by_len.setdefault(len(q), []).append(q)
    for L, group in by_len.items():
        for s in range(0, len(group), bs):
            x = torch.tensor(group[s:s + bs], device=dev)
            T.run(c, p, x[None], counts)
    e = counts[0, :c.E]
    picks = float(e.sum())
    return {"distinct_experts": int((e > 0).sum()), "picks": int(picks),
            "share_picks_on_untrained": round(float(e[~trained].sum()) / picks, 4),
            "distinct_untrained": int(((e > 0) & ~trained).sum()),
            "share_picks_on_experts_updated_lt": {str(t): round(float(e[UPD < t].sum()) / picks, 4)
                                                  for t in (10, 100, 1000)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", type=int, default=100)
    a = ap.parse_args()
    dev = torch.device("cuda")
    c, p, _ = EV.load(a.ckpt, "", dev)
    sp = torch.load(a.part, map_location="cpu", weights_only=False)["sparse"]
    k = sorted(sp)[0]
    upd = sp[k][0].reshape(-1).to(dev)           # updates per expert (E,)
    trained = upd > 0
    global UPD
    UPD = upd
    q = torch.quantile(upd.float()[torch.randperm(len(upd), device=dev)[:1_000_000]],
                       torch.tensor([.1, .25, .5, .75, .9, .99], device=dev))
    print("updates per expert quantiles 10/25/50/75/90/99%:", [round(float(x)) for x in q], flush=True)
    r0 = {f"lt{t}": int((upd < t).sum()) for t in (10, 100, 1000)}
    print("experts with fewer than 10/100/1000 updates:", r0, flush=True)
    print(f"bank {c.E}: trained {int(trained.sum())}, update counts from {k}", flush=True)
    tok = Tokenizer.from_file(a.tok)
    r = {"bank": c.E, "experts_ever_updated": int(trained.sum()), "update_counts": r0, "update_quantiles": [round(float(x)) for x in q]}
    v = np.load(a.val)
    W = c.W
    seqs = [v[i * W:(i + 1) * W].astype(np.int64).tolist() for i in range(min(2048, len(v) // W))]
    r["fineweb_edu_val"] = usage(c, p, seqs, dev, trained)
    print("val", r["fineweb_edu_val"], flush=True)
    from datasets import get_dataset_config_names, load_dataset
    g = []
    for n in get_dataset_config_names("nyu-mll/blimp"):
        d = load_dataset("nyu-mll/blimp", n, split="train")
        g += [[0] + tok.encode(t).ids for t in list(d["sentence_good"]) + list(d["sentence_bad"])]
    r["blimp"] = usage(c, p, g, dev, trained)
    print("blimp", r["blimp"], flush=True)
    for n in get_dataset_config_names("allenai/paloma"):
        try:
            d = load_dataset("allenai/paloma", n, split="val")
        except Exception:
            continue
        seqs = []
        for t in [t for t in list(d["text"][:a.docs]) if t]:
            ids = tok.encode(t).ids
            for s in range(0, len(ids), W - 1):
                seqs.append([0] + ids[s:s + W - 1])
        r[f"paloma/{n}"] = usage(c, p, seqs, dev, trained, bs=16)
        print(n, r[f"paloma/{n}"], flush=True)
    json.dump(r, open(a.out, "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
