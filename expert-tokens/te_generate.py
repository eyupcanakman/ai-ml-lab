"""Sample text from a trained chain checkpoint (2026-12-15).

Every new token reruns the whole context (no cache), all tokens at the same
pass count; the sequence starts with the separator token 0 as in training.
Sampling: temperature, then top-k. Also prints the greedy continuation.

Usage: python te_generate.py --ckpt X.pt --tok tokenizer.json [--passes 16]
       [--tokens 120] [--temp 0.8] [--top-k 40] [--seed 0] [--out gen.json]
"""
import argparse
import json

import torch
from tokenizers import Tokenizer

import te_chain_eval as CE
import te_evals as EV

CHAIN = True
PROMPTS = [
    "The water cycle is",
    "In 1905, Albert Einstein",
    "Photosynthesis is the process by which",
    "The main causes of the French Revolution were",
    "To solve a quadratic equation, you",
    "Once upon a time, there was a little",
]


@torch.no_grad()
def continue_text(c, p, ids, n, passes, temp, top_k, gen, dev):
    x = list(ids)
    M = p["emb"].shape[0] if p["emb"].dim() == 3 else 1
    for _ in range(n):
        ctx = torch.tensor(x[-c.W:], device=dev)[None, None].expand(M, 1, -1)
        if CHAIN:
            T = CE.T
            lg = T.head(c, p, T.loop(c, p, ctx, passes))[0, 0, -1].float()
        else:                      # dense / te_pk models: model 0 of the file
            lg = EV.T.run(c, p, ctx)[0, 0, -1].float()
        if temp <= 0:
            t = int(lg.argmax())
        else:
            lg = lg / temp
            if top_k:
                v, i = lg.topk(top_k)
                t = int(i[torch.multinomial(v.softmax(-1), 1, generator=gen)])
            else:
                t = int(torch.multinomial(lg.softmax(-1), 1, generator=gen))
        x.append(t)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--passes", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=120)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--prompt", action="append", default=None)
    a = ap.parse_args()
    dev = torch.device(a.device)
    global CHAIN
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    CHAIN = "pmax" in ck["cfg"]
    del ck
    if CHAIN:
        c, p, _ = CE.load(a.ckpt, dev)
    else:
        c, p, _ = EV.load(a.ckpt, "", dev)
    if CHAIN and a.passes > c.pmax:
        # a 1-pass dense baseline is also a chain config (pmax 1): running
        # its last layer more often than it was trained for gives garbage
        print(f"passes {a.passes} -> {c.pmax} (model maximum)", flush=True)
        a.passes = c.pmax
    tok = Tokenizer.from_file(a.tok)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    res = []
    for pr in a.prompt or PROMPTS:
        ids = [0] + tok.encode(pr).ids
        row = {"prompt": pr}
        for name, temp in (("sampled", a.temp), ("greedy", 0.0)):
            out = continue_text(c, p, ids, a.tokens, a.passes, temp, a.top_k, gen, dev)
            row[name] = tok.decode(out[len(ids):])
        res.append(row)
        print(f"=== {pr}\n--- sampled (temp {a.temp}, top-k {a.top_k}):\n{pr}{row['sampled']}\n"
              f"--- greedy:\n{pr}{row['greedy']}\n", flush=True)
    if a.out:
        json.dump({"ckpt": a.ckpt, "passes": a.passes, "temp": a.temp, "top_k": a.top_k,
                   "seed": a.seed, "samples": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
