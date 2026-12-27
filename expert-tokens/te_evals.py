"""Small-model benchmarks for a trained te_pk checkpoint (2026-12-10).

BLiMP: 67 sets of minimal pairs (grammatical vs not); a pair counts as right
when the model gives the grammatical sentence the higher total log-prob.
Paloma: bits per byte per text domain (first --docs documents of each
source's validation split, each scored in windows of W tokens).
Each sentence/document starts after the separator token 0, as in training.

Usage: python te_evals.py --ckpt dense224.pt --tok tokenizer.json --out r.json
       [--ema 0.999] [--device cpu] [--threads 24] [--docs 100]
"""
import argparse
import json
import math
import time

import torch
from tokenizers import Tokenizer

import te_pk as T

FWD = None      # chain models: logits after a fixed pass count (set in load)


def load(path, ema, dev, passes=0):
    global T, FWD
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "pmax" in ck["cfg"]:
        # chained passes model: fp32 weights from .final.part when present,
        # all tokens run the same pass count (default pmax), no EMA
        import te_chain_eval as CE
        c, p, _ = CE.load(path, dev)
        T = CE.T
        P = passes or c.pmax
        FWD = lambda c, p, x: T.head(c, p, T.loop(c, p, x, P))
        return c, p, ck.get("final")
    c = T.Cfg(**ck["cfg"])
    src = ck["ema"][ema] if ema else ck["p"]
    p = {n: t.float().to(dev) for n, t in ck["p"].items()}
    p.update({n: t.float().to(dev) for n, t in src.items()})
    return c, p, ck.get("final")


@torch.no_grad()
def seq_logprobs(c, p, seqs, dev, bs=256):
    """seqs: lists of token ids starting with 0. Returns the summed log-prob
    of tokens 1.. of each sequence (each sequence <= W tokens)."""
    out = []
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    res = [0.0] * len(seqs)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        L = max(len(seqs[i]) for i in idx)
        x = torch.zeros(len(idx), L, dtype=torch.long)
        m = torch.zeros(len(idx), L - 1)
        for r, i in enumerate(idx):
            q = seqs[i]
            x[r, :len(q)] = torch.tensor(q)
            m[r, :len(q) - 1] = 1
        x = x.to(dev)
        M = p["emb"].shape[0] if p["emb"].dim() == 3 else 1
        lg = (FWD or T.run)(c, p, x[None].expand(M, *x.shape))[0].float().log_softmax(-1)
        lp = lg[:, :-1].gather(-1, x[:, 1:, None])[..., 0] * m.to(dev)
        for r, i in enumerate(idx):
            res[i] = float(lp[r].sum())
    return res


def blimp(c, p, tok, dev):
    from datasets import get_dataset_config_names, load_dataset
    names = get_dataset_config_names("nyu-mll/blimp")
    per, total, right = {}, 0, 0
    for n in names:
        d = load_dataset("nyu-mll/blimp", n, split="train")
        g = [[0] + tok.encode(t).ids for t in d["sentence_good"]]
        b = [[0] + tok.encode(t).ids for t in d["sentence_bad"]]
        lg, lb = seq_logprobs(c, p, g, dev), seq_logprobs(c, p, b, dev)
        ok = sum(x > y for x, y in zip(lg, lb))
        term = d[0]["linguistics_term"]
        a = per.setdefault(term, [0, 0])
        a[0] += ok
        a[1] += len(d)
        right += ok
        total += len(d)
        print(f"blimp {n}: {ok / len(d):.3f}", flush=True)
    return {"accuracy": right / total, "pairs": total,
            "by_phenomenon": {k: round(v[0] / v[1], 4) for k, v in sorted(per.items())}}


def paloma(c, p, tok, dev, docs):
    from datasets import get_dataset_config_names, load_dataset
    out = {}
    try:
        names = get_dataset_config_names("allenai/paloma")
    except Exception as e:                           # gated: needs HF login
        return {"error": str(e)[:200]}
    for n in names:
        try:
            d = load_dataset("allenai/paloma", n, split="val")
        except Exception as e:                       # gated or missing split
            out[n] = {"error": str(e)[:200]}
            continue
        texts = [t for t in d["text"][:docs] if t]
        seqs, nbytes = [], 0
        for t in texts:
            ids = tok.encode(t).ids
            nbytes += len(t.encode("utf-8"))
            for s in range(0, len(ids), c.W - 1):    # each window starts at 0
                seqs.append([0] + ids[s:s + c.W - 1])
        nats = -sum(seq_logprobs(c, p, seqs, dev, bs=32))
        out[n] = {"bits_per_byte": round(nats / nbytes / math.log(2), 4),
                  "docs": len(texts), "bytes": nbytes}
        print(f"paloma {n}: {out[n]['bits_per_byte']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ema", default="0.999")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--docs", type=int, default=100)
    ap.add_argument("--skip", default="")
    ap.add_argument("--passes", type=int, default=0,
                    help="chain models: pass count (0 = pmax)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    c, p, final = load(a.ckpt, a.ema, dev, a.passes)
    tok = Tokenizer.from_file(a.tok)
    r = {"ckpt": a.ckpt, "ema": a.ema, "passes": a.passes, "train_final": final}
    t0 = time.time()
    if "blimp" not in a.skip:
        r["blimp"] = blimp(c, p, tok, dev)
        print(f"BLIMP {r['blimp']['accuracy']:.4f}", flush=True)
        json.dump(r, open(a.out, "w"), indent=1)
    if "paloma" not in a.skip:
        r["paloma"] = paloma(c, p, tok, dev, a.docs)
    r["seconds"] = round(time.time() - t0)
    json.dump(r, open(a.out, "w"), indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
