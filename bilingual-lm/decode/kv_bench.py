"""#5 KV cache on the real model (2026-10-11): cached vs recomputing decoding,
1 / 3 / 4 heads, greedy and sampled, at a short and a long prompt. Reports
measured ms per generated token and whether the tokens are identical.

    .venv/bin/python kv_bench.py models/c5_4ep/final/c5_4ep_s0.pt
"""
import argparse
import json
import re
import time

import numpy as np
import torch

from build_tok4 import Fold
from build_tokenizer import make_encoder
from spec_decode import CARDS, SEP, decode
from test_token_model import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--lens", default="96,1024")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    meta = json.load(open("corpus5_data/tok32000_meta.json"))
    word_re = re.compile(meta["word_re"])
    enc = make_encoder([(tuple(p), n) for p, n in meta["merges"]],
                       {c: i for i, c in enumerate(meta["alphabet"])})
    fold = Fold(set(meta["alphabet"]))

    def encode(t):
        t = t.translate(fold)
        return np.frombuffer(b"".join(enc(w) for w in word_re.findall(t)),
                             dtype=np.uint16).astype(np.int64).tolist()

    dev = a.device
    m, _ = load_model(a.ckpt, dev)
    m.eval()
    docs = []
    for c in CARDS:
        d = max(open(f"corpus5_txt/{c}_val.txt", encoding="utf-8").read()
                .split(SEP), key=len)
        docs.append(encode(d))

    def sync():
        if dev == "mps":
            torch.mps.synchronize()

    with torch.no_grad():
        decode(m, docs[0][:96], 16, 4, 0, 0, dev, kv=True)        # warm-up
        decode(m, docs[0][:96], 16, 4, 0, 0, dev)
        for P in [int(x) for x in a.lens.split(",")]:
            prompts = [d[:P] for d in docs if len(d) >= P]
            print(f"\n=== prompt {P} tokens, {len(prompts)} prompts x {a.n} "
                  f"new tokens, {dev}")
            print(f"{'mode':<10} {'heads':>5} {'gate':>5} {'tok/pass':>9} "
                  f"{'recompute ms/tok':>17} {'cached ms/tok':>14} "
                  f"{'cache speed-up':>15} {'same tokens':>12}")
            base = {}
            for temp in (0.0, 0.8):
                for heads, gate in ((1, 0.0), (3, 0.0), (4, 0.2)):
                    ms, same, tpp = {}, 0, []
                    outs = {}
                    for kv in (False, True):
                        sync()
                        t0 = time.time()
                        for j, p in enumerate(prompts):
                            r = decode(m, p, a.n, heads, temp, j, dev,
                                       gate=gate, kv=kv)
                            outs[kv, j] = r[0]
                            if kv:
                                tpp.append(len(r[0]) / r[1])
                        sync()
                        ms[kv] = (time.time() - t0) * 1000 / (
                            a.n * len(prompts))
                    same = sum(outs[False, j] == outs[True, j]
                               for j in range(len(prompts)))
                    key = (temp,)
                    base.setdefault(key, ms[True])
                    print(f"{'greedy' if temp == 0 else 'sampled':<10} "
                          f"{heads:>5} {gate:>5.1f} {np.mean(tpp):>9.2f} "
                          f"{ms[False]:>17.2f} {ms[True]:>14.2f} "
                          f"{ms[False] / ms[True]:>14.2f}x "
                          f"{same:>8}/{len(prompts)}", flush=True)


if __name__ == "__main__":
    main()
