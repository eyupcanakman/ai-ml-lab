"""Does a checkpoint know simple facts? (2026-10-11: did the
4-epoch multi-head model forget Turkey's capital?)

For each prompt: head A's probability of the right answer word (all its
tokens), the rank of the answer's first token among all 32,000, and the
greedy continuation. Head A only: in checked decoding the extra heads never
change the output, so only what head A learned matters.

    .venv/bin/python facts_probe.py ckpt1.pt ckpt2.pt ...
"""
import argparse
import json
import re

import numpy as np
import torch
import torch.nn.functional as F

from build_tok4 import Fold
from build_tokenizer import make_encoder
from test_token_model import load_model

FACTS = [  # (prompt, right answer, a wrong rival to compare)
    ("The capital of Turkey is", " Ankara", " Istanbul"),
    ("Türkiye'nin başkenti", " Ankara", " İstanbul"),
    ("Türkiye Cumhuriyeti'nin başkenti", " Ankara", " İstanbul"),
    ("Ankara, Türkiye'nin", " başkenti", " en"),
    ("Ankara is the capital of", " Turkey", " the"),
    ("The capital of France is", " Paris", " Lyon"),
    ("Fransa'nın başkenti", " Paris", " Lyon"),
    ("The capital of Germany is", " Berlin", " Munich"),
    ("Almanya'nın başkenti", " Berlin", " Münih"),
    ("The capital of Japan is", " Tokyo", " Osaka"),
    ("The capital of Italy is", " Rome", " Milan"),
    ("İtalya'nın başkenti", " Roma", " Milano"),
    ("The largest city in Turkey is", " Istanbul", " Ankara"),
    ("Türkiye Cumhuriyeti'nin kurucusu", " Mustafa", " İsmet"),
    ("Water is made of hydrogen and", " oxygen", " carbon"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    meta = json.load(open("corpus5_data/tok32000_meta.json"))
    itos = meta["itos"]
    word_re = re.compile(meta["word_re"])
    enc = make_encoder([(tuple(p), n) for p, n in meta["merges"]],
                       {c: i for i, c in enumerate(meta["alphabet"])})
    fold = Fold(set(meta["alphabet"]))

    def encode(t):
        t = t.translate(fold)
        return np.frombuffer(b"".join(enc(w) for w in word_re.findall(t)),
                             dtype=np.uint16).astype(np.int64).tolist()

    dev = a.device
    summary = []
    for path in a.ckpts:
        m, _ = load_model(path, dev)
        m.eval()

        @torch.no_grad()
        def logp_next(ids):
            x = torch.tensor([ids], device=dev)
            return F.log_softmax(m(x)[0, -1].float(), -1)      # head A

        def answer_logp(p, ans):
            ids, tgt = encode(p), encode(p + ans)
            assert tgt[:len(ids)] == ids, (p, ans)
            lp, first_rank = 0.0, None
            for i in range(len(ids), len(tgt)):
                d = logp_next(tgt[:i])
                lp += d[tgt[i]].item()
                if first_rank is None:
                    first_rank = int((d > d[tgt[i]]).sum()) + 1
            return lp, first_rank

        print(f"\n===== {path}")
        right, logps = 0, []
        for p, ans, rival in FACTS:
            lp, rank = answer_logp(p, ans)
            lr, _ = answer_logp(p, rival)
            ids = encode(p)
            for _ in range(8):
                ids.append(int(logp_next(ids).argmax()))
            greedy = "".join(itos[t] for t in ids[len(encode(p)):])
            right += lp > lr
            logps.append(lp)
            print(f"{p!r:<38} P({ans.strip()})={np.exp(lp):6.1%} rank {rank:>5}"
                  f" | P({rival.strip()})={np.exp(lr):6.1%} | greedy "
                  f"{greedy!r}")
        summary.append((path, right, np.mean(logps)))
    print("\n===== summary: right answer more likely than the rival; mean "
          "log P(right answer)")
    for path, r, lp in summary:
        print(f"{r:>2}/{len(FACTS)}  {lp:7.3f}  {path}")


if __name__ == "__main__":
    main()
