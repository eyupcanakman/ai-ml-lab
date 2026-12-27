"""Does batch_decode.greedy_batch give the same tokens as the reference
decoder (spec_decode.decode, heads=1, greedy, KV cache, batch 1)?

Prompts: puzzle test items (eval_puzzles.py format), arithmetic test
problems (gen_spec.py format) and translation sources (eval_translate.py
format), with each eval's own stop rule. Prints how many continuations are
identical, and for any that differ, where and the two logit margins (a
difference is float rounding only if the reference's top two logits were
nearly tied there).

    .venv/bin/python check_batch_decode.py CKPT [--per 2] [--device cpu]
"""
import argparse
import json
import random
import re
import time

import numpy as np
import torch

from batch_decode import greedy_batch
from build_tok4 import Fold
from build_tokenizer import make_encoder
from spec_decode import decode
from test_token_model import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--per", type=int, default=2, help="puzzle items per task")
    ap.add_argument("--arith", type=int, default=24)
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    meta = json.load(open("corpus5_data/tok32000_meta.json"))
    itos = meta["itos"]
    word_re = re.compile(meta["word_re"])
    enc = make_encoder([(tuple(p), n) for p, n in meta["merges"]],
                       {c: i for i, c in enumerate(meta["alphabet"])})
    fold = Fold(set(meta["alphabet"]))
    sep, nl = itos.index("\x00"), itos.index("\n")

    def encode(t):
        return np.frombuffer(b"".join(enc(w) for w in word_re.findall(t.translate(fold))),
                             dtype=np.uint16).astype(np.int64).tolist()

    def text(ids):
        return "".join(itos[t] for t in ids)

    def answer_line(ids):
        return bool(ids) and "\n" in itos[ids[-1]] and bool(
            re.search(r"(Answer|Cevap):[^\n]*\n", text(ids)))

    groups = []                                   # (name, prompts, stop, doc_end)
    by = {}
    for l in open("corpus6_txt/puzzles_test.jsonl"):
        r = json.loads(l)
        by.setdefault(r["task"], []).append(r)
    pz = []
    for task in sorted(by):
        for r in by[task][:a.per]:
            hd, sol, out = (("Question", "Solution", "Answer") if r["lang"] == "en"
                            else ("Soru", "Çözüm", "Cevap"))
            pz.append(f"{hd}: {r['q']}\n{out}:" if task == "answer_first"
                      else f"{hd}: {r['q']}\n{sol}:\n")
    groups.append(("puzzles", [encode(p) for p in pz], answer_line, sep))
    probs = [json.loads(l) for l in open("corpus4_txt/arith_test.jsonl")]
    random.Random(0).shuffle(probs)
    ar = []
    for q in probs[:a.arith]:
        if q["op"] == "word":
            ar.append(f"Question: {q['q']}\nSolution:" if q["lang"] == "en"
                      else f"Soru: {q['q']}\nÇözüm:")
        else:
            ar.append(f"Question: What is {q['q']}?\nSolution:\n" if q["lang"] == "en"
                      else f"Soru: {q['q']} kaçtır?\nÇözüm:\n")

    def arith_stop(ids):
        t = text(ids)
        return "\n\n" in t or "\x00" in t or bool(re.search(r"(Answer|Cevap):[^\n]*\n", t))
    groups.append(("arith", [encode(p) for p in ar], arith_stop, sep))
    tr = ["English: The committee will meet again next week to discuss the budget.\nTürkçe:",
          "Türkçe: Bakanlık yeni düzenlemenin önümüzdeki ay yürürlüğe gireceğini açıkladı.\nEnglish:",
          "English: Scientists found water ice near the moon's south pole.\nTürkçe:",
          "Türkçe: Maç yağmur nedeniyle ertelendi.\nEnglish:"]
    groups.append(("translate", [encode(p) for p in tr], None, nl))

    m, _ = load_model(a.ckpt, a.device)
    m.eval()
    for name, prompts, stop, de in groups:
        t0 = time.time()
        with torch.no_grad():
            ref = [decode(m, p, a.max_new, 1, 0, 0, a.device, stop=stop,
                          doc_end=de, kv=True)[0] for p in prompts]
        t1 = time.time()
        got = greedy_batch(m, prompts, a.max_new, stop=stop, doc_end=de,
                           batch=a.batch)
        t2 = time.time()
        same = sum(r == g for r, g in zip(ref, got))
        print(f"{name}: {same}/{len(prompts)} identical; "
              f"{sum(map(len, ref)):,} tokens; batch-1 {t1 - t0:.1f}s, "
              f"batched {t2 - t1:.1f}s", flush=True)
        for p, r, g in zip(prompts, ref, got):
            if r == g:
                continue
            j = next((i for i in range(min(len(r), len(g))) if r[i] != g[i]),
                     min(len(r), len(g)))
            with torch.no_grad():
                lg = m(torch.tensor([p + r[:j]], device=a.device))[0, -1].float()
            top = lg.topk(2).values
            print(f"  DIFF at token {j}: ref {text(r[j:j + 8])!r} batched "
                  f"{text(g[j:j + 8])!r}; reference top-2 logit gap "
                  f"{(top[0] - top[1]).item():.2e}")


if __name__ == "__main__":
    main()
