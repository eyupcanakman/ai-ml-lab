"""Generation tests with sampled checked decoding, 3 heads (2026-10-11,
speculative sampling with heads A+B+C; the text has exactly
head A's sampling distribution, 2.03 tokens per pass at temperature 0.8).

1. one held-out document per source: prompt = its first 64 tokens
2. hand-written prompts (stories, facts, code, arithmetic, translation)
3. temperature 0.5 / 0.8 / 1.0 on two prompts
4. arithmetic accuracy on corpus4_txt/arith_test.jsonl (problems never
   in training), sampled 0.8 vs greedy (greedy = 4 heads, exact)

    .venv/bin/python gen_spec.py models/c5_4ep/final/c5_4ep_s0.pt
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

SEP = "\x00"
SOURCES = ["en_wiki", "en_news", "en_tinystories", "en_dialogue",
           "en_textbooks", "code", "math", "tr_wiki", "tr_news",
           "tr_stories", "tr_evrimagaci", "tr_forum"]
HAND = [
    "Once upon a time, a little girl named Elif found a key in the garden.",
    "Bir zamanlar küçük bir köyde yaşlı bir balıkçı yaşarmış.",
    "The capital of Turkey is",
    "Türkiye'nin başkenti",
    "Photosynthesis is the process by which",
    "Evrim teorisine göre canlılar",
    "def is_prime(n):\n",
    "Question: Ali has 12 apples. He gives 5 apples to Elif. How many "
    "apples does Ali have now?\nSolution:",
    "English: The weather is very nice today, let's go to the park.\n"
    "Türkçe:",
    "Türkçe: Yarın sabah erken kalkıp kahvaltı hazırlayacağım.\nEnglish:",
    "My favourite book is",
    "En sevdiğim yemek",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--heads", type=int, default=3)
    ap.add_argument("--gate", type=float, default=0.0,
                    help="confidence gate for drafts (#4; 0 = off). 4 heads "
                         "at 0.2 ties 3 heads ungated when sampling and is "
                         "best for greedy (results/gate_sweep_*)")
    ap.add_argument("--arith", type=int, default=120)
    ap.add_argument("--only-arith", action="store_true")
    ap.add_argument("--no-doc-end", action="store_true",
                    help="keep generating past the end-of-document token "
                         "(default: stop there; what follows is a new, "
                         "unrelated document)")
    ap.add_argument("--batch", type=int, default=32,
                    help="greedy arithmetic: problems decoded together "
                         "(batch_decode.py, same text); 0 = one at a time")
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

    def text(ids):
        return "".join(itos[t] for t in ids)

    dev = a.device
    m, _ = load_model(a.ckpt, dev)
    m.eval()

    doc_end = None if a.no_doc_end else itos.index(SEP)

    def gen(prompt_ids, n, temp, seed, heads=a.heads, stop=None):
        # a model without branches (the corpus6 run, --mtp 0) decodes with
        # head A alone: greedy text is the same, sampling keeps head A's
        # distribution, only the tokens per pass drop to 1
        heads = min(heads, 1 + len(getattr(m, "mtp", [])))
        if dev == "mps":
            torch.mps.synchronize()
        t0 = time.time()
        out, passes, *_ = decode(m, prompt_ids, n, heads, temp, seed, dev,
                                 stop, doc_end, a.gate)
        if dev == "mps":
            torch.mps.synchronize()
        k = max(1, len(out))
        return out, k / passes, (time.time() - t0) * 1000 / k

    def show(out, n):
        """text, marked when the model closed the document early"""
        return text(out) + (" [end of document]" if len(out) < n else "")

    stats = []
    with torch.no_grad():
        if not a.only_arith:
            print(f"=== 1. held-out documents: first 64 tokens -> {a.n} sampled "
                  f"tokens, {a.heads} heads, temperature {a.temp}")
            for src in SOURCES:
                docs = open(f"corpus5_txt/{src}_val.txt",
                            encoding="utf-8").read().split(SEP)
                # the first long document (short-story sources: the longest)
                doc = next((d for d in docs if len(d) > 1500),
                           max(docs, key=len))
                p = encode(doc)[:64]
                out, tpp, ms = gen(p, a.n, a.temp, 0)
                stats.append((src, tpp, ms))
                print(f"\n--- {src}   ({tpp:.2f} tokens/pass, {ms:.1f} ms/token)"
                      f"\nPROMPT: {text(p)}\n>>> {show(out, a.n)}")

            print(f"\n\n=== 2. hand-written prompts ({a.n} tokens, "
                  f"temperature {a.temp}; seeds 0 and 1)")
            for h in HAND:
                p = encode(h)
                for seed in (0, 1):
                    out, tpp, ms = gen(p, a.n, a.temp, seed)
                    stats.append(("hand", tpp, ms))
                    print(f"\n--- seed {seed}  ({tpp:.2f} tokens/pass)\n"
                          f"PROMPT: {h}\n>>> {show(out, a.n)}")

            print("\n\n=== 3. temperature")
            for h in (HAND[0], HAND[1]):
                p = encode(h)
                for temp in (0.5, 0.8, 1.0):
                    out, tpp, ms = gen(p, 120, temp, 0)
                    print(f"\n--- temperature {temp}  ({tpp:.2f} tokens/pass)\n"
                          f"PROMPT: {h}\n>>> {show(out, 120)}")

        if not a.arith:
            probs = []
        print("\n\n=== 4. arithmetic accuracy, held-out problems")
        probs = [json.loads(l) for l in open("corpus4_txt/arith_test.jsonl")]
        random.Random(0).shuffle(probs)
        probs = probs[:a.arith]
        def stop(ids):              # blank line, or a finished answer line
            t = text(ids)
            return "\n\n" in t or SEP in t or bool(
                re.search(r"(Answer|Cevap):[^\n]*\n", t))

        for mode, temp, heads in () if not a.arith else (("sampled 0.8, 3 heads", 0.8, 3),
                                  ("greedy, 4 heads (= 1-head greedy)", 0,
                                   4)):
            ok, by, tpps, wrong = 0, {}, [], []
            # the training formats (gen_phase2.py)
            prs = [(f"Question: {q['q']}\nSolution:" if q["lang"] == "en"
                    else f"Soru: {q['q']}\nÇözüm:") if q["op"] == "word" else
                   (f"Question: What is {q['q']}?\nSolution:\n"
                    if q["lang"] == "en" else f"Soru: {q['q']} kaçtır?\nÇözüm:\n")
                   for q in probs]
            # greedy: all problems step together with head A alone
            # (batch_decode.py; the same text as the checked decoding)
            outs = (greedy_batch(m, [encode(p) for p in prs], 160, stop=stop,
                                 doc_end=doc_end, batch=a.batch)
                    if temp == 0 and a.batch else None)
            for j, (q, pr) in enumerate(zip(probs, prs)):
                if outs is None:
                    out, tpp, _ = gen(encode(pr), 160, temp, j, heads, stop)
                    tpps.append(tpp)
                else:
                    out = outs[j]
                t = text(out)
                # the whole answer line: division answers are
                # "1 remainder 5" / "1 kalan 5"
                got = re.search(r"(?:Answer|Cevap):[ \t]*([^\n\x00]*)", t)
                right = bool(got) and got.group(1).strip().rstrip(
                    ".") == q["answer"]
                ok += right
                if not right and len(wrong) < 6:
                    wrong.append(f"{pr!r}\n>>> {t!r}  (true {q['answer']})")
                by.setdefault(q["op"], []).append(right)
                if j < 3:
                    print(f"\n[{mode}] {pr!r}\n>>> {t!r}  "
                          f"(true {q['answer']}: {'right' if right else 'WRONG'})")
            if outs is not None:
                mode = f"greedy, head A, batched {a.batch}"
            elif not getattr(m, "mtp", None):
                mode = mode.split(",")[0] + ", head A only (the model has no branches)"
            tp = f"{np.mean(tpps):.2f} tokens/pass" if tpps else "batched"
            print(f"\n{mode}: {ok}/{len(probs)} = {ok / len(probs):.1%} "
                  f"right, {tp}; by operation: "
                  + ", ".join(f"{o} {np.mean(v):.0%} (n={len(v)})"
                              for o, v in sorted(by.items())))
            print("wrong answers (first 6):\n" + "\n".join(wrong))

    if a.only_arith:
        return
    print("\n\n=== tokens per pass, sections 1-2 (sampled, "
          f"{a.heads} heads, temperature {a.temp})")
    for src, tpp, ms in stats[:len(SOURCES)]:
        print(f"{src:<15} {tpp:.2f}  ({ms:.1f} ms/token)")
    h = [s[1] for s in stats[len(SOURCES):]]
    print(f"{'hand-written':<15} {np.mean(h):.2f} (mean of {len(h)})")


if __name__ == "__main__":
    main()
