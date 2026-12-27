"""Puzzle test sets for the corpus6 eval suite: held-out instances of the 16
gen_puzzles.py tasks (corpus6_txt/puzzles_test.jsonl, never in training).

The model gets the training format's opening (gen_puzzles.render):
    Question: <q>\\nSolution:\\n      -> writes the steps, then "Answer: ..."
    Question: <q>\\nAnswer:           (answer_first: the answer comes before
                                       the steps, so it is written cold)
in Turkish with Soru / Çözüm / Cevap. Greedy decoding with head A (KV
cache), stopped at the end of the answer line or the end of the document;
--batch sequences step together (batch_decode.py, same tokens).
Right = the answer line equals the stored answer exactly (both folded into
the model's alphabet, as the training text was).

    .venv/bin/python eval_puzzles.py ckpt1.pt [ckpt2.pt ...] [--per 100]
"""
import argparse
import json
import random
import re
from collections import defaultdict

import numpy as np
import torch

from batch_decode import greedy_batch
from build_tok4 import Fold
from build_tokenizer import make_encoder
from spec_decode import decode
from test_token_model import load_model

TEST = "corpus6_txt/puzzles_test.jsonl"
ANS = re.compile(r"(?:Answer|Cevap):[ \t]*([^\n\x00]*)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--per", type=int, default=100, help="items per task")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32,
                    help="sequences decoded together (batch_decode.py; same "
                         "tokens as one at a time, check_batch_decode.py); "
                         "0 = the one-at-a-time reference decoder")
    ap.add_argument("--dump", default="", help="append per-item results (jsonl)")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    meta = json.load(open("corpus5_data/tok32000_meta.json"))
    itos = meta["itos"]
    word_re = re.compile(meta["word_re"])
    enc = make_encoder([(tuple(p), n) for p, n in meta["merges"]],
                       {c: i for i, c in enumerate(meta["alphabet"])})
    fold = Fold(set(meta["alphabet"]))
    sep = itos.index("\x00")

    def encode(t):
        return np.frombuffer(b"".join(enc(w) for w in word_re.findall(t)),
                             dtype=np.uint16).astype(np.int64).tolist()

    def text(ids):
        return "".join(itos[t] for t in ids)

    rows = [json.loads(l) for l in open(TEST)]
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    pick = []
    for task in sorted(by):
        rs = by[task][:]
        random.Random(task).shuffle(rs)
        pick += rs[:a.per]
    print(f"{len(pick)} items, {len(by)} tasks (up to {a.per} each)")

    prompts, firsts = [], []
    for r in pick:
        head, sol, out = (("Question", "Solution", "Answer")
                          if r["lang"] == "en" else ("Soru", "Çözüm", "Cevap"))
        q = r["q"].translate(fold)
        first = r["task"] == "answer_first"
        prompts.append(f"{head}: {q}\n{out}:" if first
                       else f"{head}: {q}\n{sol}:\n")
        firsts.append(first)

    # both stop rules can only turn true on a token containing a newline,
    # so the text is rebuilt only then (same stops, less Python per step)
    def stop_first(ids):
        return bool(ids) and "\n" in itos[ids[-1]]

    def stop_ans(ids):
        return bool(ids) and "\n" in itos[ids[-1]] and bool(
            re.search(r"(Answer|Cevap):[^\n]*\n", text(ids)))

    for path in a.ckpts:
        m, _ = load_model(path, a.device)
        m.eval()
        outs = [None] * len(pick)
        for first, stop in ((True, stop_first), (False, stop_ans)):
            sel = [i for i in range(len(pick)) if firsts[i] == first]
            ps = [encode(prompts[i]) for i in sel]
            if a.batch:
                got = greedy_batch(m, ps, a.max_new, stop=stop, doc_end=sep,
                                   batch=a.batch)
            else:
                with torch.no_grad():
                    got = [decode(m, p, a.max_new, 1, 0, 0, a.device,
                                  stop=stop, doc_end=sep, kv=True)[0] for p in ps]
            for i, g in zip(sel, got):
                outs[i] = g
        hit, shown, dump = defaultdict(list), defaultdict(int), []
        for r, pr, first, ids in zip(pick, prompts, firsts, outs):
            t = text(ids)
            got = (t.split("\n")[0].strip() if first
                   else (ANS.findall(t) or [""])[-1].strip())
            ok = got == r["answer"].translate(fold).strip()
            hit[r["task"]].append(ok)
            dump.append({"task": r["task"], "lang": r["lang"], "q": r["q"],
                         "answer": r["answer"], "got": got, "ok": ok})
            if shown[r["task"]] < 1:
                shown[r["task"]] += 1
                print(f"[{r['task']}/{r['lang']}] {pr!r}\n  >>> {t[-200:]!r}"
                      f"\n  true {r['answer']!r}  {'OK' if ok else 'WRONG'}",
                      flush=True)
        if a.dump:
            with open(a.dump, "a", encoding="utf-8") as f:
                for d in dump:
                    f.write(json.dumps({"model": path, **d}, ensure_ascii=False) + "\n")
        print(f"\n===== {path}")
        row = {"model": path}
        for task in sorted(hit):
            row[task] = round(float(np.mean(hit[task])), 4)
            print(f"{task:<16} {np.mean(hit[task]):6.1%}  (n={len(hit[task])})")
        row["mean"] = round(float(np.mean([row[t] for t in hit])), 4)
        print(f"MEAN over tasks {row['mean']:.1%}")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
