"""Translation benchmark for the corpus6 eval suite (2026-10-11):
WMT newstest 2016-2018 English<->Turkish (never in our training data), the
model prompted in the phase-2 format and decoded greedily, scored with chrF.

    English: <source>\\nTürkçe:      ->  model writes the line
    Türkçe: <source>\\nEnglish:      ->  model writes the line

chrF (Popovic 2015) is implemented here the sacrebleu way: character
n-grams n = 1..6 with spaces removed, counts summed over the whole test
set, precision and recall averaged over n, F with recall weighted
beta = 2. Range 0-100, higher is better. Reference text is folded into the
model's alphabet first (build_tok4.Fold), as the training text was.

Decoding: checked greedy with every head the model has (4 for the
corpus5 models), gate 0.2, KV cache (the output is
exactly head A's greedy text; the heads only make it faster). --batch N
(default 32): N sentences step together with head A alone (batch_decode.py,
the same greedy text; checked by check_batch_decode.py).

    .venv/bin/python eval_translate.py models/c5_4ep/final/c5_4ep_s0.pt
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from batch_decode import greedy_batch
from build_tok4 import Fold
from build_tokenizer import make_encoder
from spec_decode import decode
from test_token_model import load_model

DATA = Path("eval_data/newstest_entr")
SETS = [("wmt/wmt16", "tr-en"), ("wmt/wmt17", "tr-en"), ("wmt/wmt18", "tr-en")]


def fetch():
    """newstest 2016-2018 tr-en test splits -> eval_data/newstest_entr/"""
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    for repo, cfg in SETS:
        f = hf_hub_download(repo, f"{cfg}/test-00000-of-00001.parquet",
                            repo_type="dataset", local_dir=DATA / repo.split("/")[1])
        for t in pd.read_parquet(f)["translation"]:
            rows.append({"set": repo.split("/")[1], "en": t["en"], "tr": t["tr"]})
    return rows


def chrf(hyps, refs, n_max=6, beta=2.0):
    match, hyp_n, ref_n = np.zeros(n_max), np.zeros(n_max), np.zeros(n_max)
    for h, r in zip(hyps, refs):
        h, r = h.replace(" ", ""), r.replace(" ", "")
        for n in range(1, n_max + 1):
            hc = Counter(h[i:i + n] for i in range(len(h) - n + 1))
            rc = Counter(r[i:i + n] for i in range(len(r) - n + 1))
            match[n - 1] += sum((hc & rc).values())
            hyp_n[n - 1] += sum(hc.values())
            ref_n[n - 1] += sum(rc.values())
    p = np.mean(np.where(hyp_n > 0, match / np.maximum(hyp_n, 1), 0))
    r = np.mean(np.where(ref_n > 0, match / np.maximum(ref_n, 1), 0))
    return 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if p + r else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--per-dir", type=int, default=400,
                    help="sentences per direction (fixed sample)")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--batch", type=int, default=32,
                    help="sentences decoded together, head A greedy "
                         "(batch_decode.py: the same text as the checked "
                         "multi-head decoding); 0 = one at a time")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    rows = fetch()
    rng = np.random.default_rng(0)
    pick = rng.choice(len(rows), a.per_dir, replace=False)
    meta = json.load(open("corpus5_data/tok32000_meta.json"))
    itos = meta["itos"]
    word_re = re.compile(meta["word_re"])
    enc = make_encoder([(tuple(p), n) for p, n in meta["merges"]],
                       {c: i for i, c in enumerate(meta["alphabet"])})
    fold = Fold(set(meta["alphabet"]))

    def encode(t):
        return np.frombuffer(b"".join(enc(w) for w in word_re.findall(t)),
                             dtype=np.uint16).astype(np.int64).tolist()

    nl = itos.index("\n")
    for path in a.ckpts:
        m, _ = load_model(path, a.device)
        m.eval()
        heads = 1 + len(getattr(m, "mtp", []))   # all the model has (<= 4)
        res = {}
        for src, tgt, lab_s, lab_t in (("en", "tr", "English", "Türkçe"),
                                       ("tr", "en", "Türkçe", "English")):
            srcs = [rows[i][src].translate(fold).strip() for i in pick]
            refs = [rows[i][tgt].translate(fold).strip() for i in pick]
            prompts = [encode(f"{lab_s}: {s}\n{lab_t}:") for s in srcs]
            if a.batch:
                outs = greedy_batch(m, prompts, a.max_new, doc_end=nl,
                                    batch=a.batch)
            else:
                with torch.no_grad():
                    outs = [decode(m, p, a.max_new, heads, 0, 0, a.device,
                                   gate=0.2, kv=True, doc_end=nl)[0]
                            for p in prompts]
            hyps = ["".join(itos[t] for t in o).strip() for o in outs]
            ex = list(zip(srcs, hyps, refs))[:3]
            res[f"{src}->{tgt}"] = chrf(hyps, refs)
            print(f"{path}  {src}->{tgt}: chrF {res[f'{src}->{tgt}']:.2f} "
                  f"({len(hyps)} sentences)", flush=True)
            for s, h, r in ex:
                print(f"   SRC {s[:150]}\n   OUT {h[:150]}\n   REF {r[:150]}")
        print(json.dumps({"model": path, **{k: round(v, 2)
                                            for k, v in res.items()}}))


if __name__ == "__main__":
    main()
