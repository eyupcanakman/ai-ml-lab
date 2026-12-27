"""Text for the SmallThinker piece test (the data step). Plain text, so the G4
session tokenizes it with SmallThinker's own (Qwen2) tokenizer.

  score_<domain>.txt  the Granite test's 12 domains, 120,000 chars each
                      (corpus3's 10 cards via compare_hf.domain_texts, plus
                      fresh Wikipedia EN/TR from corpus3_fresh)
  train.txt           corpus6 training text for the predictors: 125 spans
                      of 200,000 of our tokens (25M, ~20M+ Qwen tokens),
                      evenly spread over the 7.78B-token file; documents
                      split by a blank line, as in the scoring texts

    nice -n 10 .venv/bin/python remote_experts/pieces_text.py
then push kaggle/pieces_text/ as the dataset <private-dataset>.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from compare_hf import domain_texts  # noqa: E402

OUT = os.path.join(ROOT, "kaggle", "pieces_text")
CHARS, SPANS, SPAN = 120_000, 125, 200_000


def main():
    os.chdir(ROOT)
    os.makedirs(OUT, exist_ok=True)
    texts = domain_texts("corpus3_data", CHARS)
    base = json.load(open("corpus3_fresh/char_meta.json"))["itos"]
    for name in ("freshen", "freshtr"):
        ids = np.load(f"corpus3_fresh/{name}_val.npy")[:CHARS]
        texts[name] = "".join(base[i] for i in ids).replace("\x00", "\n\n")
    assert len(texts) == 12, sorted(texts)
    for d, t in texts.items():
        assert len(t) >= 0.95 * CHARS, (d, len(t))
        open(f"{OUT}/score_{d}.txt", "w").write(t)
        print(f"score_{d}.txt {len(t):,} chars", flush=True)

    itos = json.load(open("corpus6_data/tok32000_meta.json"))["itos"]
    tok = np.load("corpus6_data/tok32000_train.npy", mmap_mode="r")
    starts = np.linspace(0, len(tok) - SPAN, SPANS).astype(np.int64)
    n = 0
    with open(f"{OUT}/train.txt", "w") as f:
        for s in starts:
            t = "".join(itos[i] for i in tok[s:s + SPAN])
            # drop the partial first and last documents of the span
            parts = t.split("\x00")[1:-1]
            f.write("\n\n".join(parts) + "\n\n")
            n += sum(len(p) for p in parts)
    print(f"train.txt {n:,} chars from {SPANS} spans of {SPAN:,} tokens",
          flush=True)
    meta = {"chars_per_domain": CHARS, "spans": SPANS, "span_tokens": SPAN,
            "span_starts": starts.tolist(), "domains": sorted(texts)}
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
    json.dump({"title": "<private-dataset>",
               "id": "<private-dataset>",
               "licenses": [{"name": "other"}]},
              open(f"{OUT}/dataset-metadata.json", "w"))


if __name__ == "__main__":
    main()
