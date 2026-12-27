"""Corpus four: AG News -- ~120k real news headlines + article leads (~28M chars).

Journalistic register: terse sentences, datelines, names, numbers, money. Each
article gets the separator id 0, same convention as stories and code files.

    .venv/bin/python prep_news.py
"""
import collections
import csv
import io
import json
import urllib.request
from pathlib import Path

import numpy as np

SEP = "\x00"
URLS = ["https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv",
        "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv"]


def main():
    DATA = Path("news_data")
    DATA.mkdir(exist_ok=True)
    rows = []
    for url in URLS:
        raw = DATA / Path(url).name
        if not raw.exists():
            print(f"downloading {url} ...")
            urllib.request.urlretrieve(url, raw)
        for _, title, desc in csv.reader(io.StringIO(raw.read_text(encoding="utf-8"))):
            rows.append(f"{title.strip()}. {desc.strip()}".replace("\\", " "))
    text = SEP.join(rows) + SEP
    counts = collections.Counter(text)
    print(f"{len(rows):,} articles, {len(text):,} chars, {len(counts)} distinct")

    rare = {c for c, n in counts.items() if n < 100}
    text = text.translate({ord(c): None for c in rare})
    keep = [c for c, _ in collections.Counter(text).most_common() if c != SEP]
    itos = [SEP] + keep
    stoi = {c: i for i, c in enumerate(itos)}
    assert len(itos) <= 256

    ids32 = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    lut = np.zeros(int(ids32.max()) + 1, dtype=np.uint8)
    for c, i in stoi.items():
        lut[ord(c)] = i
    ids = lut[ids32]

    bounds = np.flatnonzero(ids == 0)
    cut = bounds[int(len(bounds) * 0.95)] + 1        # split on an ARTICLE boundary
    np.save(DATA / "char_train.npy", ids[:cut])
    np.save(DATA / "char_val.npy", ids[cut:])
    json.dump({"itos": itos, "n_stories": len(bounds)},
              open(DATA / "char_meta.json", "w"), ensure_ascii=False)
    print(f"dropped {len(rare)} rare chars, vocabulary {len(itos)}")
    print(f"train {cut:,} / val {len(ids) - cut:,} -> news_data/char_*")


if __name__ == "__main__":
    main()
