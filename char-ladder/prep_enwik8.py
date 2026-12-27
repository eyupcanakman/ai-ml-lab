"""enwik8: the first 100MB of English Wikipedia -- the classic char-level benchmark.

Differences from TinyStories, handled here:
  - it is one continuous XML-ish text, no stories, so there is NO separator.
    id 0 is reserved for a placeholder that never occurs; the position feature
    saturates at its cap and goes inert, and sampling never sees a stop signal.
  - published enwik8 numbers model raw BYTES, so we do too: each byte becomes
    one symbol (shown as its latin-1 character), rare bytes (<100 occurrences)
    deleted like always. Split: first 95% train, last 5% val, by position.

    .venv/bin/python prep_enwik8.py
"""
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

DATA = Path("enwik8_data")
URL = "http://mattmahoney.net/dc/enwik8.zip"


def main():
    DATA.mkdir(exist_ok=True)
    z = DATA / "enwik8.zip"
    if not z.exists():
        print("downloading enwik8 (36 MB) ...")
        urllib.request.urlretrieve(URL, z)
    raw = np.frombuffer(zipfile.ZipFile(z).read("enwik8"), dtype=np.uint8)
    print(f"{len(raw):,} bytes, {len(np.unique(raw))} distinct")

    counts = np.bincount(raw, minlength=256)
    keep = raw[counts[raw] >= 100]                 # delete rare bytes, as always
    dropped = int((counts > 0).sum() - (counts[counts >= 100] >= 100).sum())
    order = np.argsort(counts)[::-1]
    order = [int(b) for b in order if counts[b] >= 100]
    itos = ["\x00"] + [chr(b) for b in order]      # id 0 = unused placeholder
    lut = np.zeros(256, dtype=np.uint8)
    for i, b in enumerate(order):
        lut[b] = i + 1
    ids = lut[keep]

    cut = int(len(ids) * 0.95)
    np.save(DATA / "char_train.npy", ids[:cut])
    np.save(DATA / "char_val.npy", ids[cut:])
    json.dump({"itos": itos, "n_stories": 0}, open(DATA / "char_meta.json", "w"),
              ensure_ascii=False)
    print(f"dropped {dropped} rare byte values, vocabulary {len(itos)}")
    print(f"train {cut:,} / val {len(ids) - cut:,} -> enwik8_data/char_*")


if __name__ == "__main__":
    main()
