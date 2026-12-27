"""Corpus three: Python source code, harvested locally from .venv (no download).

Code is the most different register available: rigid indentation, brackets that
must balance across hundreds of characters, camelCase and snake_case, no
sentences. File boundaries get the separator id 0, same convention as stories.

    .venv/bin/python prep_code.py
"""
import collections
import glob
import json
from pathlib import Path

import numpy as np

SEP = "\x00"
MAX_CHARS = 60_000_000


def main():
    files = sorted(glob.glob(".venv/lib/python3.12/**/*.py", recursive=True))
    parts, total = [], 0
    for f in files:
        try:
            t = Path(f).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        parts.append(t)
        total += len(t) + 1
        if total > MAX_CHARS:
            break
    text = SEP.join(parts) + SEP
    counts = collections.Counter(text)
    print(f"{len(parts):,} files, {len(text):,} chars, {len(counts)} distinct")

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
    cut = bounds[int(len(bounds) * 0.95)] + 1        # split on a FILE boundary
    out = Path("code_data")
    out.mkdir(exist_ok=True)
    np.save(out / "char_train.npy", ids[:cut])
    np.save(out / "char_val.npy", ids[cut:])
    json.dump({"itos": itos, "n_stories": len(bounds)},
              open(out / "char_meta.json", "w"), ensure_ascii=False)
    print(f"dropped {len(rare)} rare chars, vocabulary {len(itos)}")
    print(f"train {cut:,} / val {len(ids) - cut:,} -> code_data/char_*")


if __name__ == "__main__":
    main()
