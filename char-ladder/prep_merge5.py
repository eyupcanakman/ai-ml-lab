"""Merge FIVE corpora: TinyStories + enwik8 + code + news + books.

Same rules as merge4: TinyStories ids unchanged, others remapped into the
union vocabulary, primary val = TinyStories val, one extra val card each.

    .venv/bin/python prep_merge5.py
"""
import json
from pathlib import Path

import numpy as np

from prep_merge3 import remap_into


def main():
    s_train = np.load("stories_data/char_big_train.npy")
    itos = list(json.load(open("stories_data/char_meta.json"))["itos"])
    stoi = {c: i for i, c in enumerate(itos)}

    blocks, extra_vals = [s_train], {}
    for name in ("enwik8", "code", "news", "books"):
        d = Path(f"{name}_data")
        remap = remap_into(itos, stoi, json.load(open(d / "char_meta.json"))["itos"])
        blocks += [np.array([0], np.uint8), remap[np.load(d / "char_train.npy")]]
        extra_vals[name] = remap[np.load(d / "char_val.npy")]
    assert len(itos) <= 256, f"merged vocabulary {len(itos)} exceeds uint8"

    out = Path("merged5_data")
    out.mkdir(exist_ok=True)
    train = np.concatenate(blocks)
    np.save(out / "char_train.npy", train)
    np.save(out / "char_val.npy", np.load("stories_data/char_val.npy"))
    for name, v in extra_vals.items():
        np.save(out / f"{name}_val.npy", v)
    json.dump({"itos": itos, "n_stories": int((train == 0).sum())},
              open(out / "char_meta.json", "w"), ensure_ascii=False)
    sizes = " + ".join(f"{len(b):,}" for b in blocks if len(b) > 1)
    print(f"vocabulary {len(itos)}   train {len(train):,} chars ({sizes})")
    print(f"val cards: stories (primary), {', '.join(extra_vals)}")


if __name__ == "__main__":
    main()
