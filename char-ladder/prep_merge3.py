"""Merge THREE corpora: TinyStories (170M) + enwik8 (95M) + Python code (~57M).

Same rules as prep_merge.py: TinyStories ids unchanged, the others remapped into
a union vocabulary; primary val stays the TinyStories val so the main scoreboard
number remains comparable; each extra corpus contributes its own val card
(enwik8_val.npy, code_val.npy) which test_avg_model.py reports separately.

    .venv/bin/python prep_merge3.py
"""
import json
from pathlib import Path

import numpy as np


def remap_into(itos, stoi, other_itos):
    remap = np.zeros(len(other_itos), dtype=np.uint8)
    for i, c in enumerate(other_itos):
        if i == 0:
            continue                          # id 0 is the shared separator slot
        if c not in stoi:
            stoi[c] = len(itos)
            itos.append(c)
        remap[i] = stoi[c]
    return remap


def main():
    s_train = np.load("stories_data/char_big_train.npy")
    s_itos = json.load(open("stories_data/char_meta.json"))["itos"]
    itos = list(s_itos)
    stoi = {c: i for i, c in enumerate(itos)}

    blocks, extra_vals = [s_train], {}
    for name in ("enwik8", "code"):
        d = Path(f"{name}_data")
        o_itos = json.load(open(d / "char_meta.json"))["itos"]
        remap = remap_into(itos, stoi, o_itos)
        blocks += [np.array([0], np.uint8), remap[np.load(d / "char_train.npy")]]
        extra_vals[name] = remap[np.load(d / "char_val.npy")]
    assert len(itos) <= 256, f"merged vocabulary {len(itos)} exceeds uint8"

    out = Path("merged3_data")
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
