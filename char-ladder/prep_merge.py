"""Merge the big TinyStories corpus and enwik8 into one training corpus.

Design decisions that keep the experiment readable:
  - union vocabulary: TinyStories ids stay EXACTLY as they were (so id 0 is
    still the story separator), enwik8 symbols are remapped, new ones appended.
  - the primary val file stays the TinyStories val, so training printouts and
    the scoreboard remain comparable with every previous number.
  - the enwik8 val is saved separately (merged_data/enwik8_val.npy) and
    test_mlp_torch.py reports it as a second line. One model, two report cards.
  - no shuffling: [stories | separator | enwik8]. Batches sample positions
    uniformly, so the model sees ~64% stories / ~36% wikipedia by size.

    .venv/bin/python prep_merge.py
"""
import json
from pathlib import Path

import numpy as np


def main():
    s_train = np.load("stories_data/char_big_train.npy")
    s_val = np.load("stories_data/char_val.npy")
    s_itos = json.load(open("stories_data/char_meta.json"))["itos"]
    e_train = np.load("enwik8_data/char_train.npy")
    e_val = np.load("enwik8_data/char_val.npy")
    e_itos = json.load(open("enwik8_data/char_meta.json"))["itos"]

    itos = list(s_itos)
    stoi = {c: i for i, c in enumerate(itos)}
    remap = np.zeros(len(e_itos), dtype=np.uint8)
    shared = 0
    for i, c in enumerate(e_itos):
        if i == 0:
            continue                      # enwik8's id 0 placeholder never occurs
        if c in stoi:
            shared += 1
        else:
            stoi[c] = len(itos)
            itos.append(c)
        remap[i] = stoi[c]
    assert len(itos) <= 256, "merged vocabulary must fit in uint8"

    out = Path("merged_data")
    out.mkdir(exist_ok=True)
    train = np.concatenate([s_train, np.array([0], np.uint8), remap[e_train]])
    np.save(out / "char_train.npy", train)
    np.save(out / "char_val.npy", s_val)              # primary: TinyStories val
    np.save(out / "enwik8_val.npy", remap[e_val])     # secondary report card
    json.dump({"itos": itos, "n_stories": int((train == 0).sum())},
              open(out / "char_meta.json", "w"), ensure_ascii=False)
    print(f"vocabulary: {len(s_itos)} stories + {len(e_itos) - 1} enwik8 "
          f"({shared} shared) -> {len(itos)} merged")
    print(f"train {len(train):,} chars ({len(s_train) / len(train):.0%} stories, "
          f"{len(e_train) / len(train):.0%} wikipedia)")
    print(f"wrote merged_data/char_train.npy, char_val.npy (tinystories), "
          f"enwik8_val.npy, char_meta.json")


if __name__ == "__main__":
    main()
