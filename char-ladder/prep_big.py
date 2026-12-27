"""Build a BIGGER TinyStories training corpus that stays comparable with everything.

Two invariants make the 10x-data experiment controlled:
  - SAME vocabulary: characters are encoded with the existing stories_data/char
    itos; anything outside it is deleted, exactly like the original min-count rule.
  - SAME validation split: char_big_val.npy is a copy of char_val.npy. The train
    file and valid file of TinyStories contain disjoint stories, so nothing leaks.
Only the amount of training text changes, so any score change is the data's doing.

    .venv/bin/python prep_big.py                       # 170M chars (10x current)
    .venv/bin/python prep_big.py --max-chars 500000000
"""
import argparse
import json
import shutil

import numpy as np

from prep_stories import SEP, SEP_RE, download


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chars", type=int, default=170_000_000)
    ap.add_argument("--out", default="stories_data/char_big")
    args = ap.parse_args()

    path = download("train")                       # 1.9 GB, cached after first run
    with open(path, encoding="utf-8") as f:        # read only what we need + slack
        text = f.read(args.max_chars + 5_000_000)
    text = SEP_RE.sub(SEP, text)
    text = text[:text.rfind(SEP, 0, args.max_chars) + 1]   # end on a story boundary

    meta = json.load(open("stories_data/char_meta.json"))
    itos = meta["itos"]
    stoi = {c: i for i, c in enumerate(itos)}
    alien = set(text) - set(itos)
    text = text.translate({ord(c): None for c in alien})
    print(f"{len(text):,} chars kept, {len(alien)} characters outside the "
          f"existing vocabulary deleted")

    ids32 = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    lut = np.zeros(int(ids32.max()) + 1, dtype=np.uint8)
    for c, i in stoi.items():
        lut[ord(c)] = i
    ids = lut[ids32]

    np.save(f"{args.out}_train.npy", ids)
    shutil.copy("stories_data/char_val.npy", f"{args.out}_val.npy")
    json.dump(meta, open(f"{args.out}_meta.json", "w"), ensure_ascii=False)
    print(f"{int((ids == 0).sum()):,} stories -> {args.out}_train.npy "
          f"({len(ids):,} chars), val copied unchanged")


if __name__ == "__main__":
    main()
