"""Turn TinyStories into a character-level corpus the language models can train on.

This is the `download_cifar10.py` of the language project: it exists so every training
script downstream can do `load_corpus()` and get back integers, with no parsing, no
string handling, and no surprises.

WHY CHARACTER LEVEL. Rungs 0-3 of the ladder (count table, neural bigram, MLP over a
context window) all want a SMALL vocabulary. A character vocabulary is ~90 symbols, so
the bigram count table is 90x90 = 8100 numbers, small enough to print and read with your
eyes. The same model over a 50k-token BPE vocabulary would be a 2.5-billion-entry table
that you could neither fit nor inspect. Real tokenization arrives at rung 4, where the
model is strong enough for vocabulary size to be the bottleneck instead of the teacher.

WHY A SEPARATOR CHARACTER. The raw file glues stories together with the literal text
"<|endoftext|>". At character level that would be 13 ordinary characters, and the model
would waste capacity learning to spell it. Worse, it would have no clean signal for
"this story is over", so generation would never know when to stop. We collapse it to a
single reserved symbol at id 0, which becomes both the seed for generation and the
stop signal.

    python prep_stories.py                 # 19 MB valid split, enough through rung 3
    python prep_stories.py --split train   # 1.9 GB, needed once the models get big
    python prep_stories.py --min-count 50  # be stricter about rare characters
"""
import argparse
import collections
import json
import re
import urllib.request
from pathlib import Path

import numpy as np

DATA = Path("stories_data")
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-{}.txt"
SEP = "\x00"          # our stand-in for <|endoftext|>; gets vocabulary id 0 by construction
SEP_RE = re.compile(r"\s*<\|endoftext\|>\s*")


def download(split):
    path = DATA / f"TinyStories-{split}.txt"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        print(f"downloading {split} ...")
        urllib.request.urlretrieve(URL.format(split), path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="valid", choices=["valid", "train"])
    ap.add_argument("--min-count", type=int, default=100,
                    help="drop characters rarer than this. A symbol seen 3 times in 19 "
                         "million cannot be modelled, it can only be memorised, and each "
                         "one costs a full row and column in every table downstream")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--out", default="stories_data/char")
    args = ap.parse_args()

    text = download(args.split).read_text(encoding="utf-8")
    # One separator symbol between stories, and none of the surrounding whitespace.
    text = SEP_RE.sub(SEP, text).strip() + SEP
    counts = collections.Counter(text)
    print(f"{args.split}: {len(text):,} characters, {len(counts):,} distinct")

    # Rare characters are dropped rather than mapped to a shared "unknown" symbol. An
    # unknown symbol is something the model can PREDICT, which means it can spend
    # probability mass on emitting a character that does not exist. Deleting is honest:
    # the corpus simply never contained it.
    rare = {c for c, n in counts.items() if n < args.min_count}
    if rare:
        shown = ", ".join(f"{c!r}x{counts[c]}" for c in sorted(rare, key=counts.get)[:12])
        print(f"dropping {len(rare)} characters below {args.min_count} occurrences: {shown}"
              f"{' ...' if len(rare) > 12 else ''}")
        text = text.translate({ord(c): None for c in rare})

    # id 0 is the separator, then the rest by descending frequency so that the most
    # common characters land on the smallest ids. Nothing depends on that ordering, but
    # it makes every table we print later readable top-left to bottom-right.
    keep = [c for c, _ in collections.Counter(text).most_common() if c != SEP]
    itos = [SEP] + keep
    stoi = {c: i for i, c in enumerate(itos)}
    assert len(itos) <= 256, "vocabulary must fit in uint8"

    ids = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    lut = np.zeros(int(ids.max()) + 1, dtype=np.uint8)
    for c, i in stoi.items():
        lut[ord(c)] = i
    ids = lut[ids]                                   # vectorised encode, no Python loop

    # Split on STORY boundaries, not at an arbitrary character. Cutting mid-story would
    # put the first half of a sentence in train and the second half in validation, and
    # the held-out loss would then be measuring memorisation of a shared context rather
    # than generalisation to unseen text.
    bounds = np.flatnonzero(ids == 0)
    cut = bounds[int(len(bounds) * (1 - args.val_frac))] + 1
    train, val = ids[:cut], ids[cut:]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(f"{out}_train.npy", train)
    np.save(f"{out}_val.npy", val)
    json.dump({"itos": itos, "n_stories": len(bounds)},
              open(f"{out}_meta.json", "w"), ensure_ascii=False)

    print(f"vocabulary {len(itos)}: {''.join(itos[1:]).encode('unicode_escape').decode()}")
    print(f"{len(bounds):,} stories -> train {len(train):,} chars, val {len(val):,} chars")
    print(f"wrote {out}_train.npy, {out}_val.npy, {out}_meta.json")


def load_corpus(prefix="stories_data/char"):
    """Everything downstream calls this: two uint8 arrays and the id->character list."""
    meta = json.load(open(f"{prefix}_meta.json"))
    return (np.load(f"{prefix}_train.npy"), np.load(f"{prefix}_val.npy"), meta["itos"])


if __name__ == "__main__":
    main()
