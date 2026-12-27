"""Corpus five: classic literature -- ~40 Project Gutenberg books (~55M chars).

The register the other four lack: long-form adult prose. Long nested sentences,
wide vocabulary, dialogue punctuation, plus two deliberately archaic outliers
(Shakespeare, King James Bible). Separator id 0 between books, same convention
as stories/code/news.

Val split: four books of mixed style are placed LAST and become the val card,
so the split lands on book boundaries and still covers several authors.

    .venv/bin/python prep_books.py
"""
import collections
import json
import urllib.request
from pathlib import Path

import numpy as np

SEP = "\x00"
TRAIN_BOOKS = {  # gutenberg id: title (report only)
    1342: "Pride and Prejudice", 2701: "Moby Dick", 84: "Frankenstein",
    1661: "Sherlock Holmes", 2600: "War and Peace", 1184: "Monte Cristo",
    1400: "Great Expectations", 766: "David Copperfield", 1023: "Bleak House",
    145: "Middlemarch", 135: "Les Miserables", 2554: "Crime and Punishment",
    28054: "Brothers Karamazov", 1399: "Anna Karenina", 996: "Don Quixote",
    4300: "Ulysses", 599: "Vanity Fair", 1260: "Jane Eyre",
    768: "Wuthering Heights", 345: "Dracula", 161: "Sense and Sensibility",
    74: "Tom Sawyer", 76: "Huckleberry Finn", 120: "Treasure Island",
    11: "Alice in Wonderland", 730: "Oliver Twist", 2199: "Iliad",
    1727: "Odyssey", 26: "Paradise Lost", 205: "Walden", 1497: "The Republic",
    2680: "Meditations", 2009: "Origin of Species", 3300: "Wealth of Nations",
    36: "War of the Worlds", 43: "Jekyll and Hyde", 219: "Heart of Darkness",
    100: "Shakespeare complete", 10: "King James Bible",
}
VAL_BOOKS = {98: "Tale of Two Cities", 35: "Time Machine", 158: "Emma",
             174: "Dorian Gray"}
FIX = {"‘": "'", "’": "'", "“": '"', "”": '"',
       "—": "-", "–": "-", "…": "...", " ": " ",
       "﻿": "", "\r": ""}


def fetch(book_id, raw):
    for url in (f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
                f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"):
        try:
            urllib.request.urlretrieve(url, raw)
            return True
        except Exception:
            continue
    return False


def body(text):
    """Gutenberg wraps every file in a licence header/footer between
    '*** START OF ...' and '*** END OF ...' marker lines -- keep the middle."""
    lo = text.find("*** START")
    lo = text.find("\n", lo) + 1 if lo != -1 else 0
    hi = text.find("*** END")
    return text[lo:hi if hi != -1 else len(text)].strip()


def main():
    DATA = Path("books_data")
    (DATA / "raw").mkdir(parents=True, exist_ok=True)
    parts = {}
    for split, books in (("train", TRAIN_BOOKS), ("val", VAL_BOOKS)):
        texts = []
        for bid, title in books.items():
            raw = DATA / "raw" / f"pg{bid}.txt"
            if not raw.exists() and not fetch(bid, raw):
                print(f"  SKIP {bid} {title}: download failed")
                continue
            t = body(raw.read_text(encoding="utf-8", errors="replace"))
            texts.append(t.translate(str.maketrans(FIX)))
            print(f"  {bid:>6} {title:<24} {len(t):>10,} chars")
        parts[split] = SEP.join(texts) + SEP
    text = parts["train"] + parts["val"]

    counts = collections.Counter(text)
    rare = {c for c, n in counts.items() if n < 100 and c != SEP}
    text = text.translate({ord(c): None for c in rare})
    n_train = len(parts["train"].translate({ord(c): None for c in rare}))
    keep = [c for c, _ in collections.Counter(text).most_common() if c != SEP]
    itos = [SEP] + keep
    stoi = {c: i for i, c in enumerate(itos)}
    assert len(itos) <= 256

    ids32 = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    lut = np.zeros(int(ids32.max()) + 1, dtype=np.uint8)
    for c, i in stoi.items():
        lut[ord(c)] = i
    ids = lut[ids32]

    np.save(DATA / "char_train.npy", ids[:n_train])
    np.save(DATA / "char_val.npy", ids[n_train:])
    json.dump({"itos": itos, "n_stories": int((ids == 0).sum())},
              open(DATA / "char_meta.json", "w"), ensure_ascii=False)
    print(f"dropped {len(rare)} rare chars, vocabulary {len(itos)}")
    print(f"train {n_train:,} / val {len(ids) - n_train:,} -> books_data/char_*")


if __name__ == "__main__":
    main()
