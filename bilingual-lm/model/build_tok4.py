"""corpus4 tokenizer + encoding.

Differences from tok32000 (corpus3):
  * EVERY DIGIT IS ITS OWN TOKEN: the word splitter cuts digits apart, and
    merges never cross a word, so "132" is always 1|3|2 (Lee et al. 2023,
    Singh & Strouse 2024: chunked numbers wreck small-model arithmetic).
  * the alphabet comes from the cleaned text (every char seen >= MIN_COUNT
    times in the tokenizer sample) instead of a frozen 211-char list; any
    other char is FOLDED (NFKD, keep the parts that are in the alphabet,
    e.g. Nedvěd -> Nedved, œ -> oe) and only deleted if nothing survives.
  * the tokenizer sample is ~40% Turkish (Turkish is ~20% of the corpus):
    Turkish words then get whole-word and suffix tokens instead of 3+ pieces.
  * token 0 is still the document separator "\\x00" (the trainer's SEP_ID).

    .venv/bin/python build_tok4.py --procs 16
      -> corpus4_data/tok32000_{train,val}.npy, tok32000_meta.json,
         ruler.npz (one card per source), phase2_train.npy
"""
import argparse
import collections
import json
import multiprocessing as mp
import re
import time
import unicodedata
from pathlib import Path

import numpy as np

from build_tokenizer import make_encoder, train_bpe
from shuffle_stream import shuffle_docs

TXT = Path("corpus4_txt")
OUT = Path("corpus4_data")
SEP = "\x00"
WORD_RE = re.compile(r"\x00|\n|[0-9]| ?[^\s\x000-9]+|\s+(?!\S)|\s+")
MIN_COUNT = 300
TR_SHARE = 0.40
SAMPLE_CHARS = 1_000_000_000
SPECIAL = {"ß": "ss", "æ": "ae", "Æ": "Ae", "œ": "oe", "Œ": "Oe", "ø": "o",
           "Ø": "O", "đ": "d", "Đ": "D", "ð": "d", "þ": "th", "ł": "l",
           "Ł": "L", "ı": "ı"}

_w = {}


class Fold(dict):
    """str.translate table built lazily: in-alphabet chars map to
    themselves, others to their NFKD parts that ARE in the alphabet."""
    def __init__(self, alphabet):
        super().__init__()
        self.a = alphabet

    def __missing__(self, cp):
        c = chr(cp)
        if c in self.a:
            r = c
        else:
            r = SPECIAL.get(c) or unicodedata.normalize("NFKD", c)
            r = "".join(x for x in r if x in self.a)
        self[cp] = r or None
        return self[cp]


def source_files():
    main = sorted(p for p in TXT.glob("*_train.txt") if not p.name.startswith("p2_"))
    return main, sorted(TXT.glob("p2_*_train.txt"))


def read_prefix(path, n):
    with open(path, encoding="utf-8") as f:
        t = f.read(n)
    return t[:t.rfind(SEP) + 1] if SEP in t else t


def tokenizer_sample(main):
    sizes = {p: p.stat().st_size for p in main}
    tr = [p for p in main if p.name.startswith("tr_")]
    rest = [p for p in main if p not in tr]
    parts = []
    for group, share in ((tr, TR_SHARE), (rest, 1 - TR_SHARE)):
        tot = sum(sizes[p] for p in group)
        for p in group:
            parts.append(read_prefix(p, int(SAMPLE_CHARS * share * sizes[p] / tot)))
    return "".join(parts)


def chunks(text, n=1 << 25):
    i = 0
    while i < len(text):
        j = min(i + n, len(text))
        if j < len(text):
            k = text.rfind(SEP, i, j)
            j = k + 1 if k > i else j
        yield text[i:j]
        i = j


def _count(chunk):
    return collections.Counter(WORD_RE.findall(chunk))


def _init(merges, stoi):
    _w["enc"] = make_encoder(merges, stoi)


def _encode(chunk):
    return b"".join(map(_w["enc"], WORD_RE.findall(chunk)))


def encode(text, merges, stoi, procs):
    with mp.Pool(procs, _init, (merges, stoi)) as pool:
        parts = list(pool.imap(_encode, chunks(text), 1))
    return np.frombuffer(b"".join(parts), dtype=np.uint16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--max-words", type=int, default=1_000_000)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    main_files, p2_files = source_files()
    t0 = time.time()

    sample = tokenizer_sample(main_files)
    counts = collections.Counter(sample)
    alphabet = [SEP, "\n", " "] + sorted(
        c for c, n in counts.items() if n >= MIN_COUNT and c not in (SEP, "\n", " "))
    aset = set(alphabet)
    fold = Fold(aset)
    sample = sample.translate(fold)
    print(f"alphabet {len(alphabet)} chars; sample {len(sample):,} chars", flush=True)
    stoi = {c: i for i, c in enumerate(alphabet)}

    with mp.Pool(args.procs) as pool:
        freqs = collections.Counter()
        for c in pool.imap_unordered(_count, chunks(sample), 1):
            freqs.update(c)
    top = freqs.most_common(args.max_words)
    merges = train_bpe(top, stoi, args.vocab - len(alphabet))
    itos = list(alphabet)
    for (a, b), nid in merges:
        itos.append(itos[a] + itos[b])
    assert itos[0] == SEP and len(itos) == args.vocab
    assert not any(t.strip().isdigit() and len(t.strip()) > 1 for t in itos), \
        "a multi-digit token slipped through"
    json.dump({"itos": itos, "merges": [[list(p), n] for p, n in merges],
               "alphabet": alphabet, "word_re": WORD_RE.pattern,
               "tr_share_of_tokenizer_sample": TR_SHARE},
              open(OUT / "tok32000_meta.json", "w"))
    print(f"tokenizer done ({time.time() - t0:.0f}s)", flush=True)
    del sample

    def enc_file(p, block=1 << 28):
        """Stream the file in ~256M-char blocks cut at a separator: the
        biggest source is 6.5 GB, and whole-file read + fold would hold
        several full copies in RAM."""
        parts, nch, carry = [], 0, ""
        with open(p, encoding="utf-8") as f, \
                mp.Pool(args.procs, _init, (merges, stoi)) as pool:
            while True:
                blk = f.read(block)
                text = carry + blk
                if blk:
                    cut = text.rfind(SEP) + 1
                    text, carry = (text[:cut], text[cut:]) if cut else ("", text)
                else:
                    carry = ""
                if text:
                    text = text.translate(fold)
                    nch += len(text)
                    parts += list(pool.imap(_encode, chunks(text), 1))
                if not blk:
                    break
        ids = np.frombuffer(b"".join(parts), dtype=np.uint16)
        print(f"  {p.name:<28} {nch/1e9:6.3f}B chars -> {len(ids)/1e9:6.3f}B "
              f"tokens ({nch/max(1, len(ids)):.2f} c/t)", flush=True)
        return ids, nch

    stats = {}
    for name, files in (("train", main_files), ("phase2_train", p2_files)):
        parts = []
        for p in files:
            ids, nch = enc_file(p)
            parts.append(ids)
            stats[p.name] = {"chars": nch, "tokens": len(ids)}
        # documents SHUFFLED across sources (DIAG2K: a source-blocked stream
        # starves 16-window batches of variety). Each part starts with its
        # first document right after a separator, so prepend one.
        full = np.concatenate([np.concatenate([[0], ids]).astype(np.uint16)
                               for ids in parts])
        del parts
        out = np.lib.format.open_memmap(
            OUT / ("tok32000_train.npy" if name == "train" else "phase2_train.npy"),
            mode="w+", dtype=np.uint16, shape=full.shape)
        n_docs = shuffle_docs(full, out, seed=0)
        out.flush()
        print(f"{name}: {len(full):,} tokens, {n_docs:,} documents shuffled",
              flush=True)
        del out, full

    # ruler: every val card on its own; val stream: cards interleaved by doc
    ruler, docs = {}, []
    for p in sorted(TXT.glob("*_val.txt")):
        text = p.read_text(encoding="utf-8").translate(fold)
        ids = encode(text, merges, stoi, args.procs)
        # round trip: decoding must give back exactly the folded text
        assert "".join(itos[i] for i in ids) == text, f"round trip FAILED {p.name}"
        ruler[p.name[:-8]] = ids
        docs.append(text.split(SEP))
    np.savez(OUT / "ruler.npz", **ruler)
    inter = [d for row in zip(*[iter_pad(x, max(map(len, docs))) for x in docs])
             for d in row if d]
    np.save(OUT / "tok32000_val.npy",
            encode(SEP.join(inter), merges, stoi, args.procs))
    json.dump(stats, open(OUT / "encode_stats.json", "w"), indent=1)
    print(f"ALL DONE ({time.time() - t0:.0f}s)", flush=True)


def iter_pad(lst, n):
    return lst + [""] * (n - len(lst))


if __name__ == "__main__":
    main()
