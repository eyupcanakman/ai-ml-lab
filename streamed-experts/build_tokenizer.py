"""Rung 6 step 1: a BPE tokenizer for the merged5 corpus, built from scratch.

WHAT: BPE (byte pair encoding) starts from the 236 known characters and
repeatedly merges the most frequent adjacent pair into one new token, until
the vocabulary reaches --vocab. "the" becomes one id instead of three.

WHY: the char model spends its 256-position window and most of its capacity
on spelling. Tokens make each prediction carry more text, so the same window
covers ~4x more story and the same 40k steps see ~4x more corpus.

CORPUS: merged5 unchanged (decision 2026-08-22: same data so rung-6 numbers
stay comparable with the char-level scoreboard). Because the corpus is fixed
we merge over the existing 236-char alphabet directly; the byte-level variant
only becomes necessary when a new corpus with unseen characters arrives.

COMPARABILITY: the scoreboard metric stays NATS PER CHARACTER:
    nats/char = mean nats/token * (n_tokens / n_chars)  on the same text.
The meta json stores n_tokens/n_chars for train and val so eval code can
convert. Never compare raw per-token loss against per-char loss.

Pre-tokenization: text is split into "words" first and merges never cross a
word boundary (standard GPT-2-style rule; keeps tokens linguistic and makes
training/encoding cacheable). A word is: the \x00 story separator alone, a
newline alone, or an optional single leading space + a run of non-space
characters. The extra spaces of indentation runs stay their own token.

Outputs (prefix merged5_data/tok{V}):
  tok{V}_train.npy / tok{V}_val.npy   uint16 token ids
  tok{V}_meta.json                    token strings, merges, chars/token stats
"""
import argparse
import collections
import heapq
import json
import re
import time

import numpy as np

from prep_stories import load_corpus

WORD_RE = re.compile(r"\x00|\n| ?[^\s\x00]+|\s+(?!\S)|\s+")


def ids_to_text(ids, itos):
    """uint8 id array -> Python string, via a UTF-32 round trip (fast in C)."""
    lut = np.array([ord(c) for c in itos], dtype="<u4")
    return lut[ids].tobytes().decode("utf-32-le")


def merge_word(w, a, b, new):
    out, i, n = [], 0, len(w)
    while i < n:
        if i + 1 < n and w[i] == a and w[i + 1] == b:
            out.append(new)
            i += 2
        else:
            out.append(w[i])
            i += 1
    return out


def train_bpe(word_freqs, stoi, n_merges):
    """Classic BPE trainer on a word->frequency table with incremental pair
    counts and a lazy-deletion max-heap. Returns [((a, b), new_id), ...]."""
    words, freqs = [], []
    for w, f in word_freqs:
        words.append([stoi[c] for c in w])
        freqs.append(f)
    pair_counts = collections.Counter()
    pair2words = collections.defaultdict(set)
    for wi, w in enumerate(words):
        f = freqs[wi]
        for p in zip(w, w[1:]):
            pair_counts[p] += f
            pair2words[p].add(wi)
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)
    merges, next_id = [], len(stoi)
    t0 = time.time()
    while len(merges) < n_merges and heap:
        nc, pair = heapq.heappop(heap)
        if -nc <= 0 or pair_counts.get(pair, 0) != -nc:
            continue                      # stale heap entry
        merges.append((pair, next_id))
        touched = set()
        for wi in pair2words.pop(pair, ()):
            w = words[wi]
            if not any(w[i] == pair[0] and w[i + 1] == pair[1]
                       for i in range(len(w) - 1)):
                continue                  # stale index entry
            f = freqs[wi]
            for p in zip(w, w[1:]):       # retract this word's old pairs
                pair_counts[p] -= f
                touched.add(p)
            w = merge_word(w, pair[0], pair[1], next_id)
            words[wi] = w
            for p in zip(w, w[1:]):       # add its new pairs
                pair_counts[p] += f
                pair2words[p].add(wi)
                touched.add(p)
        for p in touched:
            if pair_counts[p] > 0:
                heapq.heappush(heap, (-pair_counts[p], p))
        if len(merges) % 256 == 0:
            print(f"  merge {len(merges)}/{n_merges}  {time.time() - t0:.0f}s",
                  flush=True)
        next_id += 1
    return merges


def make_encoder(merges, stoi):
    """Greedy BPE encode (always apply the earliest-learned merge present),
    with a per-unique-word cache that stores ready uint16 bytes."""
    ranks = {pair: r for r, (pair, _) in enumerate(merges)}
    pair2new = {pair: nid for pair, nid in merges}
    cache = {}

    def encode_word(word):
        got = cache.get(word)
        if got is not None:
            return got
        w = [stoi[c] for c in word]
        while len(w) > 1:
            best = min(zip(w, w[1:]), key=lambda p: ranks.get(p, 1 << 30))
            if best not in ranks:
                break
            w = merge_word(w, best[0], best[1], pair2new[best])
        got = np.asarray(w, dtype=np.uint16).tobytes()
        cache[word] = got
        return got

    return encode_word


def encode_text(text, encode_word, tag):
    t0 = time.time()
    words = WORD_RE.findall(text)
    assert sum(len(w) for w in words) == len(text), "word split lost characters"
    ids = np.frombuffer(b"".join(map(encode_word, words)), dtype=np.uint16)
    print(f"{tag}: {len(text):,} chars -> {len(ids):,} tokens "
          f"({len(text) / len(ids):.3f} chars/token, {time.time() - t0:.0f}s)",
          flush=True)
    return ids


# ---- chunked/parallel paths for corpora too big for one findall ----------
CHUNK_CHARS = 1 << 26

def text_chunks(text):
    """Yield ~64M-char chunks cut at a \\x00 separator, so no word is ever
    split across a chunk boundary (separators occur every few kchars)."""
    i, n = 0, len(text)
    while i < n:
        j = min(i + CHUNK_CHARS, n)
        if j < n:
            j = text.rindex("\x00", i, j) + 1
        yield text[i:j]
        i = j

_worker = {}

def _init_worker(merges, stoi):
    _worker["enc"] = make_encoder(merges, stoi)

def _count_chunk(chunk):
    return collections.Counter(WORD_RE.findall(chunk))

def _encode_chunk(chunk):
    return b"".join(map(_worker["enc"], WORD_RE.findall(chunk)))


def count_words_parallel(text, procs):
    import multiprocessing as mp
    freqs = collections.Counter()
    with mp.Pool(procs) as pool:
        for c in pool.imap_unordered(_count_chunk, text_chunks(text), 1):
            freqs.update(c)
    return freqs


def encode_text_parallel(text, merges, stoi, tag, procs):
    import multiprocessing as mp
    t0 = time.time()
    with mp.Pool(procs, _init_worker, (merges, stoi)) as pool:
        parts = pool.map(_encode_chunk, text_chunks(text), 1)
    ids = np.frombuffer(b"".join(parts), dtype=np.uint16)
    print(f"{tag}: {len(text):,} chars -> {len(ids):,} tokens "
          f"({len(text) / len(ids):.3f} chars/token, {time.time() - t0:.0f}s)",
          flush=True)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=2048)
    ap.add_argument("--max-words", type=int, default=1_000_000,
                    help="train merges on the N most frequent unique words "
                         "(covers >99%% of the mass; encoding still handles "
                         "every word)")
    ap.add_argument("--data", default="merged5_data/char")
    ap.add_argument("--procs", type=int, default=0,
                    help="worker processes for word counting + encoding "
                         "(0 = single-process original path). Use for "
                         "billion-char corpora")
    args = ap.parse_args()

    train, val, itos = load_corpus(args.data)
    stoi = {c: i for i, c in enumerate(itos)}
    assert args.vocab < 65536 and args.vocab > len(itos)

    print("building text...", flush=True)
    text = ids_to_text(train, itos)
    print("splitting + counting words...", flush=True)
    if args.procs:
        freqs = count_words_parallel(text, args.procs)
    else:
        freqs = collections.Counter(WORD_RE.findall(text))
    print(f"{len(freqs):,} unique words in {len(text):,} chars", flush=True)
    top = freqs.most_common(args.max_words)
    print(f"training on top {len(top):,} words "
          f"({sum(c * len(w) for w, c in top) / len(text):.1%} of chars)",
          flush=True)

    merges = train_bpe(top, stoi, args.vocab - len(itos))
    tok_strs = list(itos)
    for (a, b), nid in merges:
        assert nid == len(tok_strs)
        tok_strs.append(tok_strs[a] + tok_strs[b])

    encode_word = make_encoder(merges, stoi)
    if args.procs:
        ids_tr = encode_text_parallel(text, merges, stoi, "train", args.procs)
    else:
        ids_tr = encode_text(text, encode_word, "train")
    del text
    ids_va = encode_text(ids_to_text(val, itos), encode_word, "val")

    # round trip: the first 200k train chars must reconstruct exactly
    take = np.searchsorted(np.cumsum([len(tok_strs[i]) for i in ids_tr[:200_000]]), 200_000)
    rebuilt = "".join(tok_strs[i] for i in ids_tr[:take])
    assert rebuilt == ids_to_text(train[:len(rebuilt)], itos), "round trip FAILED"
    print(f"round trip OK ({len(rebuilt):,} chars)")

    prefix = f"{args.data.rsplit('/', 1)[0]}/tok{args.vocab}"
    np.save(f"{prefix}_train.npy", ids_tr)
    np.save(f"{prefix}_val.npy", ids_va)
    json.dump({"itos": tok_strs,
               "merges": [[list(p), nid] for p, nid in merges],
               "base_data": args.data,
               "train_chars": len(train), "train_tokens": len(ids_tr),
               "val_chars": len(val), "val_tokens": len(ids_va)},
              open(f"{prefix}_meta.json", "w"))
    longest = sorted(tok_strs[236:], key=len)[-12:]
    print(f"saved {prefix}_*  vocab {len(tok_strs)}")
    print("longest tokens:", [t.replace("\n", "\\n") for t in longest])


if __name__ == "__main__":
    main()
