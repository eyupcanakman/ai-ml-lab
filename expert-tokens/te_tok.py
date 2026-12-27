"""Byte arrays from te_prep.py -> BPE token arrays for te_train.py --tokens
(2026-12-06).

Trains a byte-level BPE tokenizer (Hugging Face `tokenizers`) with `--vocab`
tokens on the first `--fit-bytes` of the training text. Token 0 is the story
separator (the 0 byte of the byte arrays), so every story ends with token 0
exactly where the byte arrays have their 0 byte.

Writes tokens_{train,val[,select]}.npy (int16) and tokbytes_{val[,select]}.npy
(uint8: the number of text bytes each token stands for; the separator counts
1, like the byte models' 0 byte). Bits per byte on validation are then
(sum of nats over predicted tokens) / (ln 2 x sum of their bytes): the same
text and the same byte count as the byte-level models, so the numbers are
directly comparable.

    python te_tok.py --data /content/te/data_full --vocab 4096
"""
import argparse
import json
import os

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SEP = "<sep>"


def stories(arr):
    """uint8 array of 0-separated stories -> list of str."""
    ends = np.flatnonzero(arr == 0)
    out, s = [], 0
    b = arr.tobytes()
    for e in ends:
        out.append(b[s:e].decode("utf-8", errors="replace"))
        s = e + 1
    return out


def fit(texts, vocab):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=[SEP],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                             show_progress=False)
    tok.train_from_iterator(texts, tr)
    assert tok.token_to_id(SEP) == 0
    return tok


def byte_len_table(tok):
    """Bytes of text each token id stands for. In the ByteLevel alphabet every
    character of a token string is exactly one byte (decoding a single token
    would turn a partial UTF-8 character into a 3-byte replacement char)."""
    V = tok.get_vocab_size()
    out = np.zeros(V, dtype=np.int64)
    for i in range(V):
        out[i] = 1 if i == 0 else len(tok.id_to_token(i))
    return out


def encode(tok, texts, chunk=20000):
    parts = []
    for i in range(0, len(texts), chunk):
        for e in tok.encode_batch(texts[i:i + chunk]):
            parts.append(np.asarray(e.ids + [0], dtype=np.int16))
    return np.concatenate(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="te_prep.py output dir")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--fit-bytes", type=int, default=200_000_000)
    a = ap.parse_args()
    assert a.vocab <= 32767
    tr_b = np.load(f"{a.data}/bytes_train.npy")
    fit_end = min(len(tr_b), a.fit_bytes)
    fit_end = int(np.flatnonzero(tr_b[:fit_end] == 0)[-1]) + 1
    tok = fit(stories(tr_b[:fit_end]), a.vocab)
    tok.save(f"{a.data}/tokenizer.json")
    blen = byte_len_table(tok)
    meta = {"vocab": tok.get_vocab_size()}
    for split in ("train", "val", "select"):
        path = f"{a.data}/bytes_{split}.npy"
        if not os.path.exists(path):
            continue
        arr = tr_b if split == "train" else np.load(path)
        ids = encode(tok, stories(arr))
        np.save(f"{a.data}/tokens_{split}.npy", ids)
        nb = int(blen[ids.astype(np.int64)].sum())
        meta[split] = {"tokens": int(len(ids)), "bytes": nb,
                       "bytes_per_token": round(nb / len(ids), 4)}
        if split != "train":
            np.save(f"{a.data}/tokbytes_{split}.npy",
                    blen[ids.astype(np.int64)].clip(max=255).astype(np.uint8))
        print(f"te_tok: {split} {len(ids):,} tokens for {nb:,} bytes "
              f"(array {len(arr):,})", flush=True)
    json.dump(meta, open(f"{a.data}/tokens_meta.json", "w"), indent=1)
    print("te_tok: done", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
