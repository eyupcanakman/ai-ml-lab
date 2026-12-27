"""FineWeb-Edu (sample-350BT) -> BPE token arrays for te_train.py --tokens
(2026-12-07).

The 200B-token plan trains on the shards IN FILE ORDER: this run encodes the
first --tokens tokens and writes a manifest of exactly where it stopped
(shard, row, token offset inside that document), so a continuation run starts
on new text. Validation and selection text come from the LAST shard of the
sample, which the 200B plan never reaches.

Steps (each logs its time):
  1. list the sample's parquet shards (Hugging Face API), sorted by name
  2. fit a byte-level BPE (--vocab, token 0 = document separator) on the
     first --fit-bytes of shard 0 text (te_tok.fit)
  3. val/select: first --val-bytes / --select-bytes of the last shard
     -> tokens_{val,select}.npy + tokbytes_*.npy (bits per byte)
  4. train: download shards in order, encode, write into a preallocated
     tokens_train.npy until it holds exactly --tokens tokens
Documents are separated by token 0, as in te_tok.py.

    python te_fw.py --out /content/fw --tokens 20_000_000_000 --vocab 16384
"""
import argparse
import json
import os
import subprocess
import time

import numpy as np
import pyarrow.parquet as pq

import te_tok

API = ("https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu/tree/"
       "main/sample/350BT")
URL = ("https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/"
       "main/")


def shard_list():
    out = subprocess.run(["curl", "-sSfL", API], capture_output=True,
                         check=True).stdout
    files = sorted(x["path"] for x in json.loads(out) if x["type"] == "file")
    assert len(files) > 100, len(files)
    return files


def fetch(path, dst):
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", dst, URL + path],
                   check=True)


def texts(local):
    return pq.read_table(local, columns=["text"]).column("text").to_pylist()


def log(t0, msg):
    print(f"te_fw [{time.time() - t0:7.0f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=20_000_000_000)
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--fit-bytes", type=int, default=2_000_000_000)
    ap.add_argument("--val-bytes", type=int, default=20_000_000)
    ap.add_argument("--select-bytes", type=int, default=5_000_000)
    ap.add_argument("--tokenizer", default="",
                    help="reuse this tokenizer.json (a rebuilt corpus must "
                         "match the checkpoint's token ids); fit one if absent")
    a = ap.parse_args()
    assert a.vocab <= 32767
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    files = shard_list()
    log(t0, f"{len(files)} shards, train from {files[0]}, val from {files[-1]}")
    tmp = f"{a.out}/shard.parquet"

    # 1-2. tokenizer from the start of shard 0 (or the saved one)
    if a.tokenizer and os.path.exists(a.tokenizer):
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
        log(t0, f"tokenizer loaded from {a.tokenizer}")
    else:
        fetch(files[0], tmp)
        docs, nb = [], 0
        for s in texts(tmp):
            docs.append(s)
            nb += len(s.encode("utf-8"))
            if nb >= a.fit_bytes:
                break
        tok = te_tok.fit(docs, a.vocab)
        del docs
        log(t0, f"tokenizer {tok.get_vocab_size()} tokens fitted on {nb:,} bytes")
    tok.save(f"{a.out}/tokenizer.json")
    if a.tokenizer and not os.path.exists(a.tokenizer):
        tok.save(a.tokenizer)
    blen = te_tok.byte_len_table(tok)
    meta = {"vocab": tok.get_vocab_size(), "source": "fineweb-edu sample-350BT",
            "shards": files}

    # 3. val / select from the last shard
    fetch(files[-1], tmp)
    held = texts(tmp)
    pos = 0
    for split, want in (("val", a.val_bytes), ("select", a.select_bytes)):
        docs, nb = [], 0
        while nb < want:
            docs.append(held[pos])
            nb += len(held[pos].encode("utf-8")) + 1
            pos += 1
        ids = te_tok.encode(tok, docs)
        np.save(f"{a.out}/tokens_{split}.npy", ids)
        tb = blen[ids.astype(np.int64)]
        np.save(f"{a.out}/tokbytes_{split}.npy", tb.clip(max=255).astype(np.uint8))
        meta[split] = {"tokens": int(len(ids)), "bytes": int(tb.sum()),
                       "docs": len(docs), "shard": files[-1]}
        log(t0, f"{split}: {len(docs):,} docs, {len(ids):,} tokens, "
                f"{int(tb.sum()):,} bytes")
    del held

    # 4. train, shards in order, exactly a.tokens tokens
    arr = np.lib.format.open_memmap(f"{a.out}/tokens_train.npy", mode="w+",
                                    dtype=np.int16, shape=(a.tokens,))
    n, nbytes, stop = 0, 0, None
    for si, path in enumerate(files[:-1]):
        fetch(path, tmp)
        docs = texts(tmp)
        for r0 in range(0, len(docs), 20000):
            chunk = docs[r0:r0 + 20000]
            for j, e in enumerate(tok.encode_batch(chunk)):
                ids = np.asarray(e.ids + [0], dtype=np.int16)
                take = min(len(ids), a.tokens - n)
                arr[n:n + take] = ids[:take]
                nbytes += int(blen[ids[:take].astype(np.int64)].sum())
                n += take
                if n == a.tokens:
                    stop = {"shard_index": si, "shard": path,
                            "row": r0 + j, "tokens_into_doc": take,
                            "doc_tokens": len(ids)}
                    break
            if stop:
                break
        log(t0, f"shard {si} {path}: {n:,} / {a.tokens:,} tokens")
        if stop:
            break
    arr.flush()
    assert stop, "ran out of shards before the token target"
    meta["train"] = {"tokens": n, "bytes": nbytes,
                     "bytes_per_token": round(nbytes / n, 4), "stop": stop}
    json.dump(meta, open(f"{a.out}/tokens_meta.json", "w"), indent=1)
    os.remove(tmp)
    log(t0, "done " + json.dumps(meta["train"]))


if __name__ == "__main__":
    main()
