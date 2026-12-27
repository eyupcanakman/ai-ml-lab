"""Tokenize TinyStories exactly the way llama2.c did for stories260K.

llama2.c (tinystories.py, process_shard): for each story, text = story.strip(),
tokens = [BOS] + sentencepiece.encode(text), with no EOS. All tokens of one shard are
concatenated into one uint16 stream. Shard data00.json is the validation split, and
data01..data49 are training.

    python esp32/prep.py            # writes esp32/data/tok512/data00.bin ... data49.bin
"""
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sentencepiece as spm

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw", "shards")
OUT = os.path.join(HERE, "data", "tok512")
TOK = os.path.join(HERE, "data", "ref", "tok512.model")


def shard(path):
    sp = spm.SentencePieceProcessor(model_file=TOK)
    bos = sp.bos_id()
    with open(path) as f:
        data = json.load(f)
    out = []
    for ex in data:
        out.append(bos)
        out.extend(sp.encode(ex["story"].strip()))
    arr = np.array(out, dtype=np.uint16)
    dst = os.path.join(OUT, os.path.basename(path).replace(".json", ".bin"))
    arr.tofile(dst + ".tmp")
    os.replace(dst + ".tmp", dst)
    return os.path.basename(dst), len(data), len(arr)


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(RAW, "data*.json")))
    assert len(files) == 50, f"expected 50 shards, found {len(files)}"
    sp = spm.SentencePieceProcessor(model_file=TOK)
    assert sp.vocab_size() == 512 and sp.bos_id() == 1, (sp.vocab_size(), sp.bos_id())
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    total = 0
    with ProcessPoolExecutor(workers) as ex:
        for name, n, t in ex.map(shard, files):
            total += t
            print(f"{name}: {n} stories, {t:,} tokens", flush=True)
    print(f"total {total:,} tokens")


if __name__ == "__main__":
    main()
