"""A 1B-byte sample of corpus5 for the byte-bits model (2026-10-10,
mix A = corpus5's own proportions, 1B bytes).

Every source of corpus5_txt/ contributes in proportion to its train file's
size in bytes, as random 1 MB chunks cut at line breaks (so no source
contributes only its beginning). Chunks of all sources are shuffled into
one stream. Validation = every source's held-out file in full, kept apart,
with offsets in the meta file so the trainer can score each source and
weight the results by mix A.

    .venv/bin/python build_bytes5.py            # -> bytes5_data/
"""
import json
import os

import numpy as np

SRC = "corpus5_txt"
OUT = "bytes5_data"
TOTAL = 1_000_000_000
CHUNK = 1 << 20


def group(name):
    return ("tr" if name.startswith("tr_") else "en" if name.startswith("en_")
            else name)                                   # code, math


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    names = sorted(f[:-len("_train.txt")] for f in os.listdir(SRC)
                   if f.endswith("_train.txt") and not f.startswith("p2_"))
    size = {n: os.path.getsize(f"{SRC}/{n}_train.txt") for n in names}
    tot = sum(size.values())
    chunks, meta_src = [], []
    for n in names:
        want = round(TOTAL * size[n] / tot)
        k = max(1, -(-want // CHUNK))
        starts = np.sort(rng.choice(size[n] // CHUNK, k, replace=False))
        got = 0
        with open(f"{SRC}/{n}_train.txt", "rb") as f:
            for s in starts:
                f.seek(int(s) * CHUNK)
                b = f.read(CHUNK + 4096)
                # start and end at a line break; sources with lines longer
                # than a chunk (tr_forum) fall back to a space, which never
                # splits a multi-byte character
                cut = b.find(b"\n")
                b = b[cut + 1:] if 0 <= cut < CHUNK // 2 else \
                    b[b.find(b" ") + 1:]
                end = b.rfind(b"\n", 0, CHUNK)
                end = end if end > CHUNK // 2 else b.rfind(b" ", 0, CHUNK)
                b = b[:end + 1]
                b = b[:want - got]
                chunks.append(b)
                got += len(b)
                if got >= want:
                    break
        meta_src.append({"source": n, "group": group(n),
                         "train_bytes": got, "share": size[n] / tot})
        print(f"{n:<18} {got / 1e6:8.1f} MB  ({size[n] / tot:.2%})",
              flush=True)
    order = rng.permutation(len(chunks))
    train = np.frombuffer(b"".join(chunks[i] for i in order), np.uint8)
    np.save(f"{OUT}/bytes_train.npy", train)
    val, off = [], 0
    for m in meta_src:
        b = open(f"{SRC}/{m['source']}_val.txt", "rb").read()
        m["val_start"], m["val_end"] = off, off + len(b)
        val.append(b)
        off += len(b)
    np.save(f"{OUT}/bytes_val.npy",
            np.frombuffer(b"".join(val), np.uint8))
    groups = {}
    for m in meta_src:
        groups[m["group"]] = groups.get(m["group"], 0) + m["share"]
    json.dump({"sources": meta_src, "group_share": groups,
               "train_bytes": len(train), "val_bytes": off,
               "distinct_train_bytes": int(len(np.unique(train[:200_000_000])))},
              open(f"{OUT}/meta.json", "w"), indent=1)
    print(f"train {len(train):,} bytes, val {off:,} bytes, groups "
          + ", ".join(f"{g} {s:.1%}" for g, s in groups.items()))


if __name__ == "__main__":
    main()
