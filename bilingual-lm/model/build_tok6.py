"""corpus6 encoding with the UNCHANGED corpus4 tokenizer (tok4), so the
4-epoch model continues on corpus6 with the same token ids.

No phase-2 stream: the corpus6 run spreads everything at its natural share
(logs/corpus6_plan.md), so every part of corpus6_final/ goes into ONE
document-shuffled training stream.

    .venv/bin/python build_tok6.py --procs 16
      -> corpus6_data/tok32000_{train,val}.npy, tok32000_meta.json (copy of
         tok4), ruler.npz (one card per part with a val file),
         encode_stats.json
"""
import argparse
import json
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np

from build_tok4 import Fold, _init, encode, iter_pad
from build_tok5 import enc_file, unmoji, write_shuffled

TXT = Path("corpus6_final")
TOK = Path("corpus4_data/tok32000_meta.json")
OUT = Path("corpus6_data")
SEP = "\x00"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    meta = json.load(open(TOK))
    shutil.copy(TOK, OUT / "tok32000_meta.json")
    alphabet, itos = meta["alphabet"], meta["itos"]
    merges = [(tuple(p), n) for p, n in meta["merges"]]
    stoi = {c: i for i, c in enumerate(alphabet)}
    fold = Fold(set(alphabet))

    stats, parts = {}, []
    with mp.Pool(args.procs, _init, (merges, stoi)) as pool:
        for p in sorted(TXT.glob("*_train.txt")):
            name = p.name[:-10]
            m, _, nm, _ = enc_file(p, fold, pool)
            parts.append(m)
            stats[name] = {"chars": nm, "tokens": len(m)}
            print(f"  {name:<28} {nm/1e9:6.3f}B chars -> {len(m)/1e9:6.3f}B "
                  f"tokens ({nm/max(1, len(m)):.2f} c/t)", flush=True)
    stats["train_tokens"] = write_shuffled(parts, OUT / "tok32000_train.npy")
    del parts

    ruler, docs = {}, []
    for p in sorted(TXT.glob("*_val.txt")):
        text = unmoji(p.read_text(encoding="utf-8")).translate(fold)
        ids = encode(text, merges, stoi, args.procs)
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


if __name__ == "__main__":
    main()
