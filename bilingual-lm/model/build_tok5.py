"""corpus5 encoding with the UNCHANGED corpus4 tokenizer (tok4), so the
finished long model continues on corpus5 with the same token ids.

Best data last (SmolLM2 / SmolLM3 / OLMo 2 annealing): the TAIL of each
high-quality source (HOLD chars) is moved out of the main stream into the
phase-2 stream, together with corpus4's phase-2 tasks (arithmetic,
translation, which the long model trained on in its last 25%). The trainer
draws --mix2-frac of every batch from phase 2 once --mix2-start is reached,
so these documents are first seen while the learning rate decays.

    .venv/bin/python build_tok5.py --procs 16
      -> corpus5_data/tok32000_{train,val}.npy, phase2_train.npy,
         tok32000_meta.json (copy of tok4), ruler.npz (one card per
         source), encode_stats.json
"""
import argparse
import json
import re
import multiprocessing as mp
import shutil
import time
from pathlib import Path

import numpy as np

from build_tok4 import Fold, _encode, _init, chunks, encode, iter_pad
from shuffle_stream import shuffle_docs

TXT = Path("corpus5_txt")
P2_OLD = sorted(Path("corpus4_txt").glob("p2_*_train.txt"))
P2_OLD_VAL = sorted(Path("corpus4_txt").glob("p2_*_val.txt"))
TOK = Path("corpus4_data/tok32000_meta.json")
OUT = Path("corpus5_data")
SEP = "\x00"
# mojibake: UTF-8 punctuation decoded as CP1252 somewhere upstream
# ("nightâ€™s" for "night's"). Rare (math 1,151 per 100M chars, the worst
# source) but it was the most frequent new pair in the vocabulary check,
# so it is repaired here for every source at once (2026-10-08)
MOJI = {"â€™": "’", "â€˜": "‘", "â€œ": "“",
        "â€\x9d": "”", "â€“": "–", "â€”": "—",
        "â€¦": "…", "â€‹": "", "â€¢": "•",
        "Â\xa0": "\xa0", "Â·": "·"}
MOJI_RE = re.compile("|".join(map(re.escape, sorted(MOJI, key=len,
                                                     reverse=True))))


def unmoji(text):
    return MOJI_RE.sub(lambda m: MOJI[m.group()], text)


# chars held back from each source's tail for phase 2 (~2.1B, + 0.6B of
# corpus4 tasks). Sized so a 1-epoch run with phase 2 from 0.80 at half of
# every batch sees this stream about once
HOLD = {"en_phrase": 0.40e9, "en_textbooks": 0.30e9, "math": 0.35e9,
        "code": 0.20e9, "en_pdfs": 0.20e9, "en_wiki": 0.10e9,
        "tr_finepdfs": 0.25e9, "tr_bilge": 0.15e9, "tr_wiki": 0.10e9,
        "tr_akademik": 0.05e9}


def split_at(text, keep):
    """(head, tail): head is the whole documents of text holding the first
    `keep` chars (the document that crosses keep goes to head)."""
    if keep <= 0:
        return "", text
    if keep >= len(text):
        return text, ""
    k = text.find(SEP, keep)
    return (text, "") if k < 0 else (text[:k + 1], text[k + 1:])


def enc_file(p, fold, pool, hold=0, total=0, block=1 << 28):
    """Encode one source file in ~256M-char blocks cut at a separator.
    The last `hold` of its `total` chars (whole documents) come back
    separately: (main ids, held ids, main chars, held chars)."""
    # ints: HOLD is written as 0.40e9 (a float), and str.find needs ints
    keep = int(total - hold) if hold else 1 << 62
    main, held, nm, nh, seen, carry = [], [], 0, 0, 0, ""
    with open(p, encoding="utf-8") as f:
        while True:
            blk = f.read(block)
            text = carry + blk
            if blk:
                cut = text.rfind(SEP) + 1
                text, carry = (text[:cut], text[cut:]) if cut else ("", text)
            else:
                carry = ""
            if text:
                a, b = split_at(text, keep - seen)
                seen += len(text)
                for t, parts in ((a, main), (b, held)):
                    if t:
                        t = unmoji(t).translate(fold)
                        parts += list(pool.imap(_encode, chunks(t), 1))
                nm, nh = nm + len(a), nh + len(b)
            if not blk:
                break
    ids = [np.frombuffer(b"".join(x), dtype=np.uint16) for x in (main, held)]
    return ids[0], ids[1], nm, nh


def write_shuffled(parts, path):
    """Concatenate parts (each led by a separator) and shuffle documents."""
    full = np.concatenate([np.concatenate([[0], x]).astype(np.uint16)
                           for x in parts if len(x)])
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint16,
                                    shape=full.shape)
    n_docs = shuffle_docs(full, out, seed=0)
    out.flush()
    print(f"{path.name}: {len(full):,} tokens, {n_docs:,} documents shuffled",
          flush=True)
    return len(full)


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
    log = json.load(open(TXT / "build_log.json"))
    assert set(HOLD) <= set(log), set(HOLD) - set(log)

    stats, main_parts, p2_parts = {}, [], []
    with mp.Pool(args.procs, _init, (merges, stoi)) as pool:
        for p in sorted(TXT.glob("*_train.txt")):
            name = p.name[:-10]
            hold = HOLD.get(name, 0)
            m, h, nm, nh = enc_file(p, fold, pool, hold,
                                    log[name]["train_chars"])
            main_parts.append(m)
            if len(h):
                p2_parts.append(h)
            stats[name] = {"chars": nm, "tokens": len(m),
                           "held_chars": nh, "held_tokens": len(h)}
            print(f"  {name:<18} {nm/1e9:6.3f}B chars -> {len(m)/1e9:6.3f}B "
                  f"tokens ({nm/max(1, len(m)):.2f} c/t)"
                  + (f"  held {nh/1e9:.3f}B chars" if nh else ""), flush=True)
        for p in P2_OLD:
            _, h, _, nh = enc_file(p, fold, pool, 1, 1)   # all of it held
            p2_parts.append(h)
            stats[p.name] = {"held_chars": nh, "held_tokens": len(h)}
            print(f"  {p.name:<18} {nh/1e9:6.3f}B chars -> phase 2", flush=True)
    stats["train_tokens"] = write_shuffled(main_parts, OUT / "tok32000_train.npy")
    del main_parts
    stats["phase2_tokens"] = write_shuffled(p2_parts, OUT / "phase2_train.npy")
    del p2_parts

    # ruler: every val card on its own (corpus5 sources + corpus4's phase-2
    # cards); val stream: cards interleaved by document
    ruler, docs = {}, []
    for p in sorted(TXT.glob("*_val.txt")) + P2_OLD_VAL:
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
