"""Output-vocabulary trimming, step 0 (2026-10-20): how
much English text the most used N tokens cover, and what the rest costs.

Rank tokens by count on a sample of the training mix (data_files.py
positions from a seed the runs never used), then on the held-out files
(never trained on) measure for each N:
  - share of tokens inside the top N,
  - share of documents that need any token outside it,
  - length cost: every outside token re-spelled with kept tokens (greedy
    longest match over their bytes; the 256 single-byte tokens are always
    kept, so any text stays writable).
Tokenizer only, light CPU.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SNAP = (__import__("os").path.expanduser("~") + "/.cache/huggingface/hub/models--Qwen--Qwen3.5-35B-A3B-"
        "Base/snapshots/0f0813072d2358973511097385626f21fcb6d422")
SIZES = (8192, 16384, 32768, 65536)


def byte_decoder():
    """GPT-2 byte-level BPE: printable stand-in character -> byte."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(tok):
    dec = byte_decoder()
    out = {}
    special = set(tok.all_special_ids) | set(tok.added_tokens_decoder)
    for t, i in tok.get_vocab().items():
        if i in special or any(c not in dec for c in t):
            continue
        out[i] = bytes(dec[c] for c in t)
    return out


def respell(b, kept, maxlen):
    """Greedy longest match of byte string b over kept byte strings."""
    n, i = 0, 0
    while i < len(b):
        for L in range(min(maxlen, len(b) - i), 0, -1):
            if b[i:i + L] in kept:
                i += L
                n += 1
                break
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tokens", type=float, default=8e6)
    ap.add_argument("--held-docs", type=int, default=300)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--out", default=os.path.join(
        HERE, "..", "results", "remote_experts", "vocab_coverage.json"))
    ap.add_argument("--ids-out", default=None,
                    help="also save the kept output rows: the 256 single "
                         "bytes and the special tokens, then the most used "
                         "tokens up to --keep")
    ap.add_argument("--keep", type=int, default=65536)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    import qwen_pieces as qp
    import data_files as df
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(SNAP)
    tb = token_bytes(tok)
    singles = {i for i, b in tb.items() if len(b) == 1}
    assert len(singles) == 256, len(singles)

    # held-out documents first (their hashes are excluded from the sample)
    held, hashes = [], set()
    for name, _ in qp.MIX:
        fs, kind, field, skip, _, hfiles = qp.source_files(name)
        for text, ids in df.held_docs(
                fs, hfiles, kind, field, skip, a.held_docs,
                lambda t: tok(t, add_special_tokens=False)["input_ids"],
                log=lambda *x: None):
            held.append((name, ids))
            hashes.add(df.text_hash(text))
    print(f"[{time.time() - t0:.0f}s] held-out: {len(held)} documents, "
          f"{sum(len(i) for _, i in held):,} tokens", flush=True)

    counts = Counter()
    mix = qp.Mix(tok, a.seed, 8, 2048, exclude=hashes)
    n = 0
    while n < a.train_tokens:
        x, _ = mix.next("cpu")
        counts.update(x.reshape(-1).tolist())
        n += x.numel()
    print(f"[{time.time() - t0:.0f}s] training-mix sample: {n:,} tokens, "
          f"{len(counts):,} distinct", flush=True)

    ranked = [i for i, _ in counts.most_common() if i in tb]
    if a.ids_out:
        import torch
        special = sorted(set(tok.all_special_ids)
                         | set(tok.added_tokens_decoder))
        keep = sorted(singles) + [i for i in special if i not in singles]
        seen = set(keep)
        for i in ranked:
            if len(keep) >= a.keep:
                break
            if i not in seen:
                keep.append(i)
                seen.add(i)
        torch.save({"ids": torch.tensor(sorted(keep)), "n_special":
                    len(special), "train_tokens": n, "seed": a.seed},
                   a.ids_out)
        print(f"kept rows: {len(keep)} ({len(special)} special, 256 single "
              f"bytes) -> {a.ids_out}", flush=True)
    res = {"vocab": len(tok), "train_tokens": n, "distinct": len(counts),
           "held_docs": len(held), "sizes": {}}
    for N in SIZES:
        keep = set(ranked[:N]) | singles
        kept_b = {tb[i] for i in keep}
        maxlen = max(len(b) for b in kept_b)
        tot = inside = docs_out = after = 0
        per_src = Counter()
        per_src_tot = Counter()
        for name, ids in held:
            out = 0
            for i in ids:
                tot += 1
                per_src_tot[name] += 1
                if i in keep:
                    inside += 1
                    after += 1
                else:
                    out += 1
                    per_src[name] += 1
                    after += respell(tb[i], kept_b, maxlen) if i in tb else 1
            docs_out += out > 0
        res["sizes"][N] = {
            "kept_rows": len(keep),
            "token_share_inside": inside / tot,
            "docs_needing_outside": docs_out / len(held),
            "length_after_respell": after / tot,
            "outside_share_by_source": {k: per_src[k] / per_src_tot[k]
                                        for k in per_src_tot},
            "output_head_MB_4bit": len(keep) * (2048 * 0.5 + 2048 / 128 * 2)
            / 1e6}
        r = res["sizes"][N]
        print(f"top {N}: inside {r['token_share_inside']:.5f}, docs needing "
              f"outside {r['docs_needing_outside']:.3f}, length x"
              f"{r['length_after_respell']:.4f}, head "
              f"{r['output_head_MB_4bit']:.1f} MB; outside by source "
              + ", ".join(f"{k} {v:.4f}" for k, v in
                          r["outside_share_by_source"].items()), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[{time.time() - t0:.0f}s] -> {a.out}")


if __name__ == "__main__":
    main()
