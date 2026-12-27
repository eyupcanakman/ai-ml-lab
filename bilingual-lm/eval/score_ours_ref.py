"""Score a corpus4-tokenizer checkpoint on the reference comparison text:
corpus3's ten domain cards (first 200k chars each) plus the fresh Wikipedia
EN/TR text, so it lands on the same axis as the eleven public models in
results/size_quality_2026-10-05.jsonl and results/fresh_ctx1_2026-10-06.jsonl.

Protocol = our evaluate(): windows of 256 tokens, stride 192, score tokens
64..255; nats/char = total nats / total characters of the scored targets.
The text is folded into the model's alphabet first (same Fold as
build_tok4.py), exactly as its training data was.

    .venv/bin/python score_ours_ref.py models/c4_long_final/c4_long_512x8_fnorm_s0.pt
    .venv/bin/python score_ours_ref.py CKPT --win 1024   # the refs' 4x-context run

--win 1024 matches results/fresh_ctx4_2026-10-06.jsonl (references given 4x
the characters of our 256-token window). params counts what head A uses:
--mtp branch blocks are left out.
"""
import argparse
import json
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F

from build_tok4 import Fold
from build_tokenizer import make_encoder
from compare_hf import domain_texts
from test_token_model import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--win", type=int, default=256)
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    path, dev = a.ckpt, a.device
    meta = json.load(open("corpus4_data/tok32000_meta.json"))
    itos, alphabet = meta["itos"], meta["alphabet"]
    word_re = re.compile(meta["word_re"])
    stoi = {c: i for i, c in enumerate(alphabet)}
    merges = [(tuple(p), n) for p, n in meta["merges"]]
    enc = make_encoder(merges, stoi)
    fold = Fold(set(alphabet))
    lens = np.array([len(s) for s in itos])

    texts = domain_texts("corpus3_data", 200_000)
    for name in ("freshen", "freshtr"):
        ids = np.load(f"corpus3_fresh/{name}_val.npy")
        base = json.load(open("corpus3_fresh/char_meta.json"))["itos"]
        texts[name] = "".join(base[i] for i in ids).replace("\x00", "\n\n")

    model, _ = load_model(path, dev)
    T, skip = a.win, 64
    row = {"model": "OURS " + (a.name or path.split("/")[-1][:-3]),
           "win": T, "params": sum(p.numel() for n, p in
                                   model.named_parameters()
                                   if not n.startswith("mtp."))}
    for d, text in texts.items():
        t = text.translate(fold)
        ids = np.frombuffer(b"".join(enc(w) for w in word_re.findall(t)),
                            dtype=np.uint16).astype(np.int64)
        ids_t = torch.from_numpy(ids).to(dev)
        starts = list(range(0, len(ids) - T - 1, T - skip))
        nats = chars = 0.0
        with torch.no_grad():
            for b in range(0, len(starts), 16):
                ix = torch.tensor(starts[b:b + 16], device=dev).unsqueeze(1) \
                    + torch.arange(T, device=dev)
                x, y = ids_t[ix], ids_t[ix + 1]
                lg = model(x)[:, skip:].float()
                nats += F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                        y[:, skip:].reshape(-1),
                                        reduction="sum").item()
                chars += lens[y[:, skip:].cpu().numpy()].sum()
        row[d] = round(nats / chars, 4)
        print(f"{d:<9} {row[d]:.4f}  ({len(t) / len(ids):.2f} chars/tok)",
              file=sys.stderr, flush=True)
    print(json.dumps(row))


if __name__ == "__main__":
    main()
