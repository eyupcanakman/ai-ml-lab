"""Sampled generation from a byte-bits model, one byte per step or K bytes
per step from the multi-byte head (2026-10-10).

Each byte's distribution is the normalized product of its code's outputs
(build_byte_bits.byte_logp), sampled at a temperature. In K-per-step mode
one forward pass gives bytes 1..K, each drawn from its own distribution
(byte 2 does not see the drawn byte 1), and all K are appended.

Quality = self-score: the generated continuation scored by the same model's
next-byte head, one forward pass over prompt + continuation (nats/byte;
lower = more consistent with what the model believes). Also the share of
broken UTF-8 and the generation speed.

    .venv/bin/python gen_byte_bits.py results/bytebits/bb5-a-w01-epoch/<run>.pt
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from build_byte_bits import BitEmbed, codebook, parity_sets
from build_token_model import TokenModel

PROMPTS = ["en_wiki", "tr_wiki", "code"]


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    m = TokenModel(256, a["hidden"], a["hidden"], a["ctx"], a["slots"],
                   a["blocks"], a["heads"], 32, 4, swiglu=True, nope_heads=1,
                   canon=True, tie=False, qk_norm=True, vres=True,
                   final_norm=True)
    m.emb = BitEmbed(a["hidden"])
    del m.fc2
    m.return_h = True
    m.load_state_dict(ck["model"])
    sets = ([tuple(int(i) for i in g.split(",")) for g in
             a["parities"].split(";")] if a["parities"]
            else parity_sets(a["outputs"]))
    head = nn.Linear(a["hidden"], a.get("ahead", 1) * a["outputs"])
    head.load_state_dict(ck["head"])
    return (m.to(dev).eval(), head.to(dev).eval(), codebook(sets).to(dev), a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--data", default="bytes5_data")
    ap.add_argument("--n", type=int, default=400, help="bytes to generate")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    dev = args.device
    model, head, C, a = load(args.ckpt, dev)
    K, n_out, T = a.get("ahead", 1), a["outputs"], a["ctx"]
    val = np.load(f"{args.data}/bytes_val.npy")
    meta = json.load(open(f"{args.data}/meta.json"))

    @torch.no_grad()
    def logp_all(seq):
        """(len, K, 256) log P(byte) for every position of seq[-T:]."""
        x = torch.tensor([seq[-T:]], device=dev)
        with torch.autocast(dev, dtype=torch.bfloat16):
            z = head(model(x)).float()[0].unflatten(-1, (K, n_out))
        lp = F.logsigmoid(z) @ C.T + F.logsigmoid(-z) @ (1 - C).T
        return F.log_softmax(lp, -1)

    def generate(prompt, per_step, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        seq = list(prompt)
        while len(seq) - len(prompt) < args.n:
            lp = logp_all(seq)[-1, :per_step].cpu()        # (per_step, 256)
            if args.temp == 0:                             # most likely
                seq += lp.argmax(-1).tolist()
            else:
                p = torch.softmax(lp / args.temp, -1)
                seq += torch.multinomial(p, 1, generator=g)[:, 0].tolist()
        return seq[:len(prompt) + args.n]

    def self_score(prompt, seq):
        lp = logp_all(seq)[:, 0]                          # next-byte head
        off = len(seq[-T:]) - len(seq)                    # 0 when it fits
        tgt = torch.tensor(seq[1:], device=dev)
        nll = -lp[:-1].gather(-1, tgt[:, None])[:, 0]
        return nll[len(prompt) - 1 + off:].mean().item()

    rows, samples = [], {}
    for src in PROMPTS:
        m = next(m for m in meta["sources"] if m["source"] == src)
        prompt = val[m["val_start"]:m["val_start"] + 128].tolist()
        for per_step in sorted({1, K}):
            for seed in range(args.seeds):
                if dev == "mps":
                    torch.mps.synchronize()
                t0 = time.time()
                seq = generate(prompt, per_step, seed)
                if dev == "mps":
                    torch.mps.synchronize()
                ms = (time.time() - t0) * 1000 / args.n
                text = bytes(seq[len(prompt):]).decode("utf-8", "replace")
                rows.append((src, per_step, seed, self_score(prompt, seq),
                             text.count("�") / max(1, len(text)), ms))
                if seed == 0:
                    samples[(src, per_step)] = (
                        bytes(prompt).decode("utf-8", "replace"), text)
    print(f"temperature {args.temp}, {args.n} bytes, {args.seeds} seeds; "
          "self-score = next-byte nats/byte of the continuation")
    print(f"{'prompt':<9} {'bytes/step':>10} {'self-score':>11} "
          f"{'broken chars':>13} {'ms/byte':>8}")
    for src in PROMPTS:
        for per_step in sorted({1, K}):
            r = [x for x in rows if x[0] == src and x[1] == per_step]
            print(f"{src:<9} {per_step:>10} "
                  f"{np.mean([x[3] for x in r]):>11.4f} "
                  f"{np.mean([x[4] for x in r]):>12.2%} "
                  f"{np.mean([x[5] for x in r]):>8.1f}")
    for (src, per_step), (p, t) in samples.items():
        print(f"\n=== {src}, {per_step} byte(s) per step, seed 0\n"
              f"PROMPT: {p[-80:]!r}\nGEN: {t[:300]!r}")


if __name__ == "__main__":
    main()
