"""What would independent per-bit outputs cost? (2026-10-09)

Idea: one output per bit of the next character, each a sigmoid ("is this
bit 1?"), no softmax, decoded by thresholding every output at 0.5.

Measured WITHOUT training a new model, from the trained char model
(results/bitlm8/char.pt, softmax over the 68 characters): at every val
position it gives p(c) for each character c. The best any independent-bit
head can say about bit b is its marginal m_b = sum of p(c) over the
characters whose code has a 1 at bit b. Reported:

  1. loss: softmax -log p(true char) vs independent bits
     -sum_b log(m_b or 1 - m_b), both nats/char
  2. threshold decoding (bit b = 1 iff m_b > 0.5) vs the softmax's top
     character: same, a different real character, or a pattern that is no
     character at all (the 7-bit code uses 68 of its 128 patterns)

    .venv/bin/python analyze_bit_factorized.py [--device mps]
"""
import argparse
import json

import numpy as np
import torch

from build_bit_model import DATA, build_codes
from build_token_model import TokenModel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/bitlm8/char.pt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--examples", type=int, default=12)
    a = ap.parse_args()
    dev = a.device
    ck = torch.load(a.ckpt, weights_only=False, map_location="cpu")
    args, itos = ck["args"], ck["itos"]
    V, T = len(itos), args["ctx_chars"]
    model = TokenModel(V, args["hidden"], args["hidden"], T, args["slots"],
                       args["blocks"], args["heads"], 32, 4, swiglu=True,
                       nope_heads=1, canon=True, tie=True, qk_norm=True,
                       vres=True)
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    val = torch.from_numpy(np.load(f"{DATA}_val.npy")[:args["eval_chars"]]
                           .astype(np.int64)).to(dev)
    codes = build_codes("fixed", np.ones(V))
    L = len(codes[0])
    tab = torch.tensor(codes, dtype=torch.float32, device=dev)   # (V, L)
    pat2id = {sum(b << (L - 1 - i) for i, b in enumerate(c)): k
              for k, c in enumerate(codes)}
    lut = torch.full((2 ** L,), -1, dtype=torch.long)
    for pat, k in pat2id.items():
        lut[pat] = k
    lut = lut.to(dev)
    weights = 2 ** torch.arange(L - 1, -1, -1, device=dev)

    skip = 64
    soft = fact = n = 0.0
    same = other = invalid = right_soft = right_thr = 0
    ex = []
    starts = torch.arange(0, len(val) - T - 1, T - skip, device=dev)
    with torch.no_grad():
        for i in range(0, len(starts), 16):
            ix = starts[i:i + 16, None] + torch.arange(T, device=dev)
            x, y = val[ix], val[ix + 1]
            p = torch.softmax(model(x)[:, skip:].float(), -1)    # (B, t, V)
            y = y[:, skip:]
            soft += -torch.log(p.gather(-1, y[..., None]).clamp_min(1e-12)
                               ).sum().item()
            m = (p @ tab).clamp(1e-7, 1 - 1e-7)                  # P(bit = 1)
            yb = tab[y]                                          # true bits
            fact += -(yb * m.log() + (1 - yb) * (1 - m).log()).sum().item()
            n += y.numel()
            pat = ((m > 0.5).long() * weights).sum(-1)
            dec = lut[pat]                                       # -1 = none
            top = p.argmax(-1)
            same += (dec == top).sum().item()
            invalid += (dec < 0).sum().item()
            other += ((dec >= 0) & (dec != top)).sum().item()
            right_soft += (top == y).sum().item()
            right_thr += (dec == y).sum().item()
            if len(ex) < a.examples:
                for b_, t_ in ((dec != top) & (dec >= 0)).nonzero().tolist():
                    pv, pi = p[b_, t_].topk(3)
                    ex.append((itos[dec[b_, t_]], [(itos[j], round(v, 2))
                               for v, j in zip(pv.tolist(), pi.tolist())],
                               itos[y[b_, t_]]))
                    if len(ex) >= a.examples:
                        break
    print(f"positions {int(n):,}  code {L} bits/char")
    print(f"loss nats/char: softmax {soft / n:.4f}  independent bits "
          f"{fact / n:.4f}  (cost {fact / n - soft / n:+.4f})")
    print(f"threshold decode vs softmax top: same {same / n:.2%}  "
          f"different real char {other / n:.2%}  no char {invalid / n:.2%}")
    print(f"next char right: softmax top {right_soft / n:.2%}  "
          f"threshold {right_thr / n:.2%}")
    print("examples (threshold gives | softmax top 3 | truth):")
    for d, top3, t in ex:
        print(f"  {d!r:6} | {top3} | {t!r}")


if __name__ == "__main__":
    main()
