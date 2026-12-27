"""#4 confidence gate (2026-10-11): sweep the gate for 3 and 4 heads, greedy
and sampled, on the spec_decode prompts (8 cards x 2 documents, 96-token
prompt, 128 new tokens).

The gate stops drafting in a pass once a branch's own probability of its
drafted token is below the threshold (spec_decode.draft). Output stays
exact; only the number of drafts changes.

Cost per token is priced from component timings measured here at the
average sequence length (median of 40 runs each), because end-to-end
times on MPS swing by up to 18% between identical runs:

    ms/token = (passes x (trunk + head A) + branch_calls x branch) / tokens

Measured end-to-end ms/token is printed too.

    .venv/bin/python gate_sweep.py models/c5_4ep/final/c5_4ep_s0.pt
"""
import argparse
import json
import re
import statistics
import time

import numpy as np
import torch

from build_tok4 import Fold
from build_tokenizer import make_encoder
from spec_decode import CARDS, SEP, decode, logits_A, trunk
from test_token_model import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--prompt-tokens", type=int, default=96)
    ap.add_argument("--gates", default="0,0.1,0.2,0.3,0.4,0.6")
    ap.add_argument("--temps", default="0,0.8")
    ap.add_argument("--configs", default="",
                    help="heads:gate list, e.g. 3:0,4:0.2 (default: 1, 2, "
                         "then 3 and 4 heads at every --gates value)")
    ap.add_argument("--reps", type=int, default=1,
                    help="repeat with new sampling seeds; mean +- spread")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    meta = json.load(open("corpus5_data/tok32000_meta.json"))
    word_re = re.compile(meta["word_re"])
    enc = make_encoder([(tuple(p), n) for p, n in meta["merges"]],
                       {c: i for i, c in enumerate(meta["alphabet"])})
    fold = Fold(set(meta["alphabet"]))

    def encode(t):
        t = t.translate(fold)
        return np.frombuffer(b"".join(enc(w) for w in word_re.findall(t)),
                             dtype=np.uint16).astype(np.int64).tolist()

    dev = a.device
    m, ck = load_model(a.ckpt, dev)
    m.eval()
    K = ck["mtp"]
    prompts = []
    per_card = max(1, a.prompts // len(CARDS))
    for c in CARDS:
        docs = [d for d in open(f"corpus5_txt/{c}_val.txt",
                                encoding="utf-8").read().split(SEP)
                if len(d) > 2000]
        for d in docs[:per_card]:
            prompts.append((c, encode(d)[:a.prompt_tokens]))

    def sync():
        if dev == "mps":
            torch.mps.synchronize()

    def timed(f, reps=40):
        for _ in range(5):
            f()
        xs = []
        for _ in range(reps):
            sync()
            t0 = time.perf_counter()
            f()
            sync()
            xs.append((time.perf_counter() - t0) * 1000)
        return statistics.median(xs)

    with torch.no_grad():
        L = a.prompt_tokens + a.n // 2                  # average length
        x = torch.randint(0, 32000, (1, L), device=dev)
        t_trunk = timed(lambda: logits_A(m, trunk(m, x)[0],
                                         slice(L - 4, L)))
        h, v1 = trunk(m, x)
        b = m.mtp[0]
        t_branch = timed(lambda: m.head(b.fnorm(
            b(h + b.nxt(m.emb(x)), v1, None, None)[0][:, -1])))
        print(f"components at length {L} ({dev}, median of 40): trunk + "
              f"head A {t_trunk:.2f} ms, one branch + its head "
              f"{t_branch:.2f} ms ({t_branch / t_trunk:.0%})")

        decode(m, prompts[0][1], 16, K + 1, 0, 0, dev)          # warm-up
        n_tok = a.n * len(prompts)
        for temp in [float(t) for t in a.temps.split(",")]:
            print(f"\n=== temperature {temp} ("
                  f"{'greedy' if temp == 0 else 'sampled'} check), "
                  f"{len(prompts)} prompts x {a.n} tokens")
            print(f"{'heads':>5} {'gate':>5} {'tok/pass':>9} "
                  f"{'branches/pass':>14} {'priced ms/tok':>14} "
                  f"{'speed-up':>9} {'measured ms/tok':>16} "
                  f"{'same as 1 head':>15}")
            ref, base = {}, None
            configs = ([(1, 0.0)] + [
                (int(c.split(":")[0]), float(c.split(":")[1]))
                for c in a.configs.split(",")] if a.configs else
                [(1, 0.0), (2, 0.0)] + [
                    (hd, float(g)) for hd in (3, 4) if hd <= K + 1
                    for g in a.gates.split(",")])
            for heads, gate in configs:
                rows = []
                for rep in range(a.reps):
                    passes = calls = same = 0
                    wall = 0.0
                    for j, (c, p) in enumerate(prompts):
                        sync()
                        t0 = time.time()
                        r = decode(m, p, a.n, heads, temp,
                                   j + 1000 * rep, dev, gate=gate)
                        sync()
                        wall += (time.time() - t0) * 1000
                        out, ps, cl = r[0], r[1], r[-1]
                        passes += ps
                        calls += cl
                        if temp == 0:
                            if heads == 1:
                                ref[j] = out
                            same += out == ref[j]
                    priced = (passes * t_trunk + calls * t_branch) / n_tok
                    base = base or priced     # 1 head: no randomness in cost
                    rows.append((n_tok / passes, calls / passes, priced,
                                 base / priced, wall / n_tok, same))
                R = np.array(rows)
                spread = (f" +-{R[:, 3].std():.2f}" if a.reps > 1 else "")
                print(f"{heads:>5} {gate:>5.2f} {R[:, 0].mean():>9.3f} "
                      f"{R[:, 1].mean():>14.2f} {R[:, 2].mean():>14.2f} "
                      f"{R[:, 3].mean():>8.2f}x{spread} "
                      f"{R[:, 4].mean():>16.2f} "
                      + (f"{int(R[:, 5].min()):>9}/{len(prompts)}"
                         if temp == 0 else f"{'exact by rule':>15}"),
                      flush=True)


if __name__ == "__main__":
    main()
