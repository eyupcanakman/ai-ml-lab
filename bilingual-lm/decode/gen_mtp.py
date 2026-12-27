"""Multi-token generation test for --mtp checkpoints (2026-10-09).

Heads: A predicts token t+1 from the trunk; branch k (B, C, D) predicts
token t+k+1, fed the tokens before it. Two measurements:

1. SELF-SPECULATIVE GREEDY (exact): the output is identical to plain
   head-A greedy decoding. Per pass, A gives the next token and B..D
   draft the following ones; the next pass checks the drafts against
   A's own greedy choices and keeps the longest matching run. Reported:
   how often each draft matches, and tokens per pass (1 = no speed-up,
   K+1 = every draft kept). Computed on head-A greedy continuations:
   draft k at position i is kept iff drafts 1..k all equal the greedy
   tokens, which is exactly the run a verifying pass would accept.

2. UNVERIFIED (approximate): sample 1, 2, 3 or 4 tokens per pass with no
   check, then score the generated text with head A (nats/char of the
   continuation given the prompt; lower = more like what A itself
   predicts). Shows the quality cost of skipping verification.

    .venv/bin/python gen_mtp.py ckpt.pt [--n 128] [--prompts 12]
"""
import argparse
import json
import re

import numpy as np
import torch
import torch.nn.functional as F

from build_tok4 import Fold
from build_tokenizer import make_encoder
from test_token_model import load_model

SEP = "\x00"
CARDS = ["en_wiki", "en_web", "en_textbooks", "en_news", "tr_wiki",
         "tr_fw2hq", "tr_news", "tr_akademik"]


def heads_logits(model, seq, K, dev):
    """Logits of every head at every position, with branch k fed the true
    token t+k+1 from seq (positions without one are fed 0 and not used).
    -> list of K+1 tensors (L, V)."""
    L = len(seq)
    x = torch.tensor([seq], device=dev)
    pad = seq + [0] * (K + 1)
    feeds = [torch.tensor([pad[k + 1:k + 1 + L]], device=dev) for k in range(K)]
    with torch.no_grad():
        hs = model(x, feeds)
        return [model.head(h)[0].float() for h in hs]


def draft_chain(model, seq, K, per, dev, temp, gen):
    """Sample `per` tokens (1..K+1) in one logical pass: A's token, then each
    branch fed the tokens sampled before it. (Recomputed per branch here
    for simplicity; a real decoder runs the trunk once.)"""
    ext = list(seq)
    for k in range(per):
        lg = heads_logits(model, ext, K, dev)[k][len(seq) - 1]
        p = F.softmax(lg / temp, -1)
        ext.append(int(torch.multinomial(p.cpu(), 1, generator=gen)))
    return ext[len(seq):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--prompt-tokens", type=int, default=96)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--show", default="0",
                    help="comma-separated prompt indices to print samples for")
    a = ap.parse_args()
    show = [int(i) for i in a.show.split(",")]
    meta = json.load(open("corpus5_data/tok32000_meta.json"))
    itos = meta["itos"]
    word_re = re.compile(meta["word_re"])
    enc = make_encoder([(tuple(p), n) for p, n in meta["merges"]],
                       {c: i for i, c in enumerate(meta["alphabet"])})
    fold = Fold(set(meta["alphabet"]))

    def encode(t):
        t = t.translate(fold)
        return np.frombuffer(b"".join(enc(w) for w in word_re.findall(t)),
                             dtype=np.uint16).astype(np.int64).tolist()

    dev = a.device
    model, ck = load_model(a.ckpt, dev)
    K = ck.get("mtp", 0)
    assert K, "not an --mtp checkpoint"
    lens = torch.tensor([len(s) for s in itos], dtype=torch.float32)

    prompts = []
    per_card = max(1, a.prompts // len(CARDS))
    for c in CARDS:
        docs = [d for d in open(f"corpus5_txt/{c}_val.txt",
                                encoding="utf-8").read().split(SEP)
                if len(d) > 2000]
        for d in docs[:per_card]:
            prompts.append((c, encode(d)[:a.prompt_tokens]))

    # ---- 1. self-speculative greedy
    keep = np.zeros(K)            # draft k kept (all drafts before it kept)
    n_pos, tok_per_pass = 0, []
    for c, p in prompts:
        seq = list(p)
        for _ in range(a.n):                     # head-A greedy continuation
            lg = heads_logits(model, seq, K, dev)[0][-1]
            seq.append(int(lg.argmax()))
        lg = heads_logits(model, seq, K, dev)
        P = len(p)
        for i in range(P - 1, len(seq) - K - 1):
            # at position i, A's token is seq[i+1] by construction; draft k
            # (branch k-1, k = 1..K) predicts seq[i+k+1]
            run = 0
            for k in range(1, K + 1):
                if int(lg[k][i].argmax()) != seq[i + k + 1]:
                    break
                run += 1
            keep[:run] += 1
            n_pos += 1
        # walk the greedy text pass by pass: each pass emits 1 + kept drafts
        i, passes = P - 1, 0
        while i < len(seq) - K - 1:
            run = 0
            for k in range(1, K + 1):
                if int(lg[k][i].argmax()) != seq[i + k + 1]:
                    break
                run += 1
            i += 1 + run
            passes += 1
        tok_per_pass.append((len(seq) - K - 1 - (P - 1)) / passes)
    print(f"model {a.ckpt}  K {K}  prompts {len(prompts)}  {a.n} tokens each")
    print("SELF-SPECULATIVE GREEDY (output identical to head-A greedy)")
    for k in range(K):
        print(f"  draft {'BCD'[k]} kept (with all earlier drafts): "
              f"{keep[k] / n_pos:.3f}")
    print(f"  tokens per pass: {np.mean(tok_per_pass):.3f}  "
          f"(1 = no speed-up, {K + 1} = max)")

    # ---- 2. unverified multi-token sampling, scored by head A
    print(f"UNVERIFIED SAMPLING (temp {a.temp}), head-A nats/char of the "
          "generated text (lower = closer to A's own predictions)")
    sample = {}
    for per in range(1, K + 2):
        gen = torch.Generator().manual_seed(0)
        nats = chars = 0.0
        for j, (c, p) in enumerate(prompts):
            seq = list(p)
            while len(seq) - len(p) < a.n:
                seq += draft_chain(model, seq, K, per, dev, a.temp, gen)
            seq = seq[:len(p) + a.n]
            lg = heads_logits(model, seq, K, dev)[0]
            y = torch.tensor(seq[len(p):])
            nats += F.cross_entropy(lg[len(p) - 1:-1].cpu(), y,
                                    reduction="sum").item()
            chars += lens[y].sum().item()
            if j in show:
                sample[j, per] = "".join(itos[t] for t in seq[len(p):])
                sample[j, 0] = "".join(itos[t] for t in p)
        print(f"  {per} token(s) per pass: {nats / chars:.4f}")
    for j in show:
        print(f"\n===== prompt {j} ({prompts[j][0]}):\n" + sample[j, 0])
        for per in range(1, K + 2):
            print(f"\n--- {per} token(s) per pass:\n{sample[j, per]}")


if __name__ == "__main__":
    main()
