"""Yardstick for the validation loss, written at write-up time (CPU only).

A count table predicts each token of the hex image text from a few earlier
characters. Its loss is in nats per token, the same unit mlx_lm prints.
No neural network is involved.

    python yardstick.py TOKENIZER_JSON mlx_data/train.jsonl mlx_data/valid.jsonl
"""
import json
import math
import sys
from collections import Counter, defaultdict

from tokenizers import Tokenizer

TRAIN_IMAGES = 5000
tok = Tokenizer.from_file(sys.argv[1])


def read(path, limit=None):
    out = []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            text = json.loads(line)["messages"][1]["content"]
            out.append((text, tok.encode(text, add_special_tokens=False)))
    return out


def events(text, enc):
    """(token, short context, long context). The short context is the last
    3 characters (same colour channel, one pixel to the left). The long one
    adds the character 97 back (same value, one row up)."""
    for t, (start, _) in zip(enc.ids, enc.offsets):
        left = text[max(0, start - 3):start]
        up = text[start - 97:start - 96] if start >= 97 else ""
        yield t, left, (left, up)


train = read(sys.argv[2], TRAIN_IMAGES)
valid = read(sys.argv[3])

uni = Counter()
tables = [defaultdict(Counter), defaultdict(Counter)]
for text, enc in train:
    for t, a, b in events(text, enc):
        uni[t] += 1
        tables[0][a][t] += 1
        tables[1][b][t] += 1
totals = [{k: sum(v.values()) for k, v in tb.items()} for tb in tables]

vocab = tok.get_vocab_size()
n_uni = sum(uni.values())
loss = [0.0, 0.0, 0.0]
n = 0
ALPHA = 5.0
for text, enc in valid:
    for t, a, b in events(text, enc):
        p = (uni[t] + 0.01) / (n_uni + 0.01 * vocab)
        loss[0] -= math.log(p)
        for i, ctx in enumerate((a, b), start=1):
            c = tables[i - 1].get(ctx)
            if c is not None:
                p = (c[t] + ALPHA * p) / (totals[i - 1][ctx] + ALPHA)
            loss[i] -= math.log(p)
        n += 1

tokens = [len(e.ids) for _, e in valid]
chars = sum(len(t) for t, _ in valid)
print(f"validation images: {len(valid)}, training images counted: {len(train)}")
print(f"tokens per image text: mean {sum(tokens)/len(tokens):.0f}, "
      f"min {min(tokens)}, max {max(tokens)}")
print(f"characters per token: {chars/sum(tokens):.3f}")
for name, l in zip(("token frequency only",
                    "given the pixel to the left",
                    "given left and the pixel above"), loss):
    print(f"{name:32s} {l/n:.3f} nats per token, "
          f"{l/len(valid)/3072:.3f} nats per hex value")
