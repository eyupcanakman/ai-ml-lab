"""How much does bf16 distort the training loss? (2026-10-11)

Training computes head A's logits inside the fused loss (Liger) as
h @ W^T in the input dtype, bf16 under --bf16. bf16 keeps ~8 significant
bits, so a logit near 320 can only take values 2 apart (320.3 -> 320.0,
321.2 -> 322.0). The 4-epoch model's logits all sit on a ~320 offset, so
its training loss is computed from coarsely rounded logits; our scoring runs
in fp32 and never sees it. This compares the per-token loss with fp32
logits against the same logits rounded the way training rounds them.

    .venv/bin/python bf16_logits_check.py ckpt1.pt [ckpt2.pt ...]
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F

from test_token_model import load_model


def main():
    val = np.load("corpus5_data/tok32000_val.npy")
    n = 8 * 1024
    x = torch.tensor(val[:n].astype(np.int64).reshape(8, 1024), device="mps")
    y = torch.tensor(val[1:n + 1].astype(np.int64).reshape(8, 1024),
                     device="mps")
    for path in sys.argv[1:]:
        m, _ = load_model(path, "mps")
        m.eval()
        m.return_h = True
        with torch.no_grad():
            h, w, b = m(x), m.fc2.weight, m.fc2.bias
            lg32 = h @ w.t() + (b if b is not None else 0)
            lg16 = (h.to(torch.bfloat16) @ w.to(torch.bfloat16).t()).float()
            if b is not None:
                lg16 = lg16 + b
            ce = lambda lg: F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                            y.reshape(-1), reduction="none")
            c32, c16 = ce(lg32), ce(lg16)
            kl = (F.softmax(lg32, -1) * (F.log_softmax(lg32, -1)
                                         - F.log_softmax(lg16, -1))
                  ).sum(-1).mean()
        print(f"{path}\n  top logit {lg32.max(-1).values.mean():.1f}  loss "
              f"fp32 {c32.mean():.4f} -> bf16 {c16.mean():.4f}  per-token "
              f"|error| {(c16 - c32).abs().mean():.4f}  KL {kl:.4f}",
              flush=True)


if __name__ == "__main__":
    main()
