"""Sticky routing on the Phase D shared bank (2026-10-16). No training: the trained 128-expert
model, with its router's choice changed at inference time.

Each round, before the top-k pick, `bonus` is added to the router score of
every expert this text has already loaded. A token at position t, round r
counts as loaded: every expert picked by earlier tokens in rounds 1..r, by
earlier tokens in this round, and by itself in earlier rounds. (In real
decoding an earlier token's later rounds have also run; leaving those out
makes this a slightly weaker policy than a device could use, never a
stronger one.) The chosen experts are mixed with the model's own router
probabilities, rescaled to sum to 1, as in training.

Per config: loss (nats/token) on the ruler's 12 domains, 4 windows of 512
tokens each, and distinct experts a text has touched after 40 / 128 / 512
tokens. Configs: bonus 0 (the model as trained) up to 8, and top-1 (no
bonus) for comparison. Local CPU, fp32, light:

    nice -n 10 env OMP_NUM_THREADS=4 .venv/bin/python \\
        remote_experts/sticky_sweep.py results/loop_d1/ckpt/shared_fast_s0.pt
"""
import argparse
import json
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from loop_usage import DOMAINS  # noqa: E402
from test_token_model import load_model  # noqa: E402

T, WINS, SKIP = 512, 4, 16
AT = (40, 128, 512)


def sticky_forward(self, u, wc=None, dmy=None):
    """loop_model.Bank.forward (batch 1, fp32 reference path) with the
    sticky pick. self.bonus, self.kk: this config; self.call counts rounds
    within one model call."""
    r = self.call % self.rounds
    self.call += 1
    sh = u.shape
    x = u.reshape(-1, sh[-1])
    N, n, k = x.shape[0], self.n, self.kk
    if r == 0:
        self.acc = torch.zeros(N, n, dtype=torch.bool)   # own earlier rounds
        self.picks = []
    s = self.router(x).float()
    p = torch.softmax(s, -1)
    if self.bonus:
        # loaded before this round: anything any token <= t picked in an
        # earlier round; then this round's picks of tokens < t, one by one
        cum = (self.acc.cumsum(0) > 0).numpy()
        sn = s.numpy()
        run = np.zeros(n, dtype=bool)
        e = np.empty((N, k), dtype=np.int64)
        for t in range(N):
            sc = sn[t] + self.bonus * (cum[t] | run)
            top = np.argpartition(-sc, k)[:k] if k < n else np.arange(n)
            top = top[np.argsort(-sc[top])]
            e[t] = top
            run[top] = True
        e = torch.from_numpy(e)
    else:
        e = p.topk(k, -1).indices
    pk = p.gather(1, e)
    w = pk / pk.sum(-1, keepdim=True)
    self.acc[torch.arange(N)[:, None], e] = True
    self.picks.append(e)
    ef = e.reshape(-1)
    counts = torch.zeros(n, dtype=torch.long).scatter_add_(
        0, ef, torch.ones_like(ef))
    order = torch.argsort(ef, stable=True)
    ys = self._split(x[order // k], counts)
    y = torch.empty_like(ys).index_copy(0, order, ys)
    y = (y.view(N, k, -1) * w[..., None]).sum(1)
    return y.view(*sh[:-1], -1), (counts.float(), p.sum(0), N), e


def evaluate(m, bk, data, bonus, kk):
    bk.bonus, bk.kk = bonus, kk
    tot = n = 0
    seen = {L: [] for L in AT}
    per = {}
    with torch.no_grad():
        for d, ids in data.items():
            dt = dn = 0
            for w in range(WINS):
                x = ids[w * T:(w + 1) * T][None]
                y = ids[w * T + 1:(w + 1) * T + 1][None]
                bk.call = 0
                lg = m(x)
                dt += F.cross_entropy(lg[0, SKIP:], y[0, SKIP:],
                                      reduction="sum").item()
                dn += T - SKIP
                pk = torch.cat(bk.picks, 1)              # (T, rounds * k)
                for L in AT:
                    seen[L].append(len(set(pk[:L].flatten().tolist())))
            per[d] = dt / dn
            tot += dt
            n += dn
    return tot / n, {L: float(np.mean(v)) for L, v in seen.items()}, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--ruler", default=f"{ROOT}/corpus6_data/ruler.npz")
    ap.add_argument("--bonus", default="0,0.5,1,2,3,4,6,8")
    ap.add_argument("--out", default=f"{ROOT}/results/loop_d1/sticky_sweep.json")
    a = ap.parse_args()
    m, ck = load_model(a.ckpt, "cpu")
    assert ck.get("arch") == "loop" and ck.get("share"), "shared bank only"
    bk = m.banks[0]
    bk.rounds = m.rounds
    bk.forward = types.MethodType(sticky_forward, bk)
    z = np.load(a.ruler)
    # windows from the second half of each card (loop_usage's test half)
    data = {d: torch.from_numpy(z[d].astype(np.int64))[4 * 2048:]
            for d in DOMAINS}
    configs = [(float(b), bk.k) for b in a.bonus.split(",")] + [(0.0, 1)]
    rows = []
    base = None
    print(f"{a.ckpt}: {len(DOMAINS)} domains x {WINS} windows x {T} tokens; "
          f"distinct experts (of {bk.n}) after {AT} tokens", flush=True)
    for bonus, kk in configs:
        loss, seen, per = evaluate(m, bk, data, bonus, kk)
        if base is None:
            base, base_per = loss, per
        worst = max(per, key=lambda d: per[d] - base_per[d])
        name = f"top-{kk}, bonus {bonus:g}"
        print(f"{name:<18} loss {loss:.4f} ({loss - base:+.4f})  "
              + "  ".join(f"@{L} {seen[L]:5.1f}" for L in AT)
              + f"  worst domain {worst} {per[worst] - base_per[worst]:+.4f}",
              flush=True)
        rows.append({"k": kk, "bonus": bonus, "loss": loss,
                     "delta": loss - base, "distinct": seen, "per": per})
    json.dump({"ckpt": a.ckpt, "T": T, "wins": WINS, "rows": rows},
              open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
