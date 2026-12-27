"""Expert usage + restriction test for a Phase D checkpoint (looped core
with one shared bank, or the standard-MoE variant). Local CPU,
fp32, light (nice 10, 4 threads).

Per domain card: 8 windows of 2048 tokens; windows 0-3 = calibration
(which experts the domain uses), windows 4-7 = test (restricted loss).

    nice -n 10 env OMP_NUM_THREADS=4 .venv/bin/python loop_usage.py CKPT

Measures (shared bank: expert ids 0..n-1; standard MoE: (round, id)):
  repeat     share of a token's picks in rounds 2.. that repeat an expert
             the token already used in an earlier round (shared bank only)
  per token  distinct experts one token touches over all rounds (max R*k)
  per window distinct experts one 2048-token window touches
  cover90    experts needed to cover 90% of the domain's picks, per bank
  rounds     mean overlap of the 16 most-used experts (scaled: 16 per
             128) between two rounds (shared bank only; chance = 16/128)
  domains    mean overlap of two domains' 16 most-used experts
  dead       experts under 0.1% of all picks (all domains pooled)
  restrict   test loss change (nats/token) when each bank may only pick
             the domain's top-M calibration experts (M of 128 = 16/32/64;
             the standard MoE keeps the same FRACTION of each bank)
  pooled     the same with ONE top-M set for every domain, taken from the
             calibration picks of all 12 domains together: if it is as good
             as "restrict", the domain sets carry no domain-specific experts
             (usage is just concentrated on a common set)
"""
import argparse
import itertools
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from test_token_model import load_model

DOMAINS = ("code", "math", "p2_arith", "en_wiki", "en_news", "en_dialogue",
           "en_tinystories", "en_qa", "tr_wiki", "tr_news", "tr_forum",
           "p2_c6_par_nllb")
T, WINS, SKIP = 2048, 8, 64


def run(m, ids, wins):
    """-> (loss nats/token over positions >= SKIP, picks (R, W, T, k))."""
    tot, n, picks = 0.0, 0, []
    with torch.no_grad():
        for w in wins:
            x = ids[w * T:(w + 1) * T][None].long()
            y = ids[w * T + 1:(w + 1) * T + 1][None].long()
            lg = m(x)
            tot += F.cross_entropy(lg[0, SKIP:], y[0, SKIP:],
                                   reduction="sum").item()
            n += T - SKIP
            picks.append(torch.stack([p.view(T, -1) for p in m.round_picks]))
    return tot / n, torch.stack(picks, 1)          # (R, W, T, k)


def counts(m, p):
    """picks (R, W, T, k) -> per-bank pick counts [(n,), ...]."""
    nb = len(m.banks)
    c = [torch.zeros(m.banks[j].n, dtype=torch.long) for j in range(nb)]
    for r in range(p.shape[0]):
        j = 0 if m.share else r
        c[j] += torch.bincount(p[r].reshape(-1), minlength=m.banks[j].n)
    return c


def cover90(c):
    s = c.sort(descending=True).values.cumsum(0)
    return int((s < 0.9 * s[-1]).sum()) + 1


def ktop(n):
    """the "top 16" set size scaled to the bank: 16 of 128, 3 of 21"""
    return max(2, round(16 * n / 128))


def topset(c):
    return set(c.argsort(descending=True)[:ktop(c.numel())].tolist())


def restrict(m, cc, ids, base_test):
    """test loss change when each bank may only pick its top-M experts by
    the calibration counts cc, for M of 128 = 16/32/64"""
    k, out = m.banks[0].k, {}
    for M in (16, 32, 64):
        for j, b in enumerate(m.banks):
            keep = max(k, round(M * b.n / 128))
            mask = torch.zeros(b.n, dtype=torch.bool)
            mask[cc[j].argsort(descending=True)[:keep]] = True
            b.allowed = mask
        lt, _ = run(m, ids, range(4, WINS))
        out[M] = lt - base_test
    for b in m.banks:
        b.allowed = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--ruler", default="corpus6_data/ruler.npz")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.manual_seed(0)
    m, _ = load_model(a.ckpt, "cpu")
    m.record = True
    n, R, k = m.banks[0].n, m.rounds, m.banks[0].k
    z = np.load(a.ruler)
    res = {"ckpt": a.ckpt, "share": m.share, "rounds": R, "bank": n, "k": k,
           "domains": {}}
    allc = [torch.zeros(b.n, dtype=torch.long) for b in m.banks]
    calc = [torch.zeros(b.n, dtype=torch.long) for b in m.banks]
    tops, texts = {}, {}
    print(f"{a.ckpt}: {'shared bank' if m.share else 'standard MoE'}, "
          f"{R} rounds, top-{k} of {n}{'' if m.share else ' per round'}")
    for d in DOMAINS:
        ids = torch.from_numpy(z[d].astype(np.int64))
        assert len(ids) > WINS * T + 1, d
        base_cal, pc = run(m, ids, range(4))
        base_test, pt = run(m, ids, range(4, WINS))
        p = torch.cat([pc, pt], 1)                     # (R, W, T, k)
        c = counts(m, p)
        for j in range(len(c)):
            allc[j] += c[j]
        row = {"loss_test": base_test}
        tok = p.permute(1, 2, 0, 3).reshape(WINS * T, R, k)   # per token
        if m.share:
            seen = torch.zeros(WINS * T, n, dtype=torch.bool)
            rep = tot = 0
            for r in range(R):
                e = tok[:, r]                           # (N, k)
                if r:
                    rep += seen.gather(1, e).sum().item()
                    tot += e.numel()
                seen.scatter_(1, e, True)
            row["repeat"] = rep / tot
            row["per_token"] = seen.sum(1).float().mean().item()
            row["per_window"] = float(np.mean([
                len(set(p[:, w].reshape(-1).tolist())) for w in range(WINS)]))
            rt = [topset(torch.bincount(p[r].reshape(-1), minlength=n))
                  for r in range(R)]
            row["round_overlap16"] = float(np.mean(
                [len(x & y) / ktop(n)
                 for x, y in itertools.combinations(rt, 2)]))
            row["cover90"] = cover90(c[0])
            tops[d] = topset(c[0])
        else:
            row["per_token"] = float(R * k)            # rounds use own banks
            row["per_window"] = float(np.mean([
                sum(len(set(p[r, w].reshape(-1).tolist())) for r in range(R))
                for w in range(WINS)]))
            row["cover90"] = float(np.mean([cover90(x) for x in c]))
            tops[d] = [topset(x) for x in c]
        # restriction: keep the domain's top-M calibration experts per bank
        cc = counts(m, pc)
        for j in range(len(cc)):
            calc[j] += cc[j]
        texts[d] = ids
        row["restrict"] = restrict(m, cc, ids, base_test)
        res["domains"][d] = row
        rs = " ".join(f"{M}:{v:+.3f}" for M, v in row["restrict"].items())
        print(f"{d:<15} loss {base_test:.3f}  "
              + (f"repeat {row['repeat']:.2f}  " if m.share else "")
              + f"per token {row['per_token']:.1f}  per window "
              f"{row['per_window']:.1f}  cover90 {row['cover90']:.1f}  "
              + (f"round top16 overlap {row['round_overlap16']:.2f}  "
                 if m.share else "") + f"restrict {rs}", flush=True)
    # one common set from all domains' calibration picks, every domain
    for d in DOMAINS:
        row = res["domains"][d]
        row["pooled"] = restrict(m, calc, texts[d], row["loss_test"])
        print(f"{d:<15} pooled restrict " + " ".join(
            f"{M}:{v:+.3f}" for M, v in row["pooled"].items()), flush=True)
    pairs = list(itertools.combinations(DOMAINS, 2))
    if m.share:
        ov = [len(tops[x] & tops[y]) / ktop(n) for x, y in pairs]
        chance = ktop(n) / n
    else:
        ov = [np.mean([len(u & v) / len(u) for u, v in zip(tops[x], tops[y])])
              for x, y in pairs]
        chance = ktop(m.banks[0].n) / m.banks[0].n
    res["domain_overlap16"] = float(np.mean(ov))
    res["dead"] = [int((x < 0.001 * x.sum()).sum()) for x in allc]
    print(f"domain top-16 overlap {res['domain_overlap16']:.2f} (chance "
          f"{chance:.2f}); dead experts per bank {res['dead']}")
    for key, name in (("restrict", "restriction"), ("pooled", "pooled set")):
        med = {M: float(np.median([r[key][M]
                                   for r in res["domains"].values()]))
               for M in (16, 32, 64)}
        within = {M: sum(r[key][M] <= 0.05
                         for r in res["domains"].values())
                  for M in (16, 32, 64)}
        res[f"{key}_median"], res[f"{key}_within_0.05"] = med, within
        print(f"{name} median " + "  ".join(
            f"top {M}: {v:+.3f} ({within[M]}/{len(DOMAINS)} within +0.05)"
            for M, v in med.items()))
    out = a.out or ("results/loop_d1/usage_"
                    + os.path.basename(a.ckpt).replace(".pt", ".json"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
