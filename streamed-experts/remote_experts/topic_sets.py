"""Picker by topic (2026-10-21): do documents on the
same topic need the same expert pieces? CPU only, from the routing log of
the QWEN_WS run's last eval (no model).

The "free" config logs the 16 pieces every token picks with no working set
(64 held-out documents x 1024 tokens x 40 layers). Held-out order (
qwen_pieces.held_out): 48 FineWeb, 8 FineMath, 4 code, 4 Wikipedia.

For each document and layer, a set of S pieces (S = 64, the per-layer
working set) is built from different evidence, and scored by coverage: the
share of the document's later picks (tokens 256..1023, 16 per token) that
fall inside the set. Sets:

  own_prompt   the S pieces its own first 256 tokens pick most (close to
               what the per-conversation picker sees)
  own_all      the S pieces the whole document picks most (best possible
               set of this size, counted on the scored tokens themselves)
  same_source  another document of the same source: its own_prompt set
               (mean over those documents)
  other_source a document of another source: its own_prompt set (mean)
  source_bank  the S pieces the OTHER documents of the same source pick
               most, pooled (a per-topic set built in advance)
  global_bank  the S pieces all OTHER documents pick most (one set for
               everything)
  nearest      the own_prompt set of the other document whose own_prompt
               set overlaps this one's most (Jaccard): reusing a cached
               similar conversation, chosen from the prompt alone
  best_other   the best single other document's own_prompt set, chosen
               by the coverage itself (an upper bound for reuse)

    nice -n 10 env OMP_NUM_THREADS=2 .venv/bin/python \\
remote_experts/topic_sets.py results/remote_experts/qwen_ws/qwen_ws_s0.pt
"""
import sys

import torch

SOURCES = [("fineweb", 48), ("finemath", 8), ("code", 4), ("wiki", 4)]
S = 64                  # pieces per layer in the working set
PROMPT = 256            # tokens the picker reads


def counts(p, n_ids):
    """(T, 16) picks -> (n_ids,) how many times each piece is picked."""
    v = p.reshape(-1).long()
    return torch.bincount(v[v >= 0], minlength=n_ids).float()


def top_set(c, k=S):
    m = torch.zeros_like(c, dtype=torch.bool)
    m[c.topk(k).indices] = True
    return m & (c > 0)


def coverage(later, m):
    """Share of the later picks inside set m."""
    return float((later * m).sum() / later.sum().clamp_min(1))


def main():
    path = sys.argv[1]
    r = torch.load(path, mmap=True, weights_only=False, map_location="cpu")
    ev = r["evals"][max(r["evals"], key=int)]["configs"]
    picks = ev["free"]["log"]["picks"]
    src = torch.cat([torch.full((n,), i) for i, (_, n) in enumerate(SOURCES)])
    nd = len(src)
    layers = sorted(picks, key=int)
    names = ["own_prompt", "own_all", "same_source", "other_source",
             "source_bank", "global_bank", "nearest", "best_other"]
    res = {k: torch.zeros(len(layers), nd) for k in names}
    jac_same, jac_other, same_near = [], [], []
    for li_i, li in enumerate(layers):
        p = picks[li].view(nd, -1, picks[li].shape[-1])
        n_ids = int(p.max()) + 1
        c_pr = torch.stack([counts(p[d, :PROMPT], n_ids) for d in range(nd)])
        c_all = torch.stack([counts(p[d], n_ids) for d in range(nd)])
        later = torch.stack([counts(p[d, PROMPT:], n_ids)
                             for d in range(nd)])
        sets = torch.stack([top_set(c) for c in c_pr])       # own_prompt
        inter = sets.float() @ sets.float().T
        size = sets.sum(1).float()
        jac = inter / (size[:, None] + size[None] - inter).clamp_min(1)
        eye = torch.eye(nd, dtype=torch.bool)
        near = jac.masked_fill(eye, -1).argmax(1)
        cov_all = (later @ sets.float().T) / later.sum(1, keepdim=True)
        for d in range(nd):
            res["nearest"][li_i, d] = float(cov_all[d, near[d]])
            res["best_other"][li_i, d] = float(
                cov_all[d].masked_fill(eye[d], -1).max())
            same = (src == src[d]) & (torch.arange(nd) != d)
            other = src != src[d]
            res["own_prompt"][li_i, d] = coverage(later[d], sets[d])
            res["own_all"][li_i, d] = coverage(later[d], top_set(c_all[d]))
            res["same_source"][li_i, d] = sum(
                coverage(later[d], sets[e]) for e in same.nonzero()[:, 0]
            ) / int(same.sum())
            res["other_source"][li_i, d] = sum(
                coverage(later[d], sets[e]) for e in other.nonzero()[:, 0]
            ) / int(other.sum())
            res["source_bank"][li_i, d] = coverage(
                later[d], top_set(c_all[same].sum(0)))
            res["global_bank"][li_i, d] = coverage(
                later[d], top_set(c_all[torch.arange(nd) != d].sum(0)))
        same_m = (src[:, None] == src[None]) & ~eye
        jac_same.append(float(jac[same_m].mean()))
        jac_other.append(float(jac[src[:, None] != src[None]].mean()))
        same_near += (src[near] == src).tolist()
    print(f"routing log: {path}, config 'free', {nd} documents, "
          f"{len(layers)} layers, set size {S}, prompt {PROMPT} tokens; "
          f"coverage = share of picks at tokens {PROMPT}..end inside the "
          "set\n")
    head = "set           " + "  ".join(f"{n:>8}" for n, _ in SOURCES)
    print(head + "       all")
    for k in names:
        v = res[k].mean(0)                                  # per document
        per = [float(v[src == i].mean()) for i in range(len(SOURCES))]
        print(f"{k:<13} " + "  ".join(f"{x:8.3f}" for x in per)
              + f"  {float(v.mean()):8.3f}")
    print("\nby depth (all documents)")
    q = len(layers) // 4
    for a in range(0, len(layers), q):
        sl = slice(a, a + q)
        print(f"layers {a:2d}-{a + q - 1:2d}  " + ", ".join(
            f"{k} {float(res[k][sl].mean()):.3f}" for k in names))
    print(f"\nnearest by prompt set is from the same source for "
          f"{sum(same_near) / len(same_near):.0%} of documents x layers")
    print(f"prompt sets, Jaccard overlap: same source "
          f"{sum(jac_same) / len(jac_same):.3f}, different source "
          f"{sum(jac_other) / len(jac_other):.3f}")
    torch.save({"coverage": res, "jac_same": jac_same,
                "jac_other": jac_other, "sources": SOURCES},
               path.replace(".pt", "_topic_sets.pt"))


if __name__ == "__main__":
    main()
