"""How much of real text a cache of token-routed experts covers.
Token-id routing: each token id is mapped to 4 of the E experts per block
(fixed table, no learned router). Cache = the most-used experts, a fraction c
of all experts. Hit rate = share of expert uses that land in the cache."""
import numpy as np
# REPO_DIR is a placeholder. Point it at a folder with your own token file.
v = np.load("REPO_DIR/corpus6_data/tok32000_val.npy", mmap_mode="r")
n = min(len(v), 50_000_000)
f = np.bincount(np.asarray(v[:n], dtype=np.int64), minlength=32000).astype(np.float64)
f /= f.sum()
print(f"{n:,} val tokens; top 100 ids cover {np.sort(f)[::-1][:100].sum():.1%}, top 1000 {np.sort(f)[::-1][:1000].sum():.1%}")
rng = np.random.default_rng(0)
K = 4
for E, label in ((400, "10B model: 400 experts/block"), (4000, "100B model: 4000 experts/block")):
    for c in (0.06, 0.12, 0.30, 0.60):
        # random table: each id -> K distinct experts
        hits = []
        for _ in range(4):                               # 4 blocks, independent tables
            tab = np.argsort(rng.random((32000, E)), axis=1)[:, :K] if E <= 400 else rng.integers(0, E, (32000, K))
            use = np.bincount(tab.ravel(), weights=np.repeat(f, K), minlength=E) / K
            hits.append(np.sort(use)[::-1][:int(c * E)].sum())
        # frequency-grouped table: frequent ids share the same experts
        order = np.argsort(-f)
        fs = np.repeat(f[order], K) / K                   # uses in id-frequency order
        grp = np.arange(32000 * K) * E // (32000 * K)     # contiguous blocks of ids -> experts
        use_g = np.bincount(grp, weights=fs, minlength=E)
        hit_g = np.sort(use_g)[::-1][:int(c * E)].sum()
        print(f"{label}, cache {c:>4.0%}: random table hit {np.mean(hits):.1%}, frequency-grouped hit {hit_g:.1%}")
