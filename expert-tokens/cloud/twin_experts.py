"""Do the experts behind twin key rows compute the same thing? (2026-12-15)
usage: python twin_experts.py CKPT.part OUT.json
For key-row pairs (a, a') in table A: compare expert (a, b) with (a', b) for
64 sampled B rows (and the same for table B pairs with a shared A row).
Pair classes: twins (row cosine > 0.99), near (0.90-0.95), random.
Reports the median cosine of the full 384-number expert rows, the median
ratio of their sizes, and the median update counts of the two experts."""
import json, sys, numpy as np, torch

src, dst = sys.argv[1:3]
st = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
P = st["p"]
xb = P["xb"][0]
cnt = st["sparse"]["xb"][0]
C = 2048
rng = np.random.default_rng(1)
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
out = {"xb_shape": list(P["xb"].shape)}


def rows(ids):
    ids = torch.as_tensor(np.sort(ids))
    return ids.numpy(), xb[ids].float().numpy().astype(np.float64)


for name in ("ka", "kb"):
    u = unit(P[name][0].float().numpy().astype(np.float64))
    cs = u @ u.T
    np.fill_diagonal(cs, -2)
    iu = np.triu_indices(C, 1)
    vals = cs[iu]
    res = {}
    for cls, lo, hi in (("twins", 0.99, 1.01), ("near_0.90-0.95", 0.90, 0.95), ("random", -1.01, 1.01)):
        sel = np.nonzero((vals > lo) & (vals <= hi))[0]
        sel = rng.choice(sel, min(300, len(sel)), replace=False)
        pa, pb = iu[0][sel], iu[1][sel]
        other = rng.integers(0, C, (len(sel), 64))
        if name == "ka":
            e1 = (pa[:, None] * C + other).ravel()
            e2 = (pb[:, None] * C + other).ravel()
        else:
            e1 = (other * C + pa[:, None]).ravel()
            e2 = (other * C + pb[:, None]).ravel()
        x1 = xb[torch.as_tensor(e1)].float().numpy().astype(np.float64)
        x2 = xb[torch.as_tensor(e2)].float().numpy().astype(np.float64)
        n1, n2 = np.linalg.norm(x1, axis=1), np.linalg.norm(x2, axis=1)
        cosx = (x1 * x2).sum(1) / (n1 * n2).clip(1e-30)
        c1 = cnt[torch.as_tensor(e1)].float().numpy()
        c2 = cnt[torch.as_tensor(e2)].float().numpy()
        res[cls] = {"pairs": int(len(sel)), "experts_compared": int(len(e1)),
                    "expert_cos_median": round(float(np.median(cosx)), 4),
                    "expert_cos_q90": round(float(np.quantile(cosx, 0.9)), 4),
                    "size_ratio_median(small/large)": round(float(np.median(np.minimum(n1, n2) / np.maximum(n1, n2))), 3),
                    "updates_median_each": [float(np.median(np.maximum(c1, c2))), float(np.median(np.minimum(c1, c2)))]}
    out[name] = res
json.dump(out, open(dst, "w"), indent=1)
print(json.dumps(out, indent=1))
