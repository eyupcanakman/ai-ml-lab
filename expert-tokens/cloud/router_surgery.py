"""Repair the router of a chain checkpoint (2026-12-14):
 1. head 3 (or any head with gate scale < 1): fresh random q columns, gate
    scale/offset = mean of the healthy heads, Adam m/v of those entries zeroed;
 2. key rows that sit in the bunch (a twin above cosine 0.99) AND got few
    updates in the last interval (count diff between two checkpoints): new
    random direction with the same norm, Adam m/v zeroed. Rows still being
    picked keep their direction. Experts keep their weights.
usage: python router_surgery.py IN.part OUT.part OLD_COUNT.npy"""
import sys, numpy as np, torch
src, dst, oldc = sys.argv[1:4]
MODE = sys.argv[4] if len(sys.argv) > 4 else "lowuse"
torch.set_num_threads(8)
st = torch.load(src, map_location="cpu", weights_only=False)
P, Mo, V = st["p"], st["m"], st["v"]
print("step", st["step"])
g = torch.Generator().manual_seed(20261214)
gs, gb, q = P["gs"][0], P["gb"][0], P["q"][0]
H = gs.numel(); dk = q.shape[1] // H
bad = [h for h in range(H) if gs[h] < 1.0]
good = [h for h in range(H) if h not in bad]
print("gate scale", gs.tolist(), "offset", gb.tolist(), "-> reset heads", bad)
for h in bad:
    cols = slice(h * dk, (h + 1) * dk)
    q[:, cols] = torch.randn(q.shape[0], dk, generator=g) * q.shape[0] ** -0.5
    gs[h] = gs[good].mean(); gb[h] = gb[good].mean()
    for n, ix in (("q", (slice(None), cols)), ("gs", h), ("gb", h)):
        Mo[n][0][ix] = 0; V[n][0][ix] = 0
print("new gate scale", [round(x, 3) for x in gs.tolist()], "offset", [round(x, 3) for x in gb.tolist()])
cnt = st["sparse"]["xb"][0].float().numpy()
old = np.load(oldc).astype(np.float64)
C1, C2 = P["ka"].shape[1], P["kb"].shape[1]
d = (cnt - old).reshape(C1, C2)
for name, use in (("ka", d.sum(1)), ("kb", d.sum(0))):
    k = P[name][0]
    u = k / k.norm(dim=1, keepdim=True)
    cs = u @ u.T; cs.fill_diagonal_(-1)
    twin = (cs.max(1).values > 0.99).numpy()
    med_free = np.median(use[~twin]) if (~twin).any() else np.median(use)
    if MODE == "all":
        # bunches = connected groups of rows linked by cosine > 0.99; keep the
        # most-used row of each bunch, re-spread the rest
        par = list(range(len(twin)))
        def f(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        ii, jj = np.nonzero(np.triu((cs > 0.99).numpy(), 1))
        for i, j in zip(ii, jj):
            par[f(i)] = f(j)
        root = np.array([f(i) for i in range(len(twin))])
        sel = twin.copy()
        for r_ in np.unique(root[twin]):
            mem = np.nonzero(root == r_)[0]
            sel[mem[np.argmax(use[mem])]] = False
        low = sel
        print(f"{name}: bunches {len(np.unique(root[twin]))}, largest {np.bincount(root[twin]).max()}")
    else:
        low = use < 0.1 * med_free
        sel = twin & low
    idx = torch.from_numpy(np.nonzero(sel)[0])
    nrm = k[idx].norm(dim=1, keepdim=True)
    r = torch.randn(len(idx), k.shape[1], generator=g)
    k[idx] = r / r.norm(dim=1, keepdim=True) * nrm
    Mo[name][0][idx] = 0; V[name][0][idx] = 0
    u2 = k / k.norm(dim=1, keepdim=True); cs2 = u2 @ u2.T; cs2.fill_diagonal_(-1)
    print(f"{name}: twins {twin.sum()}, of them low recent use {sel.sum()} (recent updates: "
          f"median unbunched row {med_free:.0f}, bunched-kept rows median "
          f"{np.median(use[twin & ~low]) if (twin & ~low).any() else 0:.0f}) -> re-spread {len(idx)}; "
          f"rows with a twin >0.99 after: {(cs2.max(1).values > 0.99).sum().item()}")
torch.save(st, dst)
print("saved", dst)
