"""Key-row bunching analysis (2026-12-15), static, from one checkpoint.
usage: python key_bunch.py CKPT.part OUT.json [PACK_DIR_FOR_COMPARISON]
Reads ka, kb, q, gs, gb, their Adam m/v, and the per-expert update counts.
Prints and saves:
  bunches     connected groups of key rows with cosine > 0.99 (sizes, count)
  maxcos      each row's nearest-row cosine, quantiles, vs random 8-dim rows
  centroid    the largest bunch's mean direction vs each router head-half's
              dominant output direction (top right-singular vector of q)
  usage       update counts summed per key row, bunched vs free rows
  adam        |m| per row, and whether the current step (-m/sqrt(v)) points
              into the bunch (tangent part, cosine with centroid - row)
  pairs       share of experts whose A row AND B row are both bunched
  compare     largest-bunch direction now vs in the comparison pack
"""
import json, sys, re, numpy as np, torch

src, dst = sys.argv[1:3]
cmp_dir = sys.argv[3] if len(sys.argv) > 3 else None
torch.set_num_threads(8)
st = torch.load(src, map_location="cpu", weights_only=False, mmap=True)
P, Mo, V = st["p"], st["m"], st["v"]
step = int(st["step"])
g = lambda d, n: d[n][0].float().numpy().astype(np.float64)
ka, kb, q = g(P, "ka"), g(P, "kb"), g(P, "q")
gs = g(P, "gs")
H = gs.size
dk = q.shape[1] // H
cnt = st["sparse"]["xb"][0].float().numpy().astype(np.float64)
C1, C2 = ka.shape[0], kb.shape[0]
cnt = cnt.reshape(C1, C2)
out = {"step": step}


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-30)


def bunches(u, thr=0.99):
    cs = u @ u.T
    np.fill_diagonal(cs, -1)
    n = len(u)
    par = np.arange(n)

    def f(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    ii, jj = np.nonzero(np.triu(cs > thr, 1))
    for i, j in zip(ii, jj):
        a, b = f(i), f(j)
        if a != b:
            par[a] = b
    root = np.array([f(i) for i in range(n)])
    return cs, root


rng = np.random.default_rng(0)
rnd = unit(rng.standard_normal((2048, 8)))
cr = rnd @ rnd.T
np.fill_diagonal(cr, -1)
rand_q = np.quantile(cr.max(1), [0.5, 0.9, 0.99]).round(3).tolist()

# router head-half dominant output directions (8-dim)
qdir = {}
for h in range(H):
    for s, half in ((0, "A"), (1, "B")):
        blk = q[:, h * dk + s * dk // 2: h * dk + (s + 1) * dk // 2]
        _, S, Vt = np.linalg.svd(blk, full_matrices=False)
        qdir[(h, half)] = (Vt[0], (S[0] ** 2 / (S ** 2).sum()))

tables = {}
for name, k, use, half in (("ka", ka, cnt.sum(1), "A"), ("kb", kb, cnt.sum(0), "B")):
    u = unit(k)
    cs, root = bunches(u)
    mx = cs.max(1)
    twin = mx > 0.99
    sizes = np.bincount(root)
    groups = np.nonzero(sizes > 1)[0]
    gsz = np.sort(sizes[groups])[::-1]
    r = {"twins_0.99": int(twin.sum()), "bunches": int(len(groups)),
         "largest_sizes": gsz[:10].tolist(),
         "size_hist_2_3-4_5-8_9-16_17+": [int(((gsz >= a) & (gsz <= b)).sum())
                                          for a, b in ((2, 2), (3, 4), (5, 8), (9, 16), (17, 10**9))],
         "maxcos_q50_q90_q99": np.quantile(mx, [0.5, 0.9, 0.99]).round(3).tolist(),
         "random_rows_maxcos_q50_q90_q99": rand_q,
         "rows_maxcos_above": {t: int((mx > t).sum()) for t in (0.9, 0.95, 0.98, 0.99, 0.999)},
         "mean_pair_cos": round(float((cs.sum() + len(u)) / (len(u) * (len(u) - 1))), 3)}
    big = groups[np.argsort(sizes[groups])[::-1]]
    cents = []
    for b in big[:5]:
        mem = np.nonzero(root == b)[0]
        c = unit(u[mem].mean(0))
        cents.append(c)
        cos_heads = {f"h{h}": round(float(c @ qdir[(h, half)][0]), 3) for h in range(H)}
        r.setdefault("top_bunches", []).append(
            {"size": int(len(mem)), "spread_min_cos_to_centroid": round(float((u[mem] @ c).min()), 4),
             "cos_with_router_top_dir_per_head(sign arbitrary)": cos_heads,
             "rows_within_0.9_of_centroid": int((u @ c > 0.9).sum())})
    # overall mean direction of the table
    md = u.mean(0)
    r["table_mean_dir_norm"] = round(float(np.linalg.norm(md)), 3)
    r["table_mean_dir_cos_router_top_dir"] = {f"h{h}": round(float(unit(md) @ qdir[(h, half)][0]), 3) for h in range(H)}
    # usage
    r["updates_per_row_median_bunched_vs_free"] = [float(np.median(use[twin])) if twin.any() else None,
                                                    float(np.median(use[~twin]))]
    # adam
    m, v = g(Mo, name), g(V, name)
    stepv = -m / (np.sqrt(v) + 1e-8)
    mn = np.linalg.norm(m, axis=1)
    r["adam_m_norm_median_bunched_vs_free"] = [float(np.median(mn[twin])) if twin.any() else None,
                                               float(np.median(mn[~twin]))]
    if len(cents):
        c0 = cents[0]
        near = (u @ c0 > 0.8) & (u @ c0 < 0.99)
        tan = stepv - (stepv * u).sum(1, keepdims=True) * u
        to_c = c0[None] - (u @ c0)[:, None] * u
        cosv = (unit(tan) * unit(to_c)).sum(1)
        r["step_toward_largest_bunch_cos_median"] = {
            "rows_near_not_in(0.8-0.99)": round(float(np.median(cosv[near])), 3) if near.any() else None,
            "n_near": int(near.sum()),
            "rows_far(<0.5)": round(float(np.median(cosv[u @ c0 < 0.5])), 3)}
    r["_twin"] = twin
    r["_cent"] = cents[0] if cents else None
    tables[name] = r

ta, tb = tables["ka"]["_twin"], tables["kb"]["_twin"]
out["pairs"] = {"experts_A_bunched": float(ta.mean()), "experts_B_bunched": float(tb.mean()),
                "experts_both_bunched": float(ta.mean() * tb.mean()),
                "update_share_to_experts_with_A_bunched": float(cnt[ta].sum() / cnt.sum()),
                "update_share_both_bunched": float(cnt[np.ix_(ta, tb)].sum() / cnt.sum())}
out["router_top_energy"] = {f"h{h}{half}": round(float(e), 3) for (h, half), (_, e) in qdir.items()}
out["gate_scale"] = gs.round(3).tolist()

if cmp_dir:
    txt = open(f"{cmp_dir}/device_weights.txt").read()
    for name in ("ka", "kb"):
        sec = txt.split(f"## {name} shape")[1].split("\n## ")[0]
        rows = [list(map(float, re.findall(r"[-+0-9.e]+", l.split(":", 1)[1])))
                for l in sec.splitlines() if l.startswith("row ")]
        uo = unit(np.array(rows))
        cso, rooto = bunches(uo)
        szo = np.bincount(rooto)
        bo = np.argmax(szo)
        co = unit(uo[rooto == bo].mean(0))
        c = tables[name]["_cent"]
        out.setdefault("compare", {})[name] = {
            "old_twins": int((cso.max(1) > 0.99).sum()), "old_largest": int(szo.max()),
            "cos_largest_bunch_dir_old_vs_now": round(float(co @ c), 3) if c is not None else None,
            "rows_now_within_0.95_of_old_dir": int((unit(ka if name == "ka" else kb) @ co > 0.95).sum())}

for r in tables.values():
    r.pop("_twin")
    r.pop("_cent")
out["tables"] = tables
json.dump(out, open(dst, "w"), indent=1)
print(json.dumps(out, indent=1))
