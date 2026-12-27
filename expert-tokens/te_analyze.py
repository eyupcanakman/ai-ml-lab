"""Checkpoint analysis for chained-pass models (2026-12-14) -> one JSON per
checkpoint. CPU only (the GPU belongs to the trainer).

From the checkpoint's .part file (fp32 weights + Adam m/v + per-expert
update counts):
  usage     per-expert update counts: how many experts were ever trained,
            how unequal the use is, per key-table row; with --prev, the
            experts trained since the previous checkpoint
  optimizer Adam m and v per bank row by usage bin (bias-corrected step
            size the row would take if picked now), and per device tensor
  weights   bank row norms (gate/up/down blocks) by usage, near-duplicate
            experts (cosine), effective rank of the bank; device tensors:
            norm, top singular value, effective rank; per attention head
            the A*B^T score matrix and C*O output matrix; router and key
            tables; embedding norm vs token frequency
  drift     with --prev: per-row change since the previous checkpoint by how
            often the row was trained in between (rows not trained must not
            change: checked)
From a forward pass on the first --windows validation windows (all tokens
run pmax passes):
  passes    bits per byte after each pass, mean loss per pass for frequent /
            middle / rare target tokens, state update size per pass
  attention per trunk layer and per pass, per head: entropy, mean distance,
            weight on itself / previous token / first position / document
            separators / last 8 tokens
  routing   per pass: distinct experts, repeat share, head overlap, gate
            values, how token-specific the experts are; per expert: how
            spread its picks are over the passes

  python te_analyze.py --ckpt X.pt.part --cfg X.pt --data /content/fw \
      --tag design4m --out analysis/ [--prev Y.pt.part]
  python te_analyze.py --watch X.pt.part --cfg X.pt ... (re-run on each save)
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F_

import te_chain as T
from te_model import ce
from te_chain_eval import windows

BINS = [1, 4, 16, 64, 256, 1024, 4096, 1 << 40]
CH = 1 << 18                     # rows per chunk for bank-wide statistics


def r(x, n=5):
    if isinstance(x, (list, tuple)):
        return [r(v, n) for v in x]
    if isinstance(x, dict):
        return {k: r(v, n) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.{n}g}") if math.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def qs(a, q=(0, .01, .1, .25, .5, .75, .9, .99, 1)):
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return None
    return dict(zip([f"q{int(v * 100)}" for v in q], np.quantile(a, q).tolist()))


def gini(a):
    a = np.sort(np.asarray(a, dtype=np.float64))
    if a.sum() == 0:
        return 0.0
    n = a.size
    return float((2 * np.arange(1, n + 1) - n - 1).dot(a) / (n * a.sum()))


def svals(w):
    return torch.linalg.svdvals(w.double()).numpy()


def spec(w):
    s = svals(w)
    s2 = s ** 2
    return {"rms": float(w.pow(2).mean().sqrt()), "sv_max": float(s[0]),
            # participation ratio: how many directions carry the energy
            "eff_rank": float(s2.sum() ** 2 / (s2 ** 2).sum()),
            "stable_rank": float(s2.sum() / s2[0]), "dims": list(w.shape)}


def bin_of(cnt):
    return np.digitize(cnt, BINS) - 1        # -1 = never trained


def load_cfg(path):
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    return T.Cfg(**ck["cfg"])


# ------------------------------------------------------------ checkpoint

def usage(c, cnt, prev_cnt):
    E = cnt.numel()
    a = cnt.numpy().astype(np.float64)
    used = a > 0
    srt = np.sort(a)[::-1]
    tot = a.sum()
    rows, cols = a.reshape(c.C1, c.C2).sum(1), a.reshape(c.C1, c.C2).sum(0)
    out = {
        "experts": E, "ever_trained": int(used.sum()),
        "ever_trained_share": float(used.mean()), "updates_total": tot,
        "updates_per_trained_expert": qs(a[used]),
        "gini_all": gini(a),
        "top1pct_share": float(srt[:max(1, E // 100)].sum() / tot),
        "top10pct_share": float(srt[:max(1, E // 10)].sum() / tot),
        "hist_log2": np.bincount(np.floor(np.log2(a[used])).astype(int)).tolist(),
        "key_A_rows": {"dead": int((rows == 0).sum()), "gini": gini(rows),
                       "share": qs(rows / tot)},
        "key_B_rows": {"dead": int((cols == 0).sum()), "gini": gini(cols),
                       "share": qs(cols / tot)},
    }
    if prev_cnt is not None:
        d = a - prev_cnt.numpy()
        act = d > 0
        out["since_prev"] = {
            "updates": d.sum(), "experts_trained": int(act.sum()),
            "experts_trained_share": float(act.mean()),
            "first_time": int((act & (prev_cnt.numpy() == 0)).sum()),
            "gini": gini(d), "per_trained_expert": qs(d[act]),
            "negative_count_check": int((d < 0).sum())}
    return out


def rowstats(w, m, v, cnt):
    """Per bank row: weight rms, |m|, sqrt(v), bias-corrected step size."""
    E = w.shape[0]
    out = {k: torch.empty(E) for k in ("w", "m", "sv", "step", "g", "u", "d")}
    d3 = w.shape[1] // 3
    for s in range(0, E, CH):
        wc, mc, vc = w[s:s + CH], m[s:s + CH], v[s:s + CH]
        cc = cnt[s:s + CH].clamp(min=1)[:, None]
        out["w"][s:s + CH] = wc.pow(2).mean(1).sqrt()
        out["g"][s:s + CH] = wc[:, :d3].norm(dim=1)
        out["u"][s:s + CH] = wc[:, d3:2 * d3].norm(dim=1)
        out["d"][s:s + CH] = wc[:, 2 * d3:].norm(dim=1)
        out["m"][s:s + CH] = mc.pow(2).mean(1).sqrt()
        out["sv"][s:s + CH] = vc.sqrt().mean(1)
        mh = mc / (1 - 0.9 ** cc)
        vh = vc / (1 - 0.95 ** cc)
        out["step"][s:s + CH] = (mh / (vh.sqrt() + 1e-8)).pow(2).mean(1).sqrt()
    return out


def bank_opt_and_weights(st_rows, cnt):
    b = bin_of(cnt.numpy())
    res = {}
    for i in range(-1, len(BINS) - 1):
        sel = b == i
        name = "never" if i < 0 else f"{BINS[i]}-{BINS[i + 1] - 1}"
        if i == len(BINS) - 2:
            name = f">={BINS[i]}"
        if not sel.any():
            continue
        res[name] = {"experts": int(sel.sum())} | {
            k: float(np.median(st_rows[k].numpy()[sel]))
            for k in ("w", "g", "u", "d", "m", "sv", "step")}
    return res


def bank_geometry(w, cnt, n=8192, seed=0):
    g = torch.Generator().manual_seed(seed)
    used = (cnt > 0).nonzero().squeeze(1)
    top = cnt.topk(min(n, used.numel())).indices
    rnd = used[torch.randperm(used.numel(), generator=g)[:n]]
    out = {}
    for name, idx in (("most_used", top), ("random_trained", rnd)):
        x = w[idx].double()
        xn = x / x.norm(dim=1, keepdim=True).clamp(min=1e-12)
        cs = xn @ xn.T
        cs.fill_diagonal_(-2)
        mx = cs.max(1).values
        cs.fill_diagonal_(0)
        s = torch.linalg.svdvals(x - x.mean(0)).numpy()
        s2 = s ** 2
        out[name] = {
            "max_cos_to_other": qs(mx.numpy()),
            "near_duplicates_cos_gt_0.9": int((mx > 0.9).sum()),
            "mean_abs_cos": float(cs.abs().sum() / (len(idx) * (len(idx) - 1))),
            "eff_rank_centered": float(s2.sum() ** 2 / (s2 ** 2).sum()),
            "var_top10_share": float(s2[:10].sum() / s2.sum()),
            "var_top64_share": float(s2[:64].sum() / s2.sum())}
    return out


def device_tensors(c, P, Mo, Vo, step, lr):
    out = {}
    for n, t in P.items():
        if n == "xb" or t[0].dim() < 1:
            continue
        w = t[0].float()
        e = {"rms": float(w.pow(2).mean().sqrt())}
        if w.dim() == 2:
            e = spec(w)
        if n in Mo:
            bc1, bc2 = 1 - 0.9 ** max(step, 1), 1 - 0.95 ** max(step, 1)
            mh, vh = Mo[n][0].float() / bc1, Vo[n][0].float() / bc2
            st = (mh / (vh.sqrt() + 1e-8)).pow(2).mean().sqrt()
            e |= {"m_rms": float(Mo[n][0].float().pow(2).mean().sqrt()),
                  "sqrt_v_mean": float(Vo[n][0].float().sqrt().mean()),
                  "step_rms": float(st),
                  "update_to_weight": float(lr * st / max(e["rms"], 1e-12))}
        if w.numel() <= 16:
            e["values"] = w.flatten().tolist()
        out[n] = e
    # per attention head: score matrix A_h B_h^T and output matrix C_h O_h
    H, hd = c.heads, c.hd
    heads = {}
    for i in range(c.layers):
        A, B, C, O = (P[f"{k}{i}"][0].double() for k in "ABCO")
        for h in range(H):
            cl = slice(h * hd, (h + 1) * hd)
            sc, ov = svals(A[:, cl] @ B[:, cl].T), svals(C[:, cl] @ O[cl, :])
            heads[f"layer{i}_head{h}"] = {
                "score_sv": sc[:hd].tolist(),
                "score_eff_rank": float((sc ** 2).sum() ** 2 / (sc ** 4).sum()),
                "out_sv_max": float(ov[0]),
                "out_eff_rank": float((ov ** 2).sum() ** 2 / (ov ** 4).sum())}
    out["_attention_heads"] = heads
    # key tables: unit-rms rows; spread of directions
    for n in ("ka", "kb"):
        k = P[n][0].double()
        kn = k / k.norm(dim=1, keepdim=True)
        cs = kn @ kn.T
        cs.fill_diagonal_(-2)
        out[n] |= {"row_norm": qs(k.norm(dim=1).numpy()),
                   "max_cos_to_other": qs(cs.max(1).values.numpy())}
    return out


def drift(w, pw, cnt, pcnt, P, PP):
    d = (cnt - pcnt).numpy()
    rel = torch.empty(w.shape[0])
    for s in range(0, w.shape[0], CH):
        rel[s:s + CH] = (w[s:s + CH] - pw[s:s + CH]).norm(dim=1) / \
            pw[s:s + CH].norm(dim=1).clamp(min=1e-12)
    rel = rel.numpy()
    out = {"untrained_rows_max_change": float(rel[d == 0].max()) if (d == 0).any() else 0.0}
    edges = [0, 1, 4, 16, 64, 256, 1 << 40]
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (d >= a) & (d < b) if a else d == 0
        if sel.any():
            out[f"trained_{a}-{b - 1}" if a else "trained_0"] = {
                "experts": int(sel.sum()), "rel_change": qs(rel[sel])}
    out["device_rel_change"] = {
        n: float((P[n][0].float() - PP[n][0].float()).norm()
                 / PP[n][0].float().norm().clamp(min=1e-12))
        for n in P if n != "xb" and n in PP}
    return out


# ------------------------------------------------------------ forward

class _Attn:
    """Stands in for torch.nn.functional inside te_chain: explicit causal
    softmax attention (same output) that records per-head statistics."""

    def __init__(self):
        self.k, self.tok, self.acc = 0, None, {}

    def __getattr__(self, n):
        return getattr(F_, n)

    def scaled_dot_product_attention(self, q, k, v, is_causal=True, **_):
        B, H, L, hd = q.shape
        s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(hd)
        i = torch.arange(L)
        s = s.masked_fill(i[None, :] > i[:, None], float("-inf"))
        p = torch.softmax(s, -1)
        o = (p @ v.float()).to(q.dtype)
        lp = torch.log(p.clamp(min=1e-30))
        dist = (i[:, None] - i[None, :]).clamp(min=0).float()
        sep = (self.tok == 0).float().repeat_interleave(B // self.tok.shape[0], 0)
        late = i >= 16                         # skip the first positions
        band = ((i[:, None] - i[None, :]) < 8) & (i[:, None] >= i[None, :])
        st = {
            "entropy": -(p * lp).sum(-1).mean((0, 2)),
            "entropy_norm": (-(p * lp).sum(-1)[..., 1:]
                             / torch.log(i[1:].float() + 1)).mean((0, 2)),
            "mean_distance": (p * dist).sum(-1).mean((0, 2)),
            "self": p.diagonal(dim1=-2, dim2=-1).mean((0, 2)),
            "previous": p.diagonal(offset=-1, dim1=-2, dim2=-1).mean((0, 2)),
            "first_position": p[:, :, late, 0].mean((0, 2)),
            "separators": (p[:, :, late, :] * sep[:, None, None, :]).sum(-1).mean((0, 2)),
            "last_8": (p * band).sum(-1).mean((0, 2)),
            "max_weight": p.max(-1).values.mean((0, 2))}
        a = self.acc.setdefault(self.k, {kk: torch.zeros(H, dtype=torch.float64)
                                         for kk in st} | {"n": 0})
        for kk, vv in st.items():
            a[kk] += vv.double()
        a["n"] += 1
        self.k += 1
        return o


@torch.no_grad()
def forward_stats(c, p, val, tb, freq_cls, nwin, chunk):
    P_ = c.pmax
    shim = _Attn()
    T.F = shim
    gates = []
    orig_route = T.route

    def route(*a, **k):
        out = orig_route(*a, **k)
        gates.append(out[1].detach())
        return out
    T.route = route
    nb = 0
    loss = torch.zeros(P_, dtype=torch.float64)
    cls_loss = torch.zeros(P_, 3, dtype=torch.float64)
    cls_n = torch.zeros(3, dtype=torch.float64)
    upd = torch.zeros(P_, dtype=torch.float64)
    rep = torch.zeros(P_, dtype=torch.float64)
    gate_q = [[] for _ in range(P_)]
    picks = [[] for _ in range(P_)]
    toks = []
    ntok = 0
    try:
        for x, y, nbytes in windows(val, tb, c.W, nwin, chunk, torch.device("cpu")):
            shim.k = 0
            shim.tok = x
            xm, ym = x[None], y[None]
            hist = []
            yc = freq_cls[y.reshape(-1)]
            cls_n += torch.bincount(yc, minlength=3).double()
            gates.clear()

            def hook(t, s0, s1, ids, act):
                l = ce(T.head(c, p, s1), ym).reshape(-1).double()
                loss[t] += l.sum()
                cls_loss[t].index_add_(0, yc, l)
                upd[t] += (s1 - s0).float().norm(dim=-1).sum()
                fl = ids.reshape(-1, ids.shape[-1])
                if hist:
                    h = torch.cat(hist, -1)
                    rep[t] += (fl[:, :, None] == h[:, None, :]).any(-1).sum()
                hist.append(fl)
                picks[t].append(fl.clone())
                gate_q[t].append(gates[-1].reshape(-1).float())

            T.loop(c, p, xm, P_, hook=hook)
            toks.append(x.reshape(-1))
            ntok += x.numel()
            nb += nbytes
    finally:
        T.F, T.route = F_, orig_route
    toks = torch.cat(toks)
    K = picks[0][0].shape[-1]
    out = {"tokens": ntok,
           "bpb_after_pass": (loss / (math.log(2) * nb)).tolist(),
           "loss_by_target_freq": {
               nm: (cls_loss[:, j] / cls_n[j].clamp(min=1)).tolist()
               for j, nm in enumerate(("frequent", "middle", "rare"))},
           "target_freq_class_share": (cls_n / cls_n.sum()).tolist(),
           "update_norm_per_pass": (upd / ntok).tolist(),
           "repeat_share_per_pass": (rep / (ntok * K)).tolist()}
    labels = [f"trunk_layer{i}" for i in range(c.layers - 1)] + \
        [f"pass{t + 1}" for t in range(P_)]
    out["attention"] = {
        labels[k]: {kk: (vv / a["n"]).tolist() for kk, vv in a.items() if kk != "n"}
        for k, a in sorted(shim.acc.items()) if k < len(labels)}
    # routing
    E, V = c.E, c.V
    rt = {}
    all_e, all_t = [], []
    for t in range(P_):
        ids = torch.cat(picks[t])                       # (N, K)
        g = torch.cat(gate_q[t])
        sets = [set(ids[:, h].unique().tolist()) for h in range(K)]
        jac = [len(sets[a] & sets[b]) / max(1, len(sets[a] | sets[b]))
               for a in range(K) for b in range(a + 1, K)]
        # expert -> token purity: share of an expert's picks that are its
        # most common input token (experts picked >= 8 times this pass)
        e_f = ids.reshape(-1)
        t_f = toks.repeat_interleave(K)
        pe, ce_ = torch.unique(e_f * V + t_f, return_counts=True)
        tot = torch.bincount(e_f, minlength=E)
        mx = torch.zeros(E, dtype=torch.long).scatter_reduce(
            0, pe // V, ce_, "amax")
        ok = tot >= 8
        # token -> expert determinism: for tokens seen >= 8 times, share of
        # their occurrences that pick the token's most common expert (head 0)
        pt, ct = torch.unique(toks * E + ids[:, 0], return_counts=True)
        tt = torch.bincount(toks, minlength=V)
        mt = torch.zeros(V, dtype=torch.long).scatter_reduce(0, pt // E, ct, "amax")
        okt = tt >= 8
        rt[f"pass{t + 1}"] = {
            "distinct_experts": int(e_f.unique().numel()),
            "head_set_jaccard": float(np.mean(jac)) if jac else None,
            "gate": qs(g.numpy(), (0, .1, .5, .9, 1)),
            "expert_token_purity_median": float((mx[ok].float() / tot[ok].float()).median()) if ok.any() else None,
            "token_expert_determinism_median": float((mt[okt].float() / tt[okt].float()).median()) if okt.any() else None}
        all_e.append(e_f)
        all_t.append(torch.full_like(e_f, t))
    all_e, all_t = torch.cat(all_e), torch.cat(all_t)
    pe, cc = torch.unique(all_e * P_ + all_t, return_counts=True)
    tot = torch.bincount(all_e, minlength=E).double()
    pr = cc.double() / tot[pe // P_]
    ent = torch.zeros(E, dtype=torch.float64).index_add_(0, pe // P_, -pr * torch.log2(pr))
    mean_pass = torch.zeros(E, dtype=torch.float64).index_add_(
        0, pe // P_, pr * ((pe % P_).double() + 1))
    ok = tot >= 8
    out["routing"] = rt
    out["expert_pass_spread"] = {
        "experts_picked": int((tot > 0).sum()),
        "experts_picked_ge8": int(ok.sum()),
        "pass_entropy_bits": qs(ent[ok].numpy()),
        "max_entropy_bits": math.log2(P_),
        "mean_pass": qs(mean_pass[ok].numpy())}
    return out


# ------------------------------------------------------------ driver

def analyze(a, c, st, prev, val, tb, freq_cls):
    t0 = time.time()
    P, Mo, Vo = st["p"], st["m"], st["v"]
    step = int(st["step"])
    w, m, v = P["xb"][0], Mo["xb"][0], Vo["xb"][0]
    cnt = st["sparse"]["xb"][0].float()
    res = {"tag": a.tag, "step": step, "tokens": step * a.tokens_per_step,
           "cfg": {"E": c.E, "C1": c.C1, "C2": c.C2, "d": c.d,
                   "pmin": c.pmin, "pmax": c.pmax}}
    res["usage"] = usage(c, cnt, None if prev is None else prev["cnt"])
    rs = rowstats(w, m, v, cnt)
    res["bank_by_usage"] = bank_opt_and_weights(rs, cnt)
    res["bank_geometry"] = bank_geometry(w, cnt)
    res["device"] = device_tensors(c, P, Mo, Vo, step, a.lr)
    emb = P["emb"][0].float()
    fr = torch.from_numpy(np.bincount(val.numpy(), minlength=c.V)).double()
    rk = lambda z: torch.argsort(torch.argsort(z)).double()
    res["embedding_norm_vs_freq_spearman"] = float(
        np.corrcoef(rk(emb.norm(dim=1).double()).numpy(), rk(fr).numpy())[0, 1])
    if prev is not None:
        res["drift"] = drift(w, prev["w"], cnt, prev["cnt"], P, prev["P"])
        res["drift"]["prev_step"] = prev["step"]
    print(f"{a.tag} step {step}: checkpoint part {time.time() - t0:.0f}s", flush=True)
    t1 = time.time()
    res["forward"] = forward_stats(c, {n: t.float() for n, t in P.items()},
                                   val, tb, freq_cls, a.windows, a.chunk)
    print(f"{a.tag} step {step}: forward part {time.time() - t1:.0f}s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    fn = f"{a.out}/analysis_{a.tag}_{step}.json"
    json.dump(r(res), open(fn + ".tmp", "w"), indent=1)
    os.replace(fn + ".tmp", fn)
    print(f"wrote {fn}", flush=True)
    return {"w": w.clone(), "cnt": cnt.clone(), "step": step,
            "P": {n: t.clone() for n, t in P.items() if n != "xb"}}


def load_part(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--watch")
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--prev")
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.015)
    ap.add_argument("--tokens-per-step", type=int, default=524288)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--poll", type=int, default=300)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    c = load_cfg(a.cfg)
    val = torch.from_numpy(np.load(f"{a.data}/tokens_val.npy").astype(np.int64))
    tb = torch.from_numpy(np.load(f"{a.data}/tokbytes_val.npy").astype(np.int64))
    # target-token frequency classes: the most frequent tokens covering 50%
    # of the validation text, the next 30%, the rest
    fr = np.bincount(val.numpy(), minlength=c.V).astype(np.float64)
    order = np.argsort(-fr)
    cum = np.cumsum(fr[order]) / fr.sum()
    cls = np.empty(c.V, dtype=np.int64)
    cls[order] = np.where(cum <= 0.5, 0, np.where(cum <= 0.8, 1, 2))
    freq_cls = torch.from_numpy(cls)
    prev = None
    if a.prev:
        ps = load_part(a.prev)
        prev = {"w": ps["p"]["xb"][0], "cnt": ps["sparse"]["xb"][0].float(),
                "step": int(ps["step"]),
                "P": {n: t for n, t in ps["p"].items() if n != "xb"}}
        del ps
    if a.ckpt:
        analyze(a, c, load_part(a.ckpt), prev, val, tb, freq_cls)
        return
    seen = None
    while True:
        try:
            mt = os.stat(a.watch).st_mtime
        except FileNotFoundError:
            mt = None
        if mt is not None and mt != seen and time.time() - mt > 120:
            st = load_part(a.watch)
            if os.stat(a.watch).st_mtime == mt:      # not replaced mid-read
                if prev is None or int(st["step"]) != prev["step"]:
                    prev = analyze(a, c, st, prev, val, tb, freq_cls)
                seen = mt
            del st
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
