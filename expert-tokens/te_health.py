"""Router / bank health report for chain models (2026-12-14).

Added after the 4.19M-expert reading: head 3's gate scale went negative and
its gate sat at 0.015, and ~77% of both key tables bunched onto one
direction, and neither was visible in the training log. One JSON line per
eval ("health step N {...}"), model 0 only:

static (from the weights)
  gate_scale, gate_offset      per head
  q_top_energy                 per head and half (A, B): share of the
                               router columns' energy in their top singular
                               direction (1.0 = rank 1, collapsed)
  keys                         per table: rows with a twin above cosine
                               0.99, mean pair cosine, row RMS min/median/max
  gains                        norm gains: min, max, negatives (router norm
                               m{L}n listed separately)
  out_bias                     std / min / max when present
  bank                         sampled expert-row RMS (median, 1%, 99%),
                               sampled sqrt(v) median, share of experts
                               updated since the previous report
dynamic (a forward over a few validation windows at eval_P passes)
  per head: mean gate at passes 1, 4, 8, 16, last; distinct experts;
  top-1 and top-100 share of picks; key rows used per table;
  state RMS and largest per-dimension RMS after passes 1, 8, last.
"""
import json
import torch
import te_chain as T


def _energy(m):
    s = torch.linalg.svdvals(m.float())
    e = s.pow(2)
    return round((e[0] / e.sum().clamp(min=1e-30)).item(), 3)


@torch.no_grad()
def report(c, p, val, W, step, state, sparse=None, opt=None, nwin=8):
    out = {"step": step}
    H = c.pk_heads
    dk = c.dk
    out["gate_scale"] = [round(v, 3) for v in p["gs"][0].float().tolist()]
    if "gb" in p:
        out["gate_offset"] = [round(v, 3) for v in p["gb"][0].float().tolist()]
    q = p["q"][0]
    out["q_top_energy"] = [[_energy(q[:, h * dk:h * dk + dk // 2]),
                            _energy(q[:, h * dk + dk // 2:(h + 1) * dk])]
                           for h in range(H)]
    keys = {}
    for kn in ("ka", "kb"):
        k = p[kn][0].float()
        u = k / k.norm(dim=1, keepdim=True).clamp(min=1e-30)
        cs = u @ u.T
        n = cs.shape[0]
        mean_pair = ((cs.sum() - n) / (n * (n - 1))).item()
        cs.fill_diagonal_(-1)
        rr = k.pow(2).mean(1).sqrt()
        keys[kn] = {"twins_0.99": int((cs.max(1).values > 0.99).sum()),
                    "mean_pair_cos": round(mean_pair, 3),
                    "row_rms": [round(rr.min().item(), 3),
                                round(rr.median().item(), 3),
                                round(rr.max().item(), 3)]}
        del cs, u
    out["keys"] = keys
    g = {}
    for n_, t in p.items():
        if t.dim() == 2 and (n_.endswith("n") or n_ == "nf") and n_ != "emb":
            v = t[0].float()
            g[n_] = [round(v.min().item(), 3), round(v.max().item(), 3),
                     int((v < 0).sum())]
    out["gains_min_max_neg"] = g
    if "hs" in p:   # head-separation strength per key table (A, B)
        out["head_bias_strength"] = [round(v, 3) for v in p["hs"][0].float().tolist()]
    if "gp" in p:   # per-pass gate offset: passes 1, 8, 16, last, per head
        gp = p["gp"][0].float()
        out["pass_offset"] = {str(t + 1): [round(v, 3) for v in gp[t].tolist()]
                              for t in sorted({0, 7, 15, gp.shape[0] - 1})
                              if t < gp.shape[0]}
    if "ob" in p:
        ob = p["ob"][0].float()
        out["out_bias"] = [round(ob.std().item(), 3), round(ob.min().item(), 3),
                           round(ob.max().item(), 3)]
    xb = p["xb"][0]
    E = xb.shape[0]
    gen = torch.Generator(device="cpu").manual_seed(5)
    idx = torch.randint(0, E, (65536,), generator=gen).to(xb.device)
    rms = xb[idx].float().pow(2).mean(1).sqrt()
    bank = {"row_rms_med_p1_p99": [round(rms.median().item(), 4),
                                   round(rms.quantile(0.01).item(), 4),
                                   round(rms.quantile(0.99).item(), 4)]}
    if opt is not None and "xb" in opt:
        v = opt["xb"][1][0][idx].float()
        bank["sqrt_v_median"] = float(f"{v.sqrt().median().item():.3g}")
    if sparse is not None and "xb" in sparse:
        cnt = sparse["xb"][0].detach().float().cpu().clone()
        prev = state.get("count")
        if prev is not None:
            d = cnt - prev
            bank["updated_since_last"] = round((d > 0).float().mean().item(), 4)
        state["count"] = cnt
    out["bank"] = bank

    # dynamic: route picks and gates over nwin validation windows
    rec = []
    orig = T.route

    def wrapped(c_, p_, h, *a, **k):
        ids, w, bal = orig(c_, p_, h, *a, **k)
        rec.append((ids[0].reshape(-1, H).cpu(), w[0].float().reshape(-1, H).cpu()))
        return ids, w, bal
    srec = []

    def hook(t, s0, s1, ids, act):
        sf = s1[0].float().reshape(-1, s1.shape[-1])
        srec.append((sf.pow(2).mean().sqrt().item(),
                     sf.pow(2).mean(0).sqrt().max().item()))
    T.route = wrapped
    try:
        j = torch.arange(nwin, device=val.device) * W
        x = val[j[:, None] + torch.arange(W, device=val.device)].long()
        x = x[None].expand(p["emb"].shape[0], *x.shape)
        T.loop(c, p, x, c.eval_P, hook=hook)
    finally:
        T.route = orig
    P = len(rec)
    marks = sorted({0, 3, 7, 15, P - 1} & set(range(P)))
    heads = []
    for h in range(H):
        ids = torch.cat([r[0][:, h] for r in rec])
        u, cn = ids.unique(return_counts=True)
        cs_, _ = cn.sort(descending=True)
        tot = cn.sum().item()
        heads.append({
            "gate_at_pass": {str(t + 1): round(rec[t][1][:, h].mean().item(), 3)
                             for t in marks},
            "distinct": int(u.numel()),
            "top1_share": round(cs_[0].item() / tot, 4),
            "top100_share": round(cs_[:100].sum().item() / tot, 4),
            "a_rows": int((u // c.C2).unique().numel()),
            "b_rows": int((u % c.C2).unique().numel())})
    out["heads"] = heads
    out["state_rms_and_max_dim_after_pass"] = {
        str(t + 1): [round(srec[t][0], 2), round(srec[t][1], 2)]
        for t in sorted({0, 7, P - 1} & set(range(len(srec))))}
    print(f"health step {step} " + json.dumps(out), flush=True)
    return out
