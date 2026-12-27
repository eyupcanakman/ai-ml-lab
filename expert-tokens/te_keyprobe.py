"""Router / key-table measurement without training (2026-12-15).

Run by te_train.py --measure-keys N after resuming: N micro-batches with every
token at pmax passes, no optimizer step. Prints one "keyprobe {json}" line:

  gate_by_pass      per pass and head: mean gate, mean dL/dz of the language
                    loss (z = gate score before the sigmoid; > 0 means the
                    loss wants that gate lower, which pushes the picked keys
                    away from the router output), share of picks with
                    dL/dz > 0
  repeats           per head and table, consecutive-pass pick pairs: share
                    with the same key row, share with a different row that is
                    a twin (cosine > 0.99), at lags 1, 2, 4, 8 passes
  key_grads         per table, the language-loss and balance-loss gradients
                    on the key rows: size, and the share of twin pairs that
                    one plain gradient step would bring closer
  steer             share of next-pass picks that change when one pass's
                    expert output is removed (experts acting as routers)
"""
import json
import torch
import te_chain as T


class Probe:
    def __init__(self, c, p):
        self.c, self.p = c, p
        self.phase = "fwd"
        self.picks = {}
        H = c.pk_heads
        P = c.pmax
        dev = p["ka"].device
        self.gsum = torch.zeros(P, H, device=dev, dtype=torch.float64)
        self.gpos = torch.zeros(P, H, device=dev, dtype=torch.float64)
        self.n = torch.zeros(P, H, device=dev, dtype=torch.float64)
        self.wsum = torch.zeros(P, H, device=dev, dtype=torch.float64)
        self.rep = {}
        self.kg = {"lm": {}, "bal": {}}
        self.steer = []

    def __call__(self, t, z, w, r1, r2):
        if self.phase != "fwd":
            return
        self.picks[t] = (r1[..., 0].detach(), r2[..., 0].detach())
        wf = w.detach().float()[..., 0]
        H = wf.shape[-1]
        self.wsum[t] += wf.reshape(-1, H).sum(0).double()
        if z.requires_grad:
            def hook(g, t=t):
                if self.phase == "lm":
                    gf = g.detach().float()[..., 0].reshape(-1, H)
                    self.gsum[t] += gf.sum(0).double()
                    self.gpos[t] += (gf > 0).sum(0).double()
                    self.n[t] += gf.shape[0]
            z.register_hook(hook)

    def twins(self, name):
        k = self.p[name][0].float()
        u = k / k.norm(dim=1, keepdim=True)
        cs = u @ u.T
        cs.fill_diagonal_(-1)
        return u, cs > 0.99

    def end_batch(self):
        """Fold this micro-batch's picks into the repeat counters."""
        for ti, name in ((0, "ka"), (1, "kb")):
            _, tw = self.twins(name)
            r = self.rep.setdefault(name, {"chance_twin": round(tw.float().mean().item(), 5)})
            for lag in (1, 2, 4, 8):
                acc = r.setdefault(f"lag{lag}", [0, 0, 0])
                for t in sorted(self.picks):
                    if t - lag not in self.picks:
                        continue
                    a = self.picks[t][ti]
                    b = self.picks[t - lag][ti]
                    acc[0] += (a == b).sum().item()
                    acc[1] += tw[a.flatten(), b.flatten()].sum().item()
                    acc[2] += a.numel()
        # heads within one pass: share of head pairs on the same A / B row
        for ti, name in ((0, "ka"), (1, "kb")):
            acc = self.rep.setdefault(name, {}).setdefault("heads_same_row_in_pass", [0, 0, 0])
            for t, pk in self.picks.items():
                r = pk[ti]                       # (..., H)
                H = r.shape[-1]
                for i in range(H):
                    for j in range(i + 1, H):
                        acc[0] += (r[..., i] == r[..., j]).sum().item()
                        acc[2] += r[..., i].numel()
        self.picks = {}

    def repeats(self):
        out = {}
        for name, r in self.rep.items():
            out[name] = {k: (v if not isinstance(v, list) else
                             {"same_row": round(v[0] / max(v[2], 1), 4),
                              "twin_row": round(v[1] / max(v[2], 1), 4)})
                         for k, v in r.items()}
        return out

    def add_key_grads(self, kind, grads):
        for name, g in zip(("ka", "kb"), grads):
            if g is None:
                continue
            g = g[0].float()
            d = self.kg[kind]
            d[name] = g if name not in d else d[name] + g

    def key_grad_report(self):
        out = {}
        for kind, d in self.kg.items():
            for name, g in d.items():
                k = self.p[name][0].float()
                u = k / k.norm(dim=1, keepdim=True)
                _, tw = self.twins(name)
                # one plain descent step on the stored row, direction only
                du = -(g - (g * u).sum(1, keepdim=True) * u) / k.norm(dim=1, keepdim=True)
                ii, jj = torch.nonzero(torch.triu(tw, 1), as_tuple=True)
                dcos = (du[ii] * u[jj]).sum(1) + (u[ii] * du[jj]).sum(1)
                out[f"{kind}_{name}"] = {
                    "grad_norm": float(g.norm()),
                    "row_grad_median": float(g.norm(dim=1).median()),
                    "twin_pairs_closer_share": round(float((dcos > 0).float().mean()), 3)
                    if len(ii) else None}
        return out

    def report(self):
        P, H = self.gsum.shape
        gb = {}
        for t in range(P):
            if self.n[t, 0] == 0:
                continue
            gb[t + 1] = {"gate": [round(v, 3) for v in (self.wsum[t] / self.n[t]).tolist()],
                         "dLdz_mean": [float(f"{v:.3g}") for v in (self.gsum[t] / self.n[t]).tolist()],
                         "share_wants_lower": [round(v, 3) for v in (self.gpos[t] / self.n[t]).tolist()]}
        out = {"gate_by_pass": gb, "repeats": self.repeats(),
               "key_grads": self.key_grad_report()}
        if self.steer:
            out["steer"] = {"next_pass_picks_changed_without_expert_output":
                            round(sum(a for a, _ in self.steer) / max(1, sum(b for _, b in self.steer)), 4)}
        return out


@torch.no_grad()
def steer_test(c, p, x, passes=(1, 4, 8, 16, 24)):
    """For pass t in `passes`: run the loop to pass t, then compute pass t+1's
    picks twice, from the state with and without pass t's expert output.
    Returns (changed picks, total picks)."""
    passes = [t for t in passes if t < c.pmax] or [1]
    old = T.PROBE
    T.PROBE = None
    try:
        rec = {}

        def hook(t, s, sn, ids, act):
            rec[t] = (s, sn)
        T.loop(c, p, x, max(passes) + 1, hook=hook)
        changed = total = 0
        i = c.layers - 1
        cs = T.rope_tables(x.shape[-1], c.hd, x.device, T.up(p["emb"]).dtype)
        for t in passes:
            s, sn = rec[t - 1]
            sa = s + T.attention(c, p, i, s, cs)     # pass t without experts
            res = []
            for st in (sn, sa):
                s2 = st + T.attention(c, p, i, st, cs)
                hn = T.rms(s2, p[f"m{i}n"])
                ids, _, _ = T.route(c, p, hn, None, t, want_bal=False)
                res.append(ids)
            changed += (res[0] != res[1]).sum().item()
            total += res[0].numel()
        return changed, total
    finally:
        T.PROBE = old
