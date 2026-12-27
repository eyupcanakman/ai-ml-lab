"""Standard mixture-of-experts baseline for the expert-token model (2026-12-03).

My fair-comparison request: same skeleton as the expert-token model,
with the usual way of having many experts in place of the expert passes.

  byte -> embedding -> [MLP 1 -> MLP 2]      (core "pre": each byte alone)
       -> reader 1 (causal attention, 4 heads of 16)
       -> [MLP 1 -> MLP 2]                   (core "post": after reader 1)
       -> mixture-of-experts layer -> attention 2 -> final norm -> next byte

Mixture-of-experts layer (Shazeer et al. 2017; top-1 and the balancing loss
from the Switch Transformer, Fedus et al. 2021):
  probabilities = softmax(norm(state) @ R)          one number per expert
  output        = sum over the top-k experts of probability_i * expert_i(x)
The router R learns through those probabilities (no labels, no candidate
runs). Balancing loss = N * sum_i f_i * P_i, f_i = share of bytes whose
picks include expert i (divided by k), P_i = mean probability of expert i;
smallest when use is even. Weighted by alpha (Switch: 0.01).

Experts are SwiGLU MLPs of hidden width h. The expert count N fills the same
270K weight budget as the expert-token models. A causal model with per-byte
experts needs no step-by-step decoding: the parallel pass IS the honest eval.
Exposes the te_model API that te_train.py calls.
"""
import math

import torch
import torch.nn.functional as F

from te_model import NB, ce, core_mlps, embed, mm, rms, rope, up


class Cfg:
    def __init__(self, d=64, heads=4, h_mlp=128, h_exp=2, top=1, alpha=0.01,
                 core="pre", W=256, E=None, target=270_000, route="softmax",
                 k=4, nrand=2, **_):
        assert core in ("pre", "post")
        self.d, self.heads, self.hd = d, heads, d // heads
        self.h_mlp, self.h_exp, self.top, self.alpha = h_mlp, h_exp, top, alpha
        self.core, self.W = core, W
        # top = 0: no mixture-of-experts layer (backbone-only control)
        self.A, self.P_max, self.S, self.k_max = 0, 0, 1, 1
        self.mode, self.reader, self.skip = "moe", "moe", "-"
        if E is None:
            E = 0 if top == 0 else \
                (target - fixed_params(self)) // (3 * d * h_exp + d)
        self.E = E
        assert (top == 0) == (E == 0) and top <= E
        # route "labels" (swap test a, 2026-12-03): the expert-token model's
        # router training inside this fixed layer. Top-1 by score, output
        # weight 1; router trained by cross-entropy toward the best of k
        # candidates (k - nrand top scores + nrand random), judged by the
        # next-byte loss right after the layer; candidate loss trains only
        # the experts (shared parts held fixed there). No balancing loss.
        assert route in ("softmax", "labels")
        assert route == "softmax" or top == 1
        self.route, self.k, self.nrand = route, k, nrand

    def __repr__(self):
        return (f"MoECfg(d={self.d} heads={self.heads} mlp={self.h_mlp} "
                f"experts={self.E} x hidden {self.h_exp} top-{self.top} "
                f"alpha={self.alpha} core-{self.core} W={self.W} "
                f"route={self.route})")


def fixed_params(c):
    d = c.d
    n = NB * d + d                           # byte rows (tied head), final norm
    n += 2 * (3 * d * c.h_mlp + d)           # MLP 1, MLP 2 (+ norms)
    n += 2 * (4 * d * d + d)                 # reader 1, attention 2 (+ norms)
    n += d if c.top else 0                   # norm before the experts
    return n


def shapes(c):
    d, E, h = c.d, c.E, c.h_exp
    s = {"emb": (NB, d), "nf": (d,),
         "n1": (d,), "m1g": (d, c.h_mlp), "m1u": (d, c.h_mlp),
         "m1d": (c.h_mlp, d),
         "n2": (d,), "m2g": (d, c.h_mlp), "m2u": (d, c.h_mlp),
         "m2d": (c.h_mlp, d)}
    for i in ("1", "2"):
        s.update({f"a{i}n": (d,), f"A{i}": (d, d), f"B{i}": (d, d),
                  f"C{i}": (d, d), f"O{i}": (d, d)})
    if E:
        s.update({"ne": (d,), "R": (d, E),
                  "xg": (d, E * h), "xu": (d, E * h), "xd": (E * h, d)})
    return s


def count(c):
    return sum(math.prod(v) for v in shapes(c).values())


def init_params(c, seeds, device="cpu"):
    """Same rules as te_model / te_dense: norms 1, embedding d^-0.5, input
    matrices fan-in^-0.5, output matrices half that; expert output by the
    live fan-in h (one expert's rows); router small so early picks are
    near-uniform. One generator per (seed, name) via crc32 (no collisions)."""
    import zlib
    M, out = len(seeds), {}
    outs = {"m1d", "m2d", "O1", "O2"}
    for name, shp in shapes(c).items():
        t = torch.empty((M,) + shp)
        for m, sd in enumerate(seeds):
            g = torch.Generator().manual_seed(sd * 1_000_003
                                              + zlib.crc32(name.encode()))
            if len(shp) == 1:
                t[m] = 1.0
            elif name == "emb":
                t[m] = torch.randn(shp, generator=g) * shp[-1] ** -0.5
            elif name == "R":
                t[m] = torch.randn(shp, generator=g) * 0.02
            elif name == "xd":
                t[m] = torch.randn(shp, generator=g) * 0.5 * c.h_exp ** -0.5
            else:
                std = shp[0] ** -0.5 * (0.5 if name in outs else 1.0)
                t[m] = torch.randn(shp, generator=g) * std
        out[name] = t.to(device).requires_grad_(True)
    return out


def attention(c, p, i, x):
    M, B, L, d = x.shape
    H, hd = c.heads, c.hd
    h = rms(x, p[f"a{i}n"])
    pos = torch.arange(L, device=x.device)
    q = rope(mm(h, p[f"A{i}"]).view(M, B, L, H, hd), pos)
    k = rope(mm(h, p[f"B{i}"]).view(M, B, L, H, hd), pos)
    v = mm(h, p[f"C{i}"]).view(M, B, L, H, hd)
    q, k, v = (t.reshape(M * B, L, H, hd).transpose(1, 2) for t in (q, k, v))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return mm(o.transpose(1, 2).reshape(M, B, L, d), p[f"O{i}"])


def moe(c, p, s):
    """Returns (output (M,B,L,d), probabilities (M,B,L,E), picks (M,B,L,top))."""
    M, B, L, d = s.shape
    x = rms(s, p["ne"])
    prob = torch.softmax(up(mm(x, p["R"])), -1)                # (M,B,L,E)
    pv, pick = prob.topk(c.top, -1)
    if c.top > 1:       # top-k renormalized (GShard / Mixtral): weights sum to 1
        pv = pv / pv.sum(-1, keepdim=True)
    wsel = torch.zeros_like(prob).scatter(-1, pick, pv)       # p_i if picked
    a = (F.silu(mm(x, p["xg"])) * mm(x, p["xu"])).view(M, B, L, c.E, c.h_exp)
    a = a * wsel[..., None].to(a.dtype)
    return mm(a.reshape(M, B, L, c.E * c.h_exp), p["xd"]), prob, pick


def hidden(c, p, x):
    M, B, L, _ = x.shape
    return (F.silu(mm(x, p["xg"])) * mm(x, p["xu"])).view(M, B, L, c.E, c.h_exp)


def out_of(c, p, a, idx):
    """a (M,B,L,E,h) hidden units, idx (M,B,L,K) expert ids -> (M,B,L,K,d)."""
    M, B, L, E, h = a.shape
    K = idx.shape[-1]
    ah = torch.gather(a, 3, idx[..., None].expand(M, B, L, K, h))
    mi = torch.arange(M, device=idx.device).view(M, 1, 1, 1)
    w = p["xd"].view(M, E, h, c.d)[mi, idx]                   # (M,B,L,K,h,d)
    return torch.einsum("mblkh,mblkhd->mblkd", ah, w.to(ah.dtype))


def labelled(c, p, s):
    """Label routing: top-1 by score, weight 1. Returns (output, scores,
    pick (M,B,L,1))."""
    x = rms(s, p["ne"])
    # scores from the state held fixed: the router loss trains only R (the
    # pick itself is an argmax, so the byte loss never reaches R)
    sc = mm(rms(s.detach(), p["ne"].detach()), p["R"])
    pick = sc.argmax(-1, keepdim=True)
    return out_of(c, p, hidden(c, p, x), pick)[..., 0, :], sc, pick


def run(c, p, x, keep=None):
    """keep: dict to receive the state before the expert layer and the
    scores (label routing needs them for candidates)."""
    u = embed(p, x)
    if c.core == "pre":
        u = core_mlps(p, u)
    s = u + attention(c, p, "1", u)
    if c.core == "post":
        s = core_mlps(p, s)
    if c.E and c.route == "labels":
        o, prob, pick = labelled(c, p, s)
        if keep is not None:
            keep["s"], keep["sc"] = s, prob
        s = s + o
    elif c.E:
        o, prob, pick = moe(c, p, s)
        s = s + o
    else:
        prob = pick = None
    s = s + attention(c, p, "2", s)
    logits = mm(rms(s, p["nf"]), p["emb"].transpose(1, 2))
    return logits, prob, pick


def balance_loss(c, prob, pick):
    """Switch Transformer: N * sum_i f_i * P_i per model (M,). Equals 1 when
    use and probabilities are both even."""
    M, E = prob.shape[0], c.E
    P = up(prob).flatten(1, -2).mean(1)
    f = F.one_hot(pick, E).to(P.dtype).sum(-2).flatten(1, -2).mean(1) / c.top
    return E * (f * P).sum(-1)


# ------------------------------------------------ te_model-compatible API

def rollout(c, p, hp, x, y, gen=None):
    return x[..., None], torch.ones_like(x, dtype=torch.bool)[..., None]


def label_losses(c, p, keep, y, gen):
    """Best-of-k candidates on the state before the expert layer (held
    fixed), judged by the next-byte loss right after the layer."""
    s, sc = keep["s"].detach(), keep["sc"]
    pd = {n: (t if n in ("xg", "xu", "xd") else t.detach())
          for n, t in p.items()}
    x = rms(s, pd["ne"])
    top = sc.detach().topk(c.k - c.nrand, -1).indices
    rnd = torch.randint(0, c.E, (*top.shape[:-1], c.nrand), device=s.device,
                        generator=gen)
    cand = torch.cat([top, rnd], -1)                          # (M,B,L,k)
    cs = s[..., None, :] + out_of(c, p, hidden(c, p, x), cand)
    logits = mm(rms(cs, pd["nf"]), pd["emb"].transpose(1, 2))
    cl = ce(logits, y[..., None].expand_as(cand))             # (M,B,L,k)
    lab = torch.gather(cand, -1, cl.detach().argmin(-1, keepdim=True))[..., 0]
    keep.update(cand=cand, cl=cl.detach(), lab=lab)          # for tests
    return cl.mean(dim=(1, 2, 3)), ce(sc, lab).mean(dim=(1, 2))


def forward(c, p, hp, tok, valid, y, gen=None, **_):
    if c.route == "labels" and c.E:
        keep = {}
        logits, prob, pick = run(c, p, tok[..., 0], keep)
        lc, lr = label_losses(c, p, keep, y, gen)
        return {"byte_loss": ce(logits, y), "labels": [], "lc": lc, "lr": lr}
    logits, prob, pick = run(c, p, tok[..., 0])
    bl = balance_loss(c, prob, pick) if c.E else \
        torch.zeros(tok.shape[0], device=tok.device)
    return {"byte_loss": ce(logits, y), "labels": [], "balance": bl}


def losses(c, o):
    lb = o["byte_loss"].mean(dim=(1, 2))
    if "lc" in o:
        return lb, o["lc"], o["lr"]
    return lb, torch.zeros_like(lb), c.alpha * o["balance"]


@torch.no_grad()
def eval_seq(c, p, hp, x, y, forced=None, gen=None, **_):
    """Parallel causal pass (honest for this model). counts (M, E+1): how
    often each expert was among the picks (last column unused)."""
    logits, prob, pick = run(c, p, x)
    loss = ce(logits, y).to(up(p["emb"]).dtype)
    M, B, W = x.shape
    counts = torch.zeros(M, c.E + 1, device=x.device)
    if c.E:
        counts.scatter_add_(1, pick.reshape(M, -1),
                            torch.ones(M, pick[0].numel(), device=x.device))
    return loss, torch.zeros(M, B, W, device=x.device), counts


def skip_gate(c, p, s):
    return torch.ones(s.shape[0], device=s.device)
