"""Tiny remote experts in a standard layer stack, product-key routing
(2026-12-06).

Goal under test (mine): a model whose experts are VERY SMALL and live
on a server beats a dense model of the SAME SIZE AT INFERENCE, where
inference size = weights kept on the device + expert weights fetched per byte.
The bank's total size is free.

Model: a pre-norm transformer (byte embedding tied to the output, RMSNorm,
causal attention with RoPE, SwiGLU MLPs, final norm), d 64, `layers` layers.
Layers listed in `pk_layers` replace their local MLP with a remote layer:

  query    q = state x Q                      (H heads, dk numbers each)
  halves   q = [q1 | q2], each scaled to unit RMS (no batch statistics, so
           the same rule works at batch 1)
  keys     two small device tables K1 (C1 x dk/2), K2 (C2 x dk/2), shared by
           the heads; expert id = i * C2 + j for row i of K1, row j of K2
  pick     scores s1 = q1 . K1 (C1), s2 = q2 . K2 (C2); best `topn` of each;
           the topn x topn sums s1_i + s2_j; best `k` per head
  weights  softmax over the k picked scores, per head
  output   sum over heads and picks of weight x expert(state)
  expert   SwiGLU with hidden h (3 x d x h weights, fetched by id)

This is product-key retrieval (Lample et al. 2019, "Large Memory Layers with
Product Keys") with tiny SwiGLU experts in place of value rows, as in He 2024
("Mixture of A Million Experts", PEER). Device cost of the router grows with
C1 + C2 (about the square root of the bank), not with the bank.

Variants on the same skeleton:
  dense_h > 0 : the pk layers get a local MLP of hidden dense_h (the dense
                baseline at equal inference size)
  zero        : the pk layers have no MLP at all (control)

It exposes the te_model API used by te_train.py. The model is causal and
routing depends only on each byte's own state, so the parallel forward is
the honest evaluation (no step-by-step decoding needed to score it).
"""
import math
import zlib

import torch
import torch.nn.functional as F

from te_model import NB, ce, embed, mm, rms, rope, swiglu, up


class Cfg:
    def __init__(self, d=64, heads=4, layers=4, h_mlp=160, pk_layers=(1, 3),
                 C1=128, C2=128, pk_heads=4, k=2, h_exp=2, dk=32, topn=8,
                 dense_h=0, zero=False, bal=0.01, V=NB, W=256, shared=False, **_):
        self.d, self.heads, self.hd = d, heads, d // heads
        self.layers, self.h_mlp, self.W = layers, h_mlp, W
        self.pk_layers = tuple(sorted(int(i) for i in pk_layers))
        assert all(0 <= i < layers for i in self.pk_layers)
        self.C1, self.C2, self.pk_heads, self.k = C1, C2, pk_heads, k
        self.h_exp, self.dk, self.topn = h_exp, dk, topn
        self.dense_h, self.zero, self.bal = dense_h, zero, bal
        self.V = V                 # vocabulary: 256 bytes or a BPE vocab
        # shared: every pk layer reads ONE bank (experts + key tables);
        # each layer keeps its own query projection, so the router decides
        self.shared = bool(shared)
        assert dk % 2 == 0 and k <= min(topn, C1) * min(topn, C2)
        assert not (zero and dense_h)
        self.experts_on = bool(self.pk_layers) and not zero and not dense_h
        self.E_layer = C1 * C2
        # te_train reads c.E for usage counts: ids of all pk layers, flat
        self.E = (self.E_layer * (1 if self.shared else len(self.pk_layers))
                  if self.experts_on else 0)
        self.A = self.P_max = 0
        self.S = 1
        self.mode, self.reader, self.skip = "pk", "pk", "-"

    def __repr__(self):
        kind = ("experts" if self.experts_on else
                f"dense pk layers h{self.dense_h}" if self.dense_h else
                "no MLP in pk layers")
        return (f"PkCfg(V={self.V} d={self.d} layers={self.layers} mlp={self.h_mlp} "
                f"pk_layers={list(self.pk_layers)} {kind} C={self.C1}x{self.C2} "
                f"heads={self.pk_heads} k={self.k} h_exp={self.h_exp} "
                f"dk={self.dk} topn={self.topn} bal={self.bal} W={self.W}"
                f"{' shared bank' if self.shared else ''} | device "
                f"{device_weights(self):,} fetched/byte {fetch_per_byte(self):,} "
                f"inference size {device_weights(self) + fetch_per_byte(self):,} "
                f"bank {bank_weights(self):,})")


def bk(c, i):
    """Name suffix of the bank (experts + key tables) layer i reads."""
    return "" if c.shared else str(i)


def shapes(c):
    d = c.d
    s = {"emb": (c.V, d), "nf": (d,)}
    for i in range(c.layers):
        s.update({f"a{i}n": (d,), f"A{i}": (d, d), f"B{i}": (d, d),
                  f"C{i}": (d, d), f"O{i}": (d, d)})
        if not (c.zero and i in c.pk_layers):
            s[f"m{i}n"] = (d,)
        if i not in c.pk_layers:
            s.update({f"m{i}g": (d, c.h_mlp), f"m{i}u": (d, c.h_mlp),
                      f"m{i}d": (c.h_mlp, d)})
        elif c.dense_h:
            s.update({f"m{i}g": (d, c.dense_h), f"m{i}u": (d, c.dense_h),
                      f"m{i}d": (c.dense_h, d)})
        elif c.experts_on:
            h = c.h_exp
            b = bk(c, i)
            s.update({f"q{i}": (d, c.pk_heads * c.dk),
                      f"ka{b}": (c.C1, c.dk // 2), f"kb{b}": (c.C2, c.dk // 2),
                      f"xg{b}": (c.E_layer, d, h), f"xu{b}": (c.E_layer, d, h),
                      f"xd{b}": (c.E_layer, h, d)})
    return s


EXPERT_PREFIX = ("xg", "xu", "xd")


def is_expert(name):
    return name.rstrip("0123456789") in EXPERT_PREFIX


def no_decay(name):
    """Key tables are used as unit-RMS rows, so weight decay would only
    shrink their norm and inflate Adam's relative step."""
    return name.rstrip("0123456789") in ("ka", "kb")


def count(c):
    return sum(math.prod(v) for v in shapes(c).values())


def bank_weights(c):
    return sum(math.prod(v) for n, v in shapes(c).items() if is_expert(n))


def device_weights(c):
    """Weights the device keeps: everything except the expert bank."""
    return count(c) - bank_weights(c)


def fetch_per_byte(c):
    """Expert weights fetched for one byte (no cache): every pk layer picks
    pk_heads x k experts of 3 d h weights (ids may repeat across heads; this
    counts them as separate fetches, an upper bound)."""
    if not c.experts_on:
        return 0
    return len(c.pk_layers) * c.pk_heads * c.k * 3 * c.d * c.h_exp


def init_params(c, seeds, device="cpu"):
    """te_dense rules: norms 1, embedding d^-0.5, input matrices fan-in^-0.5,
    output matrices half that. Expert outputs use the live hidden width
    (heads x k x h) as fan-in; keys are unit-scale rows."""
    M, out = len(seeds), {}
    live = c.pk_heads * c.k * c.h_exp
    for name, shp in shapes(c).items():
        t = torch.empty((M,) + shp)
        for m, sd in enumerate(seeds):
            g = torch.Generator().manual_seed(sd * 1_000_003
                                              + zlib.crc32(name.encode()))
            base = name.rstrip("0123456789")
            if len(shp) == 1:
                t[m] = 1.0
            elif name == "emb":
                t[m] = torch.randn(shp, generator=g) * shp[-1] ** -0.5
            elif base in ("ka", "kb"):
                t[m] = torch.randn(shp, generator=g) * shp[-1] ** -0.5
            elif base in ("xg", "xu"):
                t[m] = torch.randn(shp, generator=g) * shp[1] ** -0.5
            elif base == "xd":      # gates start near 0.5 (sigmoid of ~0)
                t[m] = torch.randn(shp, generator=g) * live ** -0.5
            else:
                outp = name.startswith("O") or (name.startswith("m")
                                                and name.endswith("d"))
                t[m] = torch.randn(shp, generator=g) * shp[0] ** -0.5 * \
                    (0.5 if outp else 1.0)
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


def unit(x):
    """Scale to unit RMS over the last axis (no weights, no batch stats)."""
    xf = up(x)
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
            ).to(x.dtype)


def route(c, p, i, h):
    """Product-key pick. h (M, ..., d) -> ids (M, ..., H*k), gates
    (M, ..., H*k), balance loss (M,).

    Sub-queries and key rows are scaled to unit RMS, so each half-score has
    unit spread. Gate = sigmoid(score) (as in PEER): every pick and both key
    halves get a gradient for any k (a softmax over one pick is constant,
    and over two picks it cancels the half they share). Balance: a Switch-style
    loss on the FULL key tables (pick fraction x mean softmax over all C rows),
    so keys outside the candidates still get pulled in; training only,
    nothing changes at inference."""
    lead = h.shape[:-1]
    H, dk, n = c.pk_heads, c.dk, c.topn
    q = mm(h, p[f"q{i}"]).view(*lead, H, dk)
    q1, q2 = unit(q[..., :dk // 2]), unit(q[..., dk // 2:])
    ka, kb = unit(p[f"ka{bk(c, i)}"]), unit(p[f"kb{bk(c, i)}"])   # (M, C, dk/2)
    sc = (dk // 2) ** -1.0   # cosine scores in [-1, 1] per half: gates start near sigmoid(1-2), not saturated
    s1 = torch.einsum("m...hk,mck->m...hc", q1, ka.to(q1.dtype)) * sc
    s2 = torch.einsum("m...hk,mck->m...hc", q2, kb.to(q2.dtype)) * sc
    n1, n2 = min(n, c.C1), min(n, c.C2)
    v1, i1 = s1.topk(n1, -1)
    v2, i2 = s2.topk(n2, -1)
    cand = (v1[..., :, None] + v2[..., None, :]).flatten(-2)      # n1*n2
    cv, ci = cand.topk(c.k, -1)
    r1 = torch.gather(i1, -1, ci // n2)
    r2 = torch.gather(i2, -1, ci % n2)
    ids = r1 * c.C2 + r2
    w = torch.sigmoid(up(cv)).to(h.dtype)
    M = h.shape[0]
    bal = torch.zeros(M, device=h.device)
    if c.bal:
        for s_, r_, C in ((s1, r1, c.C1), (s2, r2, c.C2)):
            pm = torch.softmax(up(s_), -1).reshape(M, -1, C).mean(1)
            f = torch.zeros(M, C, device=h.device)
            f.scatter_add_(1, r_.reshape(M, -1),
                           torch.ones_like(r_.reshape(M, -1), dtype=f.dtype))
            f = f / f.sum(1, keepdim=True)
            bal = bal + c.bal * C * (f.detach() * pm).sum(1)
    return ids.flatten(-2), w.flatten(-2), bal


def check_copy(n):
    if n >= 2 ** 31:
        raise ValueError(f"per-byte expert weight copy of {n:,} numbers is "
                         "past int32 indexing; use --model-chunk or a "
                         "smaller batch")


class _BankRows(torch.autograd.Function):
    """rows = bank[flat] with a SPARSE backward: the gradient of the picked
    rows goes to sink (list of (flat ids, row grads)), never into a dense
    bank-sized .grad. anchor is a scalar that requires grad, only there so
    autograd calls backward."""

    @staticmethod
    def forward(ctx, anchor, bank, flat, sink, m0):
        ctx.sink, ctx.flat, ctx.m0 = sink, flat, m0
        return bank[flat]

    @staticmethod
    def backward(ctx, g):
        ctx.sink.append((ctx.flat + ctx.m0, g.float()))
        return torch.zeros((), device=g.device), None, None, None, None


def bank_rows(p, name, M, E, row, flat):
    """Picked rows of bank `name` as (n, *row). With p["_sink"] = (dict,
    first model index, anchor), the backward is sparse (_BankRows)."""
    t = p[name].reshape(M * E, *row)
    sk = p.get("_sink")
    if sk is None:
        return t[flat]
    sink, m0, anchor = sk
    return _BankRows.apply(anchor, t.detach(), flat,
                           sink.setdefault(name, []), m0 * E)


def remote(c, p, i, h, ids, w):
    """Run the picked tiny experts. h (M, ..., d), ids/w (M, ..., K)."""
    M, E, d, hh = h.shape[0], c.E_layer, c.d, c.h_exp
    b = bk(c, i)
    lead = ids.shape
    off = torch.arange(M, device=ids.device).view(M, *([1] * (ids.dim() - 1))) * E
    flat = (ids + off).reshape(-1)
    check_copy(flat.numel() * d * hh)
    wg = bank_rows(p, f"xg{b}", M, E, (d, hh), flat).view(*lead, d, hh)
    wu = bank_rows(p, f"xu{b}", M, E, (d, hh), flat).view(*lead, d, hh)
    wd = bank_rows(p, f"xd{b}", M, E, (hh, d), flat).view(*lead, hh, d)
    x = h.unsqueeze(-2).to(wg.dtype) if not torch.is_autocast_enabled() \
        else h.unsqueeze(-2)
    a = F.silu(torch.einsum("...kd,...kdh->...kh", x.expand(*lead, d), wg)) * \
        torch.einsum("...kd,...kdh->...kh", x.expand(*lead, d), wu)
    a = a * w[..., None].to(a.dtype)
    return torch.einsum("...kh,...khd->...d", a, wd)


def run(c, p, x, counts=None, aux=None):
    """x (M, B, L) bytes -> logits (M, B, L, NB). counts (M, E+1): add the
    picked ids of every pk layer (flat across layers). aux: list that gets
    each pk layer's balance loss (M,)."""
    s = embed(p, x)
    for i in range(c.layers):
        s = s + attention(c, p, i, s)
        if c.zero and i in c.pk_layers:
            continue
        hn = rms(s, p[f"m{i}n"])
        if i not in c.pk_layers or c.dense_h:
            s = s + swiglu(hn, p[f"m{i}g"], p[f"m{i}u"], p[f"m{i}d"])
        elif c.experts_on:
            ids, w, bl = route(c, p, i, hn)
            if aux is not None:
                aux.append(bl)
            s = s + remote(c, p, i, hn, ids, w)
            if counts is not None:
                li = 0 if c.shared else c.pk_layers.index(i)
                fl = (ids + li * c.E_layer).reshape(ids.shape[0], -1)
                counts.scatter_add_(1, fl, torch.ones_like(fl, dtype=counts.dtype))
    return mm(rms(s, p["nf"]), p["emb"].transpose(1, 2))


# ------------------------------------------------ te_model-compatible API

def rollout(c, p, hp, x, y, gen=None):
    return x[..., None], torch.ones_like(x, dtype=torch.bool)[..., None]


def forward(c, p, hp, tok, valid, y, gen=None, **_):
    aux = []
    bl = ce(run(c, p, tok[..., 0], aux=aux), y)
    return {"byte_loss": bl, "labels": [],
            "balance": sum(aux) if aux else torch.zeros(bl.shape[0], device=bl.device)}


def losses(c, o):
    """(byte loss, 0, balance loss): the balance term rides in the router
    slot that te_train adds to the total."""
    lb = o["byte_loss"].mean(dim=(1, 2))
    return lb, torch.zeros_like(lb), o["balance"].to(lb.dtype)


@torch.no_grad()
def eval_seq(c, p, hp, x, y, forced=None, gen=None, **_):
    M, B, W = x.shape
    counts = torch.zeros(M, c.E + 1, device=x.device)
    loss = ce(run(c, p, x, counts), y).to(up(p["emb"]).dtype)
    return loss, torch.zeros(M, B, W, device=x.device), counts


def skip_gate(c, p, s):
    return torch.ones(s.shape[0], device=s.device)
