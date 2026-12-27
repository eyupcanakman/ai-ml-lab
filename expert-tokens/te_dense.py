"""Dense byte-level baseline for the expert-token model (2026-12-03).

A standard pre-norm transformer with the same parts and the same weight
budget as the expert-token models: byte embedding tied to the output,
RMSNorm, causal attention with RoPE (4 heads of 16), SwiGLU MLPs, final norm.
Width 64, 5 layers, MLP hidden 176 -> 267,968 weights (target 270K).

It exposes the te_model API that te_train.py calls (Cfg, count, init_params,
rollout, forward, losses, eval_seq, skip_gate), so the same trainer, data,
optimizer, schedule and evaluation windows are used. There are no passes,
so "rollout" only returns the bytes, and the parallel forward IS the honest
evaluation (a causal model needs no step-by-step decoding to be scored).
"""
import math
import zlib

import torch
import torch.nn.functional as F

from te_model import NB, ce, embed, mm, rms, rope, swiglu, up


class Cfg:
    def __init__(self, d=64, heads=4, layers=5, h_mlp=176, W=256, **_):
        self.d, self.heads, self.hd = d, heads, d // heads
        self.layers, self.h_mlp, self.W = layers, h_mlp, W
        self.E = self.A = self.P_max = 0
        self.S = 1
        self.mode, self.reader, self.skip = "dense", "dense", "-"

    def __repr__(self):
        return (f"DenseCfg(d={self.d} heads={self.heads} layers={self.layers} "
                f"mlp={self.h_mlp} W={self.W})")


def shapes(c):
    d = c.d
    s = {"emb": (NB, d), "nf": (d,)}
    for i in range(c.layers):
        s.update({f"a{i}n": (d,), f"A{i}": (d, d), f"B{i}": (d, d),
                  f"C{i}": (d, d), f"O{i}": (d, d), f"m{i}n": (d,),
                  f"m{i}g": (d, c.h_mlp), f"m{i}u": (d, c.h_mlp),
                  f"m{i}d": (c.h_mlp, d)})
    return s


def count(c):
    return sum(math.prod(v) for v in shapes(c).values())


def init_params(c, seeds, device="cpu"):
    """Same rules as te_model: norms 1, embedding d^-0.5, input matrices
    fan-in^-0.5, output matrices (O, m*d) half that."""
    M, out = len(seeds), {}
    for name, shp in shapes(c).items():
        t = torch.empty((M,) + shp)
        for m, sd in enumerate(seeds):
            # crc32 of the full name: the old sum of character codes
            # collided across layers (B0 == A1, C0 == B1 == A2, ...)
            g = torch.Generator().manual_seed(sd * 1_000_003
                                              + zlib.crc32(name.encode()))
            if len(shp) == 1:
                t[m] = 1.0
            elif name == "emb":
                t[m] = torch.randn(shp, generator=g) * shp[-1] ** -0.5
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


def logits(c, p, x):
    s = embed(p, x)
    for i in range(c.layers):
        s = s + attention(c, p, i, s)
        s = s + swiglu(rms(s, p[f"m{i}n"]), p[f"m{i}g"], p[f"m{i}u"],
                       p[f"m{i}d"])
    return mm(rms(s, p["nf"]), p["emb"].transpose(1, 2))


# ------------------------------------------------ te_model-compatible API

def rollout(c, p, hp, x, y, gen=None):
    return x[..., None], torch.ones_like(x, dtype=torch.bool)[..., None]


def forward(c, p, hp, tok, valid, y, gen=None, **_):
    return {"byte_loss": ce(logits(c, p, tok[..., 0]), y), "labels": []}


def losses(c, o):
    lb = o["byte_loss"].mean(dim=(1, 2))
    z = torch.zeros_like(lb)
    return lb, z, z


@torch.no_grad()
def eval_seq(c, p, hp, x, y, forced=None, gen=None, **_):
    loss = ce(logits(c, p, x), y).to(up(p["emb"]).dtype)
    M, B, W = x.shape
    return (loss, torch.zeros(M, B, W, device=x.device),
            torch.zeros(M, 1, device=x.device))


def skip_gate(c, p, s):
    return torch.ones(s.shape[0], device=s.device)
