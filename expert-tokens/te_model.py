"""Expert-token model: my design (2026-12-02), many stacked copies.

One byte-level model, ~270K weights:
  token -> embedding -> MLP 1 -> MLP 2            ("token-level vector" u)
  byte slot:   state = u + Attention(u)            (reader 1, includes itself)
  expert slot: state = skip(state) + Expert_e(state)   [+ Attention 2 (R2)]
  router MLP 3 scores [expert tokens + <stop>] by dot product with the
  expert tokens' own embedding rows (tied), plus a stop row.
Every byte owns S = P_max + 1 sequence slots: slot 0 is the byte, slots
1..P are the chosen experts' tokens (unused slots are invalid and hidden).
Attention keys/values come from token-level vectors only, so later
positions see WHICH experts earlier bytes used.

Chains are always the router's own picks (training and inference alike).
Router labels = best of k candidates (router top picks + random ones),
judged by the next-byte loss right after the candidate, computed in the
final full pass; they use the answer byte, so they only teach the router
and the tried experts, never choose a chain. eval_seq() is the honest,
step-by-step evaluation.

All weights carry a leading model axis M: M independent models (own init,
own data, own lr / k / P / margin) run as one set of batched matmuls.
"""
import math

import torch
import torch.nn.functional as F

NB = 256                    # byte tokens 0..255; expert e is token NB + e
HB = -40000.0               # key bias of an invalid slot (bf16-safe)


class Cfg:
    def __init__(self, d=64, heads=4, h_mlp=128, h_router=256, h_exp=2,
                 W=256, P_max=3, k_max=4, reader="R1", skip="K0",
                 mode="router", E=None, target=270_000, A=0, core="pre",
                 core_attn=False, ctx_slots=False, final_attn=False,
                 frac_pos=False, cand_detach=False, soft_alpha=0.01,
                 winner_only=False, no_stop=False, zero_experts=False,
                 banks=1, top=1, cand_through_c=False, weight="prob"):
        assert reader in ("R1", "R2", "R2S", "R2N", "RB")
        assert (reader == "RB") == (A > 0), "RB needs an attention bank A > 0"
        assert skip in ("K0", "K1", "K2", "K3")
        assert core in ("pre", "post")
        # core "pre": MLP 1/2 on each token alone (context-free, the original
        # design). "post": MLP 1/2 on the byte state after reader 1, so they
        # see context; keys/values then come from the embedding rows alone.
        self.core = core
        # extra attention (added 2026-12-03, two places to put it):
        # core_attn (A): reader 1 -> MLP 1 -> attention over earlier bytes'
        #   core states -> MLP 2 (the core becomes a 2-layer transformer);
        # ctx_slots (B): reader 2 reads, for byte slots, the core state (after
        #   reader 1 + MLPs) instead of the embedding row; expert slots keep
        #   their token rows (later pass states cannot be used: training runs
        #   each pass for all bytes at once, so they would not exist yet);
        # final_attn (C): after the passes, every byte attends over earlier
        #   bytes' final states (and its own) before the next-byte head.
        assert not core_attn or core == "post", "core attention needs post"
        assert not ctx_slots or reader == "R2", "contextual slots: R2 only"
        self.core_attn, self.ctx_slots = core_attn, ctx_slots
        self.final_attn = final_attn
        assert mode in ("router", "random", "off", "soft")
        # winner_only (2026-12-03): the candidate loss trains only the best
        # of the k tried candidates (lowest loss), not the mean of all k, so
        # an expert learns only on bytes where it was the best choice.
        # Forced passes (hp["force"], set by the trainer) are not a Cfg
        # field: they change with the step.
        assert not winner_only or reader != "RB", "winner_only: not for RB"
        self.winner_only = winner_only
        # equal-compute set (2026-12-03, soft mode only):
        # no_stop: <stop> is never chosen and is not in the softmax (every
        #   byte runs all its passes);
        # zero_experts: control, expert outputs are zero and the pass token
        #   is always expert 0 (passes = skip gate + reader 2 only);
        # banks: unshared banks, pass j may only pick experts of bank
        #   j % banks (E / banks experts each);
        # top: experts per pass, outputs weighted by their probabilities
        #   (the chain token records the top one).
        # cand_through_c (labels): candidate and stop losses are judged
        #   after final attention C (its keys: earlier bytes' final states,
        #   held fixed, plus the candidate itself), not before it.
        soft_only = no_stop or zero_experts or banks > 1 or top > 1
        assert not soft_only or mode == "soft", "no_stop/zero/banks/top: soft"
        assert not zero_experts or no_stop, "zero_experts needs no_stop"
        assert banks >= 1 and top >= 1
        assert not cand_through_c or (final_attn and mode == "router"
                                      and reader != "RB")
        self.no_stop, self.zero_experts = no_stop, zero_experts
        self.banks, self.top = banks, top
        # weight (soft): "prob" = output x its probability (Switch);
        # "full" = weights sum to 1: top-k renormalized, and for top-1 the
        # straight-through weight p / p.detach() (value 1, the router still
        # gets the probability's gradient)
        assert weight in ("prob", "full")
        assert weight == "prob" or mode == "soft"
        self.weight = weight
        self.cand_through_c = cand_through_c
        # soft (swap test b, 2026-12-03): same pass loop and stop, but the
        # chosen expert's output is scaled by its softmax probability (over
        # experts + <stop>), so the router learns through that probability
        # (Switch-style); no candidates, no labels; Switch balancing loss
        # over the experts with weight soft_alpha.
        # frac_pos (review 5): slot j of byte b at RoPE position b + j/S
        # instead of b*S + j (with S = 4 the fastest channels turned 4 rad
        # per byte). cand_detach (review 5): in the candidate and router
        # losses only the experts and the router learn (shared core, reader 2,
        # gate and head held fixed there).
        self.frac_pos, self.cand_detach = frac_pos, cand_detach
        self.soft_alpha = soft_alpha
        assert not cand_detach or reader != "RB", "cand_detach: not for RB"
        assert mode != "soft" or reader != "RB", "soft routing: not for RB"
        self.d, self.heads, self.hd = d, heads, d // heads
        self.h_mlp, self.h_router, self.h_exp = h_mlp, h_router, h_exp
        self.W, self.reader, self.skip, self.mode = W, reader, skip, mode
        self.A = A                  # attention-expert bank size (RB only)
        # gather: fetch the chosen experts' weights by id instead of running
        # the whole bank (None = automatic: gather once the bank is large)
        self.gather = None
        self.P_max = 0 if mode == "off" else P_max
        self.k_max = k_max
        self.S = self.P_max + 1
        if E is None:
            E = 0 if mode == "off" else (target - core_params(self)) // \
                expert_params(self)
        self.E = E
        assert self.E % self.banks == 0, "E must split into equal banks"
        if 0 < self.E <= 64:    # few wide experts: compute them all at once
            self.gather = False  # (gathering per-byte weights would be huge)
        assert self.top <= max(self.E // self.banks, 1)

    def __repr__(self):
        return (f"Cfg(d={self.d} heads={self.heads} mlp={self.h_mlp} "
                f"router={self.h_router} exp_h={self.h_exp} E={self.E} "
                f"W={self.W} P_max={self.P_max} k_max={self.k_max} "
                f"{self.reader}{self.A or ''} {self.skip} {self.mode}"
                f"{' core-post' if self.core == 'post' else ''}"
                f"{' +A' if self.core_attn else ''}"
                f"{' +B' if self.ctx_slots else ''}"
                f"{' +C' if self.final_attn else ''}"
                f"{' frac-pos' if self.frac_pos else ''}"
                f"{' cand-detach' if self.cand_detach else ''})")


def core_params(c):
    d = c.d
    n = NB * d + d                            # byte rows (tied head), stop row
    n += 2 * (3 * d * c.h_mlp + d)            # MLP 1, MLP 2 (+ norms)
    n += 4 * d * d + 2 * d                    # attention 1 (+ 2 norms)
    if c.reader == "R2":                      # second attention, own weights
        n += 4 * d * d + 2 * d
    if c.reader == "R2N":                     # shared attention, own norm
        n += d
    if c.reader == "RB":                      # attention-expert bank
        n += c.A * (2 * d * c.hd + d)         # own lookup + output + token row
        n += 2 * d * c.hd + 2 * d             # shared match/content (+ norms)
    n += 3 * d * c.h_router + d               # router MLP 3 (+ norm)
    n += (c.core_attn + c.final_attn) * (4 * d * d + 2 * d)   # A, C
    n += d + d                                # expert-input norm, final norm
    n += {"K0": 0, "K1": d, "K2": d * d + d, "K3": d * d + d}[c.skip]
    return n


def expert_params(c):
    return 3 * c.d * c.h_exp + c.d            # SwiGLU + its token row


def shapes(c):
    d, E, h = c.d, c.E, c.h_exp
    s = {"emb": (NB + E, d), "stop": (d,),
         "n1": (d,), "m1g": (d, c.h_mlp), "m1u": (d, c.h_mlp),
         "m1d": (c.h_mlp, d),
         "n2": (d,), "m2g": (d, c.h_mlp), "m2u": (d, c.h_mlp),
         "m2d": (c.h_mlp, d),
         "aq": (d,), "akv": (d,), "A": (d, d), "B": (d, d), "C": (d, d),
         "O": (d, d),
         "nr": (d,), "rg": (d, c.h_router), "ru": (d, c.h_router),
         "rd": (c.h_router, d),
         "ne": (d,), "nf": (d,)}
    if E:
        s.update({"xg": (d, E * h), "xu": (d, E * h), "xd": (E * h, d)})
    if c.reader == "R2":
        s.update({"aq2": (d,), "akv2": (d,), "A2": (d, d), "B2": (d, d),
                  "C2": (d, d), "O2": (d, d)})
    if c.reader == "R2N":
        s["aq2"] = (d,)
    if c.reader == "RB":
        s.update({"aemb": (c.A, d), "aqb": (d,), "akvb": (d,),
                  "Ab": (d, c.A * c.hd), "Bb": (d, c.hd), "Cb": (d, c.hd),
                  "Ob": (c.A * c.hd, d)})
    for w, on in (("c", c.core_attn), ("f", c.final_attn)):
        if on:
            s.update({"aq" + w: (d,), "akv" + w: (d,), "A" + w: (d, d),
                      "B" + w: (d, d), "C" + w: (d, d), "O" + w: (d, d)})
    if c.skip == "K1":
        s["gs"] = (d,)
    if c.skip in ("K2", "K3"):
        s["gw"], s["gb"] = (d, d), (d,)
    return s


def second_reader(c):
    """(runs, weight suffix, query-norm name) of the attention after each
    expert. R2: own weights. R2S: the first attention's weights and norm
    (my idea, 2026-12-02). R2N: shared weights, own query norm."""
    return {"R1": (False, "", "aq"), "R2": (True, "2", "aq2"),
            "R2S": (True, "", "aq"), "R2N": (True, "", "aq2"),
            "RB": (False, "", "aq")}[c.reader]


def count(c):
    return sum(math.prod(v) for v in shapes(c).values())


def init_params(c, seeds, device="cpu"):
    """One generator per model: model m's weights depend only on seeds[m]."""
    import zlib
    M, out = len(seeds), {}
    outs = {"m1d", "m2d", "O", "O2", "Oc", "Of", "rd", "xd"}
    # seed key = sum of character codes (kept: every earlier run used it), but
    # a name whose sum collides with an earlier name in this config gets
    # crc32 of its name instead (bug found by Gemini review 4: RB + core
    # attention gave Ac == Bb, Bc == Cb). Configs without a clash are unchanged.
    seen, key = set(), {}
    for name in shapes(c):
        k = sum(map(ord, name))
        key[name] = k if k not in seen else 1_000_000 + zlib.crc32(name.encode())
        seen.add(key[name])
    for name, shp in shapes(c).items():
        t = torch.empty((M,) + shp)
        for m, sd in enumerate(seeds):
            g = torch.Generator().manual_seed(sd * 7919 + key[name])
            if name in ("n1", "n2", "aq", "akv", "aq2", "akv2", "nr", "ne",
                        "nf", "gs", "aqb", "akvb", "aqc", "akvc", "aqf",
                        "akvf"):
                t[m] = 1.0
            elif name == "gb":
                t[m] = 3.0 if c.skip == "K2" else 1.2785   # gate ~0.95 / SiLU=1
            elif name == "gw":
                t[m] = torch.randn(shp, generator=g) * 0.02
            elif name == "Ob":          # only one expert's hd rows are live
                t[m] = torch.randn(shp, generator=g) * 0.5 * c.hd ** -0.5
            elif name == "xd":          # only one expert's h rows are live
                # (bug until 2026-12-03: fan-in E*h, so 1/sqrt(E) too small;
                # found by the Gemini review)
                t[m] = torch.randn(shp, generator=g) * 0.5 * c.h_exp ** -0.5
            elif name in ("emb", "stop", "aemb"):
                t[m] = torch.randn(shp, generator=g) * shp[-1] ** -0.5
            else:
                std = shp[0] ** -0.5 * (0.5 if name in outs else 1.0)
                t[m] = torch.randn(shp, generator=g) * std
        out[name] = t.to(device).requires_grad_(True)
    return out


# ---------------------------------------------------------------- helpers

def _w(w, x):
    """(M, d) per-model vector -> broadcastable against x (M, ..., d)."""
    return w.view(w.shape[0], *([1] * (x.dim() - 2)), w.shape[-1])


def up(x):
    """Half precision -> float32; float32/float64 unchanged (tests use f64)."""
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def rms(x, w):
    x32 = up(x)
    y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-6)
    return (y * _w(w, x).to(y.dtype)).to(x.dtype)


def mm(x, W):
    """x (M, ..., a) @ W (M, a, b) -> (M, ..., b), one bmm for all models."""
    M, a = x.shape[0], x.shape[-1]
    if not torch.is_autocast_enabled() and W.dtype != x.dtype:
        W = W.to(x.dtype)
    y = torch.bmm(x.reshape(M, -1, a), W)
    return y.view(*x.shape[:-1], W.shape[-1])


def swiglu(x, g, u, dn):
    return mm(F.silu(mm(x, g)) * mm(x, u), dn)


def embed(p, tok):
    """tok (M, ...) ids -> (M, ..., d) rows of each model's own table."""
    M, V, d = p["emb"].shape
    off = torch.arange(M, device=tok.device).view(M, *([1] * (tok.dim() - 1)))
    return F.embedding((tok + off * V).reshape(-1),
                       p["emb"].reshape(M * V, d)).view(*tok.shape, d)


def core_mlps(p, u):
    u = u + swiglu(rms(u, p["n1"]), p["m1g"], p["m1u"], p["m1d"])
    return u + swiglu(rms(u, p["n2"]), p["m2g"], p["m2u"], p["m2d"])


def self_attn(c, p, x, w):
    """Plain causal self-attention over byte positions (A and C): queries,
    keys and values all from x (M, B, W, d), RoPE by byte index."""
    M, B, W, d = x.shape
    H, hd = c.heads, c.hd
    pos = torch.arange(W, device=x.device)
    q = rope(mm(rms(x, p["aq" + w]), p["A" + w]).view(M, B, W, H, hd), pos)
    xk = rms(x, p["akv" + w])
    k = rope(mm(xk, p["B" + w]).view(M, B, W, H, hd), pos)
    v = mm(xk, p["C" + w]).view(M, B, W, H, hd)
    q, k, v = (t.reshape(M * B, W, H, hd).transpose(1, 2) for t in (q, k, v))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                       scale=hd ** -0.5)
    return mm(o.transpose(1, 2).reshape(M, B, W, d), p["O" + w])


def c_counterfactual(c, p, t, sf):
    """Final attention C for alternative states t (M,B,W,K,d) of each byte:
    byte b attends to bytes < b with their states sf (M,B,W,d) and to
    itself with state t. Returns C's output (M,B,W,K,d). With K = 1 and
    t = sf this equals self_attn(c, p, sf, "f")."""
    M, B, W, K, d = t.shape
    H, hd = c.heads, c.hd
    pos = torch.arange(W, device=t.device)
    tt = t.transpose(2, 3)                                    # (M,B,K,W,d)
    q = rope(mm(rms(tt, p["aqf"]), p["Af"]).view(M, B, K, W, H, hd), pos)
    xs = rms(tt, p["akvf"])
    ks = rope(mm(xs, p["Bf"]).view(M, B, K, W, H, hd), pos)
    vs = mm(xs, p["Cf"]).view(M, B, K, W, H, hd)
    xp = rms(sf, p["akvf"])
    kp = rope(mm(xp, p["Bf"]).view(M, B, W, H, hd), pos)
    vp = mm(xp, p["Cf"]).view(M, B, W, H, hd)
    sc_p = torch.einsum("mbkwhd,mbnhd->mbkhwn", q, kp.to(q.dtype)) * hd ** -0.5
    earlier = pos[None, :] < pos[:, None]                     # (W, n): n < w
    sc_p = sc_p.masked_fill(~earlier, float("-inf"))
    sc_s = (q * ks).sum(-1).transpose(3, 4)[..., None] * hd ** -0.5
    a = torch.softmax(torch.cat([up(sc_p), up(sc_s)], -1), -1).to(q.dtype)
    o = torch.einsum("mbkhwn,mbnhd->mbkwhd", a[..., :W], vp.to(q.dtype)) \
        + a[..., W:].transpose(3, 4) * vs                     # (M,B,K,W,H,hd)
    o = mm(o.reshape(M, B, K, W, d), p["Of"])
    return o.transpose(2, 3)


def core_post(c, p, s, attn):
    """MLP 1 [-> attention A] -> MLP 2 on the byte state after reader 1.
    attn(s) runs A (parallel or step-by-step, given by the caller)."""
    s = s + swiglu(rms(s, p["n1"]), p["m1g"], p["m1u"], p["m1d"])
    if c.core_attn:
        s = s + attn(s)
    return s + swiglu(rms(s, p["n2"]), p["m2g"], p["m2u"], p["m2d"])


def token_level(p, tok, post=False):
    """Byte tokens < NB. A pass token NB + e + E * a (attention bank, RB) is
    the sum of expert e's row and attention expert a's row; without a bank
    a = 0 and the token is just NB + e. post=True (core "post"): the rows
    alone, MLP 1/2 run later on the byte state instead."""
    if "aemb" in p:
        E = p["emb"].shape[1] - NB
        isx = tok >= NB
        r = (tok - NB).clamp(min=0)
        u = embed(p, torch.where(isx, NB + r % E, tok))
        A = p["aemb"].shape[1]
        M = tok.shape[0]
        off = torch.arange(M, device=tok.device).view(M, *([1] * (tok.dim() - 1)))
        ua = F.embedding(((r // E).clamp(max=A - 1) + off * A).reshape(-1),
                         p["aemb"].reshape(M * A, -1)).view(*tok.shape, -1)
        u = u + torch.where(isx[..., None], ua, torch.zeros_like(ua))
    else:
        u = embed(p, tok)
    return u if post else core_mlps(p, u)


def rp(c, pos):
    """RoPE position of a slot index: slot index itself, or b + j/S."""
    return pos / c.S if c.frac_pos else pos


def rope(x, pos):
    """x (..., L, H, hd), pos (L,) absolute positions."""
    hd = x.shape[-1]
    f = 10000.0 ** (-torch.arange(0, hd, 2, device=x.device).float() / hd)
    x1, x2 = up(x[..., 0::2]), up(x[..., 1::2])
    a = pos.to(x1.dtype)[:, None] * f.to(x1.dtype)[None]  # (L, hd/2)
    cos, sin = a.cos()[:, None, :], a.sin()[:, None, :]   # (L, 1, hd/2)
    y = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    return y.flatten(-2).to(x.dtype)


def kv(c, p, u, valid, which=""):
    """Keys/values of every slot from its token-level vector.
    u (M, B, n, d), valid (M, B, n) -> K, V (M*B, H, n, hd + 8): the extra
    channels carry the invalid-slot bias (query side holds a 1 there)."""
    M, B, n, d = u.shape
    hd = c.hd
    H = p["B" + which].shape[-1] // hd
    x = rms(u, p["akv" + which])
    k = rope(mm(x, p["B" + which]).view(M, B, n, H, hd),
             rp(c, torch.arange(n, device=u.device)))
    v = mm(x, p["C" + which]).view(M, B, n, H, hd)
    bias = torch.where(valid, 0.0, HB).to(k.dtype)
    pad = torch.zeros(M, B, n, H, 8, dtype=k.dtype, device=u.device)
    pad[..., 0] = bias[..., None]
    k = torch.cat([k, pad], -1)
    v = torch.cat([v * valid[..., None, None].to(v.dtype),
                   torch.zeros_like(pad)], -1)
    return (k.reshape(M * B, n, H, hd + 8).transpose(1, 2),
            v.reshape(M * B, n, H, hd + 8).transpose(1, 2))


def attend(c, p, xq, qpos, K, V, which="", shift=0, qnorm=None):
    """Queries xq (M, B, L, d) at true positions qpos (L,) over the cached
    keys, causal. shift=0: a query sees keys <= its position (byte slots);
    shift=1: keys < its position (expert slots; their own key is the chain
    token, which a candidate must not see). Implemented by placing each
    query at sequence index qpos - shift of a full-length causal call."""
    M, B, L, d = xq.shape
    H, hd = c.heads, c.hd
    n = K.shape[2]
    q = rope(mm(rms(xq, p[qnorm or "aq" + which]), p["A" + which])
             .view(M, B, L, H, hd), rp(c, qpos))
    one = torch.zeros(M, B, L, H, 8, dtype=q.dtype, device=q.device)
    one[..., 0] = 1.0
    q = torch.cat([q, one], -1).reshape(M * B, L, H, hd + 8).transpose(1, 2)
    idx = qpos - shift
    full = torch.zeros(K.shape[0], H, n, hd + 8, dtype=q.dtype,
                       device=q.device)
    full[:, :, idx] = q
    o = F.scaled_dot_product_attention(full, K, V, is_causal=True,
                                       scale=hd ** -0.5)
    o = o[:, :, idx, :hd].transpose(1, 2).reshape(M, B, L, d)
    return mm(o, p["O" + which])


def attend_bank(c, p, s, qpos, Kb, Vb, a):
    """Attention experts of the bank: state s (M, B, W, d) at slot positions
    qpos (W,), expert ids a (M, B, W, K) -> outputs (M, B, W, K, d). Each
    expert owns a one-head lookup (Ab) and output (Ob); the past's match and
    content (Kb, Vb: one head) are shared, so K candidate experts run as K
    heads of one causal call. A slot sees positions before itself (shift 1)."""
    M, B, W, d = s.shape
    K, hd, A = a.shape[-1], c.hd, c.A
    n = Kb.shape[2]
    gat = use_gather(c, A * hd)
    xs = rms(s, p["aqb"])
    if gat:
        wa = pick(p["Ab"].view(M, d, A, hd).transpose(1, 2), a)  # (M,B,W,K,d,hd)
        q = torch.einsum("mbwd,mbwkdh->mbwkh", xs.to(wa.dtype)
                         if not torch.is_autocast_enabled() else xs, wa)
    else:
        qa = mm(xs, p["Ab"]).view(M, B, W, A, hd)
        q = torch.gather(qa, 3, a[..., None].expand(M, B, W, K, hd))
    q = rope(q, rp(c, qpos))                                 # (M,B,W,K,hd)
    one = torch.zeros(M, B, W, K, 8, dtype=q.dtype, device=q.device)
    one[..., 0] = 1.0
    q = torch.cat([q, one], -1).reshape(M * B, W, K, hd + 8).transpose(1, 2)
    idx = qpos - 1
    full = torch.zeros(M * B, K, n, hd + 8, dtype=q.dtype, device=q.device)
    full[:, :, idx] = q
    o = F.scaled_dot_product_attention(
        full, Kb.expand(M * B, K, n, hd + 8), Vb.expand(M * B, K, n, hd + 8),
        is_causal=True, scale=hd ** -0.5)
    o = o[:, :, idx, :hd].transpose(1, 2).reshape(M, B, W, K, hd)
    if gat:
        wo = pick(p["Ob"].view(M, A, hd, d), a)                  # (M,B,W,K,hd,d)
        return torch.einsum("mbwkh,mbwkhd->mbwkd", o.to(wo.dtype)
                            if not torch.is_autocast_enabled() else o, wo)
    # expert a's output matrix: place o in a's block of an A*hd vector
    oh = F.one_hot(a, A).to(o.dtype)                         # (M,B,W,K,A)
    big = (oh[..., None] * o[..., None, :]).reshape(M, B, W, K, A * hd)
    return mm(big, p["Ob"])


def head(p, s):
    """Next-byte logits, tied to the 256 byte rows."""
    return mm(rms(s, p["nf"]), p["emb"][:, :NB].transpose(1, 2))


def router(c, p, s, att=False):
    """Scores over [E experts, <stop>] (last index = stop). att=True (RB):
    also scores over the A attention experts, by their token rows."""
    r = swiglu(rms(s, p["nr"]), p["rg"], p["ru"], p["rd"])
    rows = torch.cat([p["emb"][:, NB:], p["stop"][:, None]], 1)  # (M, E+1, d)
    sc = mm(r, rows.transpose(1, 2))
    if att:
        return sc, mm(r, p["aemb"].transpose(1, 2))
    return sc


def bank_mask(c, sc, j):
    """banks > 1: pass j (0-based) may only score experts of bank j % banks
    (the <stop> column, if present, is kept)."""
    if c.banks == 1:
        return sc
    n = c.E // c.banks
    lo = (j % c.banks) * n
    i = torch.arange(sc.shape[-1], device=sc.device)
    keep = ((i >= lo) & (i < lo + n)) | (i >= c.E)
    return torch.where(keep, sc, torch.finfo(sc.dtype).min)


def soft_probs(c, sc):
    """Expert probabilities (..., E) from router scores (..., E+1): softmax
    over experts + <stop>, or over the experts alone with no_stop."""
    sc = up(sc)
    if c.no_stop:
        return torch.softmax(sc[..., :c.E], -1)
    return torch.softmax(sc, -1)[..., :c.E]


def soft_out(c, p, x, e, sc, act=None):
    """Soft-mode pass output: chosen expert(s) scaled by probability.
    e (M,B,W) the chain's expert (= top-1), sc router scores (bank-masked)."""
    pr = soft_probs(c, sc)
    if c.top > 1:
        pv, idx = pr.topk(c.top, -1)
        if c.weight == "full":
            pv = pv / pv.sum(-1, keepdim=True)
        eo = (experts(c, p, x, idx, act)
              * pv[..., None].to(x.dtype)).sum(-2)
    else:
        eo = experts(c, p, x, e[..., None], act)[..., 0, :]
        pe = torch.gather(pr, -1, e[..., None])
        if c.weight == "full":  # (clamp: unused slots may hold p = 0)
            pe = pe / pe.detach().clamp(min=1e-30)
        eo = eo * pe.to(eo.dtype)
    if c.zero_experts:
        eo = torch.zeros_like(eo)
    return eo, pr


def skip(c, p, s, x):
    if c.skip == "K0":
        return s
    if c.skip == "K1":
        return s * _w(p["gs"], s).to(s.dtype)
    z = mm(x, p["gw"]) + _w(p["gb"], x).to(x.dtype)
    return s * (torch.sigmoid(z) if c.skip == "K2" else F.silu(z))


def skip_gate(c, p, s):
    """Mean gate value (diagnostic)."""
    x = rms(s, p["ne"])
    if c.skip in ("K0",):
        return torch.ones(s.shape[0], device=s.device)
    if c.skip == "K1":
        return p["gs"].mean(-1)
    z = mm(x, p["gw"]) + _w(p["gb"], x).to(x.dtype)
    g = torch.sigmoid(z) if c.skip == "K2" else F.silu(z)
    return g.float().mean(dim=tuple(range(1, g.dim())))


def expert_hidden(c, p, x):
    """All experts' hidden units at once: (M, ..., E, h). Experts are tiny,
    so computing every one is cheaper than gathering their input weights."""
    a = F.silu(mm(x, p["xg"])) * mm(x, p["xu"])
    return a.view(*x.shape[:-1], c.E, c.h_exp)


def use_gather(c, width):
    return c.gather if c.gather is not None else width > 4096


def check_copy(n):
    """Per-byte weight copies past int32 indexing crash CUDA backward with an
    illegal address (wave 3h); fail with a clear message instead."""
    if n >= 2 ** 31:
        raise ValueError(f"per-byte expert weight copy of {n:,} numbers is "
                         "past int32 indexing; use --model-chunk or fewer "
                         "models, a smaller batch, or narrower experts")


def pick(W, e):
    """W (M, N, ...) per-model tables, e (M, ...) ids -> W[m, e[m, ...]]."""
    M = W.shape[0]
    check_copy(e.numel() * W[0, 0].numel())
    mi = torch.arange(M, device=e.device).view(M, *([1] * (e.dim() - 1)))
    return W[mi, e]


def experts(c, p, x, e, act=None):
    """MLP experts e (M, ..., K) on x (M, ..., d) -> (M, ..., K, d).
    Small bank: all hidden units at once (act may be passed in to reuse).
    Large bank: only the chosen experts' weights are gathered."""
    if not use_gather(c, c.E * c.h_exp):
        if act is None:
            act = expert_hidden(c, p, x)
        lead = act.shape[:-2]
        act5 = act.reshape(act.shape[0], -1, 1, *act.shape[-2:])
        e4 = e.reshape(e.shape[0], -1, 1, e.shape[-1])
        return expert_out(c, p, act5, e4).view(*lead, e.shape[-1], c.d)
    M, d, E, h = x.shape[0], c.d, c.E, c.h_exp
    wg = pick(p["xg"].view(M, d, E, h).transpose(1, 2), e)    # (M,...,K,d,h)
    wu = pick(p["xu"].view(M, d, E, h).transpose(1, 2), e)
    wd = pick(p["xd"].view(M, E, h, d), e)                    # (M,...,K,h,d)
    xx = x.unsqueeze(-2).to(wg.dtype) if not torch.is_autocast_enabled() \
        else x.unsqueeze(-2)
    a = F.silu(torch.einsum("...kd,...kdh->...kh", xx.expand(*e.shape, d), wg)) \
        * torch.einsum("...kd,...kdh->...kh", xx.expand(*e.shape, d), wu)
    return torch.einsum("...kh,...khd->...kd", a, wd)


def expert_out(c, p, act, e):
    """act (M, B, W, E, h), e (M, B, W, K) expert ids -> (M, B, W, K, d)."""
    M, B, W, E, h = act.shape
    Wd = p["xd"].view(M, E, h, c.d)
    if e.shape[-1] * h > E:
        # Few wide experts: per-byte weight copies would be (K h d) per byte
        # (4.5e9 numbers for 4 models at h 1080, past int32 indexing: CUDA
        # illegal address in backward). Run every expert's down-projection
        # (E d per byte) and pick the chosen outputs instead. Same math.
        out = torch.einsum("mbweh,mehd->mbwed", act, Wd.to(act.dtype))
        return torch.gather(out, 3, e[..., None].expand(*e.shape, c.d))
    a = torch.gather(act, 3, e[..., None].expand(*e.shape, h))  # (M,B,W,K,h)
    check_copy(e.numel() * h * c.d)
    off = torch.arange(M, device=e.device).view(M, 1, 1, 1) * E
    w = Wd.reshape(M * E, h, c.d)[(e + off).reshape(-1)]
    w = w.view(*e.shape, h, c.d).to(a.dtype)
    return torch.einsum("mbwkh,mbwkhd->mbwkd", a, w)


def ce(logits, y):
    """Per-item cross-entropy, logits (..., V), y (...)."""
    return F.cross_entropy(up(logits).reshape(-1, logits.shape[-1]),
                           y.reshape(-1), reduction="none").view(y.shape)


# ---------------------------------------------------------------- forward

def forward(c, p, hp, tok, valid, y, label_slots=None, gen=None, upto=None):
    """Full pass over fixed chains.
    tok, valid (M, B, W, S); y (M, B, W) next bytes; hp = per-model
    hyperparameters {P, k, nrand, margin} as (M,) tensors.
    label_slots: slots j whose candidates/labels are computed (None = all).
    Returns dict: byte loss per byte, candidate losses, labels, router
    scores, plus diagnostics."""
    M, B, W, S = tok.shape
    n = W * S
    dev = tok.device
    post = c.core == "post"
    u = token_level(p, tok, post).view(M, B, n, c.d)
    vflat = valid.reshape(M, B, n)
    K1, V1 = kv(c, p, u, vflat)
    bpos = torch.arange(W, device=dev) * S
    u0 = u.view(M, B, W, S, c.d)[:, :, :, 0]
    s = u0 + attend(c, p, u0, bpos, K1, V1)
    if post:
        s = core_post(c, p, s, lambda t: self_attn(c, p, t, "c"))
    has2, w2, qn2 = second_reader(c)
    if has2:
        u2 = u
        if c.ctx_slots:     # byte slots carry the core state for reader 2
            u2 = torch.cat([s[:, :, :, None],
                            u.view(M, B, W, S, c.d)[:, :, :, 1:]], 3
                           ).view(M, B, n, c.d)
        K2, V2 = kv(c, p, u2, vflat, "2") if w2 else (K1, V1)
    bank = c.reader == "RB"
    if bank:
        Kb, Vb = kv(c, p, u, vflat, "b")
    out = {"cand_loss": [], "labels": [], "scores": [], "cands": [],
           "lab_mask": [], "stop_loss": [], "states": [s], "force_mask": []}
    if label_slots is None:
        label_slots = range(c.P_max)
    Pm = hp["P"].view(M, 1, 1)
    deferred = []

    def label_step(j, cl, sl, cand, sc):
        """Labels of pass j from candidate losses cl (M,B,W,K) and the loss of
        stopping now sl (M,B,W)."""
        kmask = (torch.arange(c.k_max, device=dev).view(1, 1, 1, -1)
                 < hp["k"].view(M, 1, 1, 1))
        lab = label_rule(cl.detach(), sl.detach(), cand, kmask,
                         hp["margin"].view(M, 1, 1), c.E)
        fj = forced(hp, j)
        if fj is not None:  # forced pass: best candidate, never <stop>
            bi = torch.where(kmask, cl.detach(), float("inf")).argmin(-1)
            lab = torch.where(fj, torch.gather(cand, -1, bi[..., None])
                              [..., 0], lab)
        else:
            fj = torch.zeros_like(lab, dtype=torch.bool)
        out["force_mask"].append(fj)
        out["cand_loss"].append(torch.where(kmask, cl, 0.0))
        out["labels"].append(lab)
        out["scores"].append(sc)
        out["cands"].append(cand)
        out["lab_mask"].append(valid[..., j] & (j < Pm))
        out["stop_loss"].append(sl)
        out["kmask"] = kmask

    for j in range(c.P_max):
        if upto is not None and j >= upto:
            return out              # states[0..upto] computed; no losses
        if bank:
            s = bank_pass(c, p, hp, tok, valid, y, s, j, bpos, Kb, Vb, out,
                          label_slots, gen, Pm, dev)
            out["states"].append(s)
            continue
        x = rms(s, p["ne"])
        g = skip(c, p, s, x)
        act = (expert_hidden(c, p, x)
               if c.E and not use_gather(c, c.E * c.h_exp) else None)
        qpos = bpos + j + 1

        def finish(t, rep=0, pp=None, K2=K2 if has2 else None,
                   V2=V2 if has2 else None):
            """rep=0: one state per byte (M,B,W,d); rep=K: K candidate
            states per byte (M,B,W,K,d), folded into the batch axis.
            pp: parameters to use (detached copy for cand_detach)."""
            pp = p if pp is None else pp
            if not has2:
                return t
            if rep == 0:
                return t + attend(c, pp, t, qpos, K2, V2, w2, shift=1,
                                  qnorm=qn2)
            # candidates folded into the batch axis: (M, B, W, K, d)
            Kk = K2.view(M, B, *K2.shape[1:]).unsqueeze(2).expand(
                M, B, rep, *K2.shape[1:]).reshape(M * B * rep, *K2.shape[1:])
            Vk = V2.view(M, B, *V2.shape[1:]).unsqueeze(2).expand(
                M, B, rep, *V2.shape[1:]).reshape(M * B * rep, *V2.shape[1:])
            tt = t.permute(0, 1, 3, 2, 4).reshape(M, B * rep, W, c.d)
            o = attend(c, pp, tt, qpos, Kk, Vk, w2, shift=1, qnorm=qn2)
            return t + o.view(M, B, rep, W, c.d).permute(0, 1, 3, 2, 4)

        if c.mode == "router" and j in label_slots:
            if c.cand_detach:
                # only experts (and the router, through its labels) learn here
                pd = {n_: (t_ if n_ in ("xg", "xu", "xd") else t_.detach())
                      for n_, t_ in p.items()}
                sd_ = s.detach()
                xd_ = rms(sd_, pd["ne"])
                sc = router(c, p, sd_)
                cand = candidates(c, hp, sc.detach(), gen)
                actd = (expert_hidden(c, p, xd_)
                        if not use_gather(c, c.E * c.h_exp) else None)
                cs = finish(skip(c, pd, sd_, xd_)[..., None, :]
                            + experts(c, p, xd_, cand, actd),
                            rep=cand.shape[-1], pp=pd,
                            K2=K2.detach() if has2 else None,
                            V2=V2.detach() if has2 else None)
                pj = pd
            else:
                sc = router(c, p, s)                            # (M,B,W,E+1)
                cand = candidates(c, hp, sc.detach(), gen)      # (M,B,W,K)
                cs = finish(g[..., None, :] + experts(c, p, x, cand, act),
                            rep=cand.shape[-1])
                pj = p
            if c.cand_through_c:    # judged after the loop, through C
                deferred.append((j, cs, s, cand, sc, pj))
            else:
                label_step(j, ce(head(pj, cs), y[..., None].expand_as(cand)),
                           ce(head(p, s), y), cand, sc)
        # the chain itself: slot j+1's token if valid, else carry the state
        nv = valid[..., j + 1]
        if c.E:
            e = (tok[..., j + 1] - NB).clamp(0, c.E - 1)
            if c.mode == "soft":
                eo, pr = soft_out(c, p, x, e, bank_mask(c, router(c, p, s), j),
                                  act)
                lm = (valid[..., j] & (j < hp["P"].view(M, 1, 1))).to(pr.dtype)
                out.setdefault("soft", []).append((pr, e, nv, lm))
            else:
                eo = experts(c, p, x, e[..., None], act)[..., 0, :]
            sn = finish(g + eo)
            s = torch.where(nv[..., None], sn, s)
        out["states"].append(s)
    for j, cs, sj, cand, sc, pj in deferred:
        # through C: earlier bytes' final states (held fixed) as they are,
        # this byte's own state replaced by the candidate (or by stopping)
        sf = s.detach()
        cs = cs + c_counterfactual(c, pj, cs, sf)
        sj = sj + c_counterfactual(c, p, sj[..., None, :], sf)[..., 0, :]
        label_step(j, ce(head(pj, cs), y[..., None].expand_as(cand)),
                   ce(head(p, sj), y), cand, sc)
    if c.final_attn:
        s = s + self_attn(c, p, s, "f")
    out["byte_loss"] = ce(head(p, s), y)
    out["final"] = s
    return out


def bank_pass(c, p, hp, tok, valid, y, s, j, bpos, Kb, Vb, out, label_slots,
              gen, Pm, dev):
    """One pass with an attention bank (RB): state -> + attention expert a
    -> skip + MLP expert e. Labels in two stages: the best attention among
    k candidates (judged by the next-byte loss right after it), then the
    best MLP expert among k candidates on top of that attention, or <stop>
    if none beats stopping by the margin. Returns the chain's new state."""
    M = s.shape[0]
    qpos = bpos + j + 1
    if c.mode == "router" and j in label_slots:
        sc, sa = router(c, p, s, att=True)
        kmask = (torch.arange(c.k_max, device=dev).view(1, 1, 1, -1)
                 < hp["k"].view(M, 1, 1, 1))
        ya = y[..., None].expand(*y.shape, c.k_max)
        ca = candidates(c, hp, sa.detach(), gen, n=c.A, key="bias_a")
        cas = s[..., None, :] + attend_bank(c, p, s, qpos, Kb, Vb, ca)
        cla = ce(head(p, cas), ya)                               # (M,B,W,K)
        bi = torch.where(kmask, cla.detach(), float("inf")).argmin(-1)
        lab_a = torch.gather(ca, -1, bi[..., None])[..., 0]
        sstar = torch.gather(cas, 3, bi[..., None, None].expand(
            *bi.shape, 1, c.d))[..., 0, :]
        x = rms(sstar, p["ne"])
        g = skip(c, p, sstar, x)
        cand = candidates(c, hp, sc.detach(), gen)
        cs = g[..., None, :] + experts(c, p, x, cand)
        cl = ce(head(p, cs), ya)
        sl = ce(head(p, s), y)
        lab = label_rule(cl.detach(), sl.detach(), cand, kmask,
                         hp["margin"].view(M, 1, 1), c.E)
        out["cand_loss"].append(torch.where(kmask, 0.5 * (cl + cla), 0.0))
        out["labels"].append(lab)
        out["scores"].append(sc)
        out["cands"].append(cand)
        out["lab_mask"].append(valid[..., j] & (j < Pm))
        out["stop_loss"].append(sl)
        out["kmask"] = kmask
        out.setdefault("labels_a", []).append(lab_a)
        out.setdefault("scores_a", []).append(sa)
    nv = valid[..., j + 1]
    r = (tok[..., j + 1] - NB).clamp(min=0)
    e, a = r % c.E, (r // c.E).clamp(max=c.A - 1)
    sa_ = s + attend_bank(c, p, s, qpos, Kb, Vb, a[..., None])[..., 0, :]
    x = rms(sa_, p["ne"])
    sn = skip(c, p, sa_, x) + experts(c, p, x, e[..., None])[..., 0, :]
    return torch.where(nv[..., None], sn, s)


def offset(hp, key, sc):
    """Balancing offsets (loss-free load balancing, Wang et al. 2024): a
    per-model, per-expert number added to the router's scores only when
    CHOOSING an expert (never inside a loss). None when balancing is off."""
    b = hp.get(key) if hp is not None else None
    if b is None:
        return None
    # float32 on purpose: in bf16 an offset of 1 has steps of 0.008, which
    # swallows small updates and differs from the fp32 eval (Gemini review 3)
    return b.view(b.shape[0], *([1] * (sc.dim() - 2)), b.shape[-1]).float()


def choose(c, hp, sc, sa=None, nostop=None):
    """The router's own decision. Stop vs go uses the raw scores (argmax over
    experts + <stop>); WHICH expert uses the scores plus the offsets. With no
    offsets this is exactly argmax over [experts, <stop>].
    nostop (M,B,W) bool: forced passes, stop is not allowed there (the best
    expert is taken).
    Returns ch (E = stop) and the attention expert (0 without a bank)."""
    stop = sc.argmax(-1) == c.E
    if nostop is not None:
        stop = stop & ~nostop
    if c.no_stop:
        stop = torch.zeros_like(stop)
    b = offset(hp, "bias", sc)
    ch = torch.where(stop, c.E, (sc[..., :c.E].float() if b is None else
                                 sc[..., :c.E].float() + b).argmax(-1))
    if c.zero_experts:          # control: the pass token is always expert 0
        ch = torch.zeros_like(ch)
    if sa is None:
        return ch, torch.zeros_like(ch)
    ba = offset(hp, "bias_a", sa)
    return ch, (sa if ba is None else sa.float() + ba).argmax(-1)


def candidates(c, hp, sc, gen, n=None, key="bias"):
    """Router's top picks, the last nrand of each model's k replaced by
    random experts (exploration). Slots >= k are masked by the caller.
    n = number of choices (default the E MLP experts; c.A for attention)."""
    M, B, W, _ = sc.shape
    n = n or c.E
    b = offset(hp, key, sc[..., :n])
    top = (sc[..., :n] if b is None else sc[..., :n].float() + b).topk(
        min(c.k_max, n), -1).indices
    if top.shape[-1] < c.k_max:
        top = torch.cat([top, top[..., :1].expand(
            M, B, W, c.k_max - top.shape[-1])], -1)
    rnd = torch.randint(0, n, top.shape, device=sc.device, generator=gen)
    i = torch.arange(c.k_max, device=sc.device).view(1, 1, 1, -1)
    k = hp["k"].view(M, 1, 1, 1)
    is_rand = (i >= k - hp["nrand"].view(M, 1, 1, 1)) & (i < k)
    return torch.where(is_rand, rnd, top)


def forced(hp, j):
    """(M,B,W) bool: pass j of each byte is forced (no stop), or None.
    hp["force"] (M,B,W) = number of forced passes per byte (training only;
    eval_seq never forces)."""
    f = hp.get("force") if hp is not None else None
    return None if f is None else j < f


def label_rule(cl, sl, cand, kmask, margin, E):
    """Best candidate if it beats stopping now by more than margin, else
    <stop> (index E). cl (M,B,W,K) candidate losses, sl (M,B,W) stop loss."""
    cl = torch.where(kmask, cl, float("inf"))
    best, bi = cl.min(-1)
    exp = torch.gather(cand, -1, bi[..., None])[..., 0]
    return torch.where(best < sl - margin, exp, torch.full_like(exp, E))


@torch.no_grad()
def rollout(c, p, hp, x, y, gen=None):
    """Decide the chains for a batch of byte windows x (M, B, W) in P_max
    parallel rounds (round j fills slot j+1 for every byte at once, seeing
    earlier bytes' chains as far as decided). The ROUTER ALONE decides
    (argmax over experts + <stop>), exactly as at inference: y is never
    read. (2026-12-02 probe: chains picked by best-of-k carried the answer
    byte, train loss fell to 0.2 while honest val stayed above uniform.)
    Returns tok, valid."""
    M, B, W = x.shape
    S, dev = c.S, x.device
    tok = torch.zeros(M, B, W, S, dtype=torch.long, device=dev)
    valid = torch.zeros(M, B, W, S, dtype=torch.bool, device=dev)
    tok[..., 0], valid[..., 0] = x, True
    if c.mode == "random":
        r = torch.randint(0, c.E, (M, B, W, S - 1), device=dev, generator=gen)
        if c.A:
            r = r + c.E * torch.randint(0, c.A, (M, B, W, S - 1), device=dev,
                                        generator=gen)
        tok[..., 1:] = NB + r
        valid[..., 1:] = (torch.arange(1, S, device=dev).view(1, 1, 1, -1)
                          <= hp["P"].view(M, 1, 1, 1))
        return tok, valid
    if c.mode == "off":
        return tok, valid
    Pm = hp["P"].view(M, 1, 1)
    for j in range(c.P_max):
        o = forward(c, p, hp, tok, valid, x, label_slots=[], gen=gen,
                    upto=j)
        if c.reader == "RB":
            ch, cha = choose(c, hp, *router(c, p, o["states"][j], att=True))
        else:
            ch, cha = choose(c, hp, bank_mask(c, router(c, p, o["states"][j]),
                                              j), nostop=forced(hp, j))
        go = valid[..., j] & (j < Pm) & (ch < c.E)
        tok[..., j + 1] = torch.where(go, NB + ch + c.E * cha, tok[..., j + 1])
        valid[..., j + 1] = go
    return tok, valid


def losses(c, o):
    """Per-model training losses: byte + candidate + router (M,) each."""
    M = o["byte_loss"].shape[0]
    lb = o["byte_loss"].mean(dim=(1, 2))
    z = torch.zeros(M, device=lb.device)
    if o.get("soft"):
        # Switch balancing over the experts: E * sum_i f_i * P_i, f_i = share
        # of chain picks going to expert i, P_i = mean probability of expert
        # i over the bytes allowed to take this pass
        dt_ = o["soft"][0][0].dtype
        f = torch.zeros(M, c.E, device=lb.device, dtype=dt_)
        P = torch.zeros(M, c.E, device=lb.device, dtype=dt_)
        nf = torch.zeros(M, 1, device=lb.device, dtype=dt_)
        npos = torch.zeros(M, 1, device=lb.device, dtype=dt_)
        for pr, e, nv, lm in o["soft"]:
            f.scatter_add_(1, e.reshape(M, -1), nv.reshape(M, -1).to(dt_))
            nf += nv.reshape(M, -1).to(dt_).sum(1, keepdim=True)
            # shares among the experts only (Gemini review 6): pr comes from
            # a softmax that includes <stop>, so summing it raw made the loss
            # fall as stop's probability rose (all-stop = loss 0): the
            # balancing term itself pushed the router to stop
            pe = pr / pr.sum(-1, keepdim=True).clamp(min=1e-9)
            P += (pe * lm[..., None]).reshape(M, -1, c.E).sum(1)
            npos += lm.reshape(M, -1).sum(1, keepdim=True)
        bal = c.E * ((f / nf.clamp(min=1)) * (P / npos.clamp(min=1))).sum(1)
        return lb, z, c.soft_alpha * bal
    if not o["labels"]:
        return lb, z, z
    lm = torch.stack(o["lab_mask"], -1).float()                 # (M,B,W,P)
    cl = torch.stack(o["cand_loss"], -2)                        # (M,B,W,P,K)
    if c.winner_only:   # only the best tried candidate learns
        km = o["kmask"].unsqueeze(-2)                           # (M,1,1,1,K)
        per = torch.where(km, cl, float("inf")).min(-1).values  # (M,B,W,P)
        per = torch.where(lm > 0, per, 0.0)
    else:
        nk = o["kmask"].float().sum(-1)[..., None].clamp(min=1)  # (M,1,1,1)
        per = cl.sum(-1) / nk
    lc = (per * lm).sum(dim=(1, 2, 3)) / lm.sum(dim=(1, 2, 3)).clamp(min=1)
    sc = torch.stack(o["scores"], -2)                           # (M,B,W,P,E+1)
    if o.get("force_mask") and len(o["force_mask"]) == sc.shape[-2]:
        # forced passes: <stop> was not allowed, so it is no option in the
        # router loss either (forcing trains experts, it does not teach the
        # router that stopping is bad)
        fm = torch.stack(o["force_mask"], -1)                   # (M,B,W,P)
        is_stop = torch.arange(sc.shape[-1], device=sc.device) == c.E
        sc = torch.where(fm[..., None] & is_stop, torch.finfo(sc.dtype).min,
                         sc)
    lab = torch.stack(o["labels"], -1)
    lr_ = ce(sc, lab)
    if o.get("scores_a"):
        sa = torch.stack(o["scores_a"], -2)                     # (M,B,W,P,A)
        lr_ = lr_ + ce(sa, torch.stack(o["labels_a"], -1))
    lr_ = (lr_ * lm).sum(dim=(1, 2, 3)) / lm.sum(dim=(1, 2, 3)).clamp(min=1)
    return lb, lc, lr_


# ---------------------------------------------------------------- honest eval

@torch.no_grad()
def eval_seq(c, p, hp, x, y, forced=None, gen=None, hide_chains=False,
             trace=None):
    """Byte by byte, pass by pass, exactly as the model would run: the router
    alone picks each expert (argmax over experts + <stop>), keys of a slot
    exist only once it is decided. x, y (M, B, W).
    forced=(tok, valid) replays given chains instead (for tests).
    Returns per-byte loss (M,B,W), passes (M,B,W), expert counts (M,E+1).
    trace: a list; gets (byte b, pass j, experts run (M,B,top), go (M,B))
    for every pass (the experts whose weights a device would need)."""
    M, B, W = x.shape
    S, H, hd, d, dev = c.S, c.heads, c.hd, c.d, x.device
    n = W * S
    dt = up(p["emb"]).dtype
    caches = {}
    has2, w2, qn2 = second_reader(c)
    bank = c.reader == "RB"
    for w in ([""] + (["2"] if w2 else []) + (["b"] if bank else [])):
        Hw = p["B" + w].shape[-1] // hd
        caches[w] = (torch.zeros(M * B, Hw, n, hd + 8, device=dev, dtype=dt),
                     torch.zeros(M * B, Hw, n, hd + 8, device=dev, dtype=dt))
        caches[w][0][..., hd] = HB                   # every slot starts hidden

    sa_cache = {w: (torch.zeros(M * B, H, W, hd, device=dev, dtype=dt),
                    torch.zeros(M * B, H, W, hd, device=dev, dtype=dt))
                for w, on in (("c", c.core_attn), ("f", c.final_attn)) if on}

    def step_attn(xq, b, w):
        """Self-attention of byte b over bytes 0..b (A and C), step by step."""
        K, V = sa_cache[w]
        pos = torch.tensor([b], device=dev)
        xk = rms(xq, p["akv" + w])
        K[:, :, b] = rope(mm(xk, p["B" + w]).view(M, B, 1, H, hd), pos
                          )[:, :, 0].reshape(M * B, H, hd).to(dt)
        V[:, :, b] = mm(xk, p["C" + w]).view(M * B, H, hd).to(dt)
        q = rope(mm(rms(xq, p["aq" + w]), p["A" + w]).view(M, B, 1, H, hd),
                 pos)[:, :, 0].reshape(M * B, H, hd).to(dt)
        a = (torch.einsum("bhd,bhnd->bhn", q, K[:, :, :b + 1]) * hd ** -0.5
             ).softmax(-1)
        o = torch.einsum("bhn,bhnd->bhd", a, V[:, :, :b + 1])
        return mm(o.reshape(M, B, d).to(xq.dtype), p["O" + w])

    def put(pos, uu, live, only=None):
        for w, (K, V) in caches.items():
            if only is not None and w != only:
                continue
            Hw = K.shape[1]
            xx = rms(uu, p["akv" + w])
            k = rope(mm(xx, p["B" + w]).view(M, B, 1, Hw, hd),
                     rp(c, torch.tensor([pos], device=dev)))[:, :, 0]
            v = mm(xx, p["C" + w]).view(M, B, Hw, hd)
            lv = live.reshape(M * B, 1, 1)
            Kp, Vp = K[:, :, pos], V[:, :, pos]
            K[:, :, pos, :hd] = torch.where(lv, k.reshape(M * B, Hw, hd).to(dt),
                                            Kp[..., :hd])
            K[:, :, pos, hd] = torch.where(lv[..., 0], 0.0, Kp[..., hd])
            V[:, :, pos, :hd] = torch.where(lv, v.reshape(M * B, Hw, hd).to(dt),
                                            Vp[..., :hd])

    def look_bank(xq, pos, a, upto):
        K, V = caches["b"]
        wa = pick(p["Ab"].view(M, d, c.A, hd).transpose(1, 2), a)  # (M,B,d,hd)
        q = torch.einsum("mbd,mbdh->mbh", rms(xq, p["aqb"]).to(wa.dtype), wa)
        q = rope(q.view(M, B, 1, 1, hd), rp(c, torch.tensor([pos], device=dev)))
        q = q.reshape(M * B, hd).to(dt)
        sc = torch.einsum("bd,bnd->bn", q, K[:, 0, :upto + 1, :hd]) \
            * hd ** -0.5 + K[:, 0, :upto + 1, hd] * hd ** -0.5
        o = torch.einsum("bn,bnd->bd", sc.softmax(-1), V[:, 0, :upto + 1, :hd])
        Ow = p["Ob"].view(M, c.A, hd, d)[
            torch.arange(M, device=dev)[:, None], a]             # (M,B,hd,d)
        return torch.einsum("mbh,mbhd->mbd", o.view(M, B, hd).to(Ow.dtype),
                            Ow).to(xq.dtype)

    def look(xq, pos, w, upto, qn=None):
        K, V = caches[w]
        q = rope(mm(rms(xq, p[qn or "aq" + w]), p["A" + w]).view(M, B, 1, H, hd),
                 rp(c, torch.tensor([pos], device=dev)))[:, :, 0]
        q = q.reshape(M * B, H, hd).to(dt)
        sc = torch.einsum("bhd,bhnd->bhn", q, K[:, :, :upto + 1, :hd]) \
            * hd ** -0.5 + K[:, :, :upto + 1, hd] * hd ** -0.5
        a = sc.softmax(-1)
        o = torch.einsum("bhn,bhnd->bhd", a, V[:, :, :upto + 1, :hd])
        return mm(o.reshape(M, B, d).to(xq.dtype), p["O" + w])

    loss = torch.zeros(M, B, W, device=dev, dtype=dt)
    passes = torch.zeros(M, B, W, device=dev)
    counts = torch.zeros(M, max(c.E, 0) + 1 + c.A, device=dev)
    Pm = hp["P"].view(M, 1)
    allon = torch.ones(M, B, dtype=torch.bool, device=dev)
    for b in range(W):
        p0 = b * S
        u = token_level(p, x[:, :, b], c.core == "post")
        put(p0, u, allon)
        s = u + look(u, p0, "", p0)
        if c.core == "post":
            s = core_post(c, p, s, lambda t: step_attn(t, b, "c"))
        if c.ctx_slots:     # reader 2 reads the core state in the byte slot
            put(p0, s, allon, only="2")
        active = allon.clone()
        for j in range(1, c.S):
            a = torch.zeros(M, B, dtype=torch.long, device=dev)
            sc = None
            if forced is not None:
                go = forced[1][:, :, b, j] & active
                r = (forced[0][:, :, b, j] - NB).clamp(min=0)
                e = r % max(c.E, 1)
                if bank:
                    a = (r // c.E).clamp(max=c.A - 1)
            elif c.mode == "random":
                go = active & (j <= Pm)
                e = torch.randint(0, c.E, (M, B), device=dev, generator=gen)
                if bank:
                    a = torch.randint(0, c.A, (M, B), device=dev, generator=gen)
                counts.scatter_add_(1, torch.where(go, e, c.E),
                                    active.to(counts.dtype))
            else:
                if bank:
                    ch, a = choose(c, hp, *router(c, p, s, att=True))
                else:
                    sc = bank_mask(c, router(c, p, s), j - 1)
                    ch, _ = choose(c, hp, sc)
                go = active & (j <= Pm) & (ch < c.E)
                e = ch.clamp(max=c.E - 1)
                counts.scatter_add_(1, torch.where(go, ch, c.E),
                                    active.to(counts.dtype))
                if bank:
                    counts.scatter_add_(1, c.E + 1 + a, go.to(counts.dtype))
            if bank:
                s0 = s
                s = s + look_bank(s, p0 + j, a, p0 + j - 1)
            xx = rms(s, p["ne"])
            if c.mode == "soft":
                # reuse this pass's router scores (s has not changed: soft
                # mode has no attention bank); forced replays score here
                if sc is None:
                    sc = bank_mask(c, router(c, p, s), j - 1)
                eo, _ = soft_out(c, p, xx, e, sc)
                if trace is not None:
                    run = (soft_probs(c, sc).topk(c.top, -1).indices
                           if c.top > 1 else e[..., None])
                    trace.append((b, j, run, go))
            else:
                eo = experts(c, p, xx, e[..., None])[..., 0, :]
                if trace is not None:
                    trace.append((b, j, e[..., None], go))
            sn = skip(c, p, s, xx) + eo
            if has2:
                sn = sn + look(sn, p0 + j, w2, p0 + j - 1, qn2)
            put(p0 + j, token_level(p, NB + e + c.E * a, c.core == "post"), go)
            s = torch.where(go[..., None], sn, s0 if bank else s)
            passes[:, :, b] += go.float()
            active = go
        if c.final_attn:
            s = s + step_attn(s, b, "f")
        loss[:, :, b] = ce(head(p, s), y[:, :, b])
        if hide_chains:     # ablation: later bytes cannot see this chain
            for K_, V_ in caches.values():
                K_[:, :, p0 + 1:p0 + S, hd] = HB
                V_[:, :, p0 + 1:p0 + S] = 0
    return loss, passes, counts
