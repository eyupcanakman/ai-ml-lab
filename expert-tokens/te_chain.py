"""Chained tiny remote experts with a variable pass count (2026-12-11).

My goal: very small experts fetched over the network per token
(no cache, no prefetch, no reuse) beat a dense model of the same per-token
inference size (device weights + fetched weights). My design step
after wave 6: "dynamic passes so first experts will be routers of the next
ones".

Model: the wave-6 skeleton (embedding tied to the output, RMSNorm, causal
attention with RoPE, SwiGLU MLPs, final norm). Layers 0..L-2 run once (the
trunk). The last layer is a LOOP: every pass runs that layer's attention
(same weights every pass) and then picks `pk_heads x k` tiny experts with
product keys (te_pk.route) and adds their output to the state.

  pass t:  state += attention(state)                  (reads every earlier
                                                       token's pass-t state)
           router input per head = unit(R.state half)
                + a(t, head) * soft_unit(sum of gate x pointer rows of the
                  experts picked on pass t-1)          (experts route the
                                                       next pass)
           4 picks -> state += sum gate x expert(state)

Each expert row holds its SwiGLU weights (G d x h | U d x h | D h x d) in
one packed table `xb`, and (with pointers) a pointer row of pk_heads x dk
numbers in `xp` that steers all heads of the next pass. The key tables live
on the SERVER (keys_server): the device sends its router output and gets the
picked experts back in the same round trip, so they are not device weights.

Pass count: at least pmin passes, at most pmax. Training (my decisions):
  * every micro-batch draws its pass count T from {pmin..pmax} (the trainer
    stratifies the draw over the accumulated micro-batches) and is scored
    only after pass T: the expected loss is the uniform average of the loss
    after every allowed pass, with ONE output head per micro-batch;
  * every `ragged_every`-th micro-batch also draws a stop pass per token
    inside the gradient window; a stopped token's state is frozen, and later
    passes' attention reads the frozen state (inference with early stops);
  * gradient window: only the last `window` passes are differentiated
    (Geiping et al. 2025 backpropagate through the last 8 iterations). The
    window starts from trunk output + (earlier passes' updates held fixed),
    so the trunk gets a gradient every step, and the pointer rows of the
    last pass before the window keep their gradient.
Inference stops a token after pass t >= pmin when its top-1 probability
reaches a threshold (te_chain_eval.py); training never learns a stop.

Variants: dense_h > 0 puts a local MLP of that width in the loop instead of
experts (pmin = pmax = 1: the plain dense partner; pmin < pmax: the looped
dense control); pointers=False routes every pass from the state alone.
"""
import math
import zlib
from contextlib import nullcontext

import torch
import torch.nn.functional as F

import te_pk as K
from te_model import NB, ce, embed, mm, rms, swiglu, up

unit = K.unit


class Cfg:
    def __init__(self, d=64, heads=4, layers=4, h_mlp=160, C1=512, C2=512,
                 pk_heads=4, k=1, h_exp=2, dk=16, topn=8, dense_h=0,
                 bal=0.01, bal_stride=8, V=NB, W=256, pmin=4, pmax=32,
                 window=8, pointers=True, ragged_every=4, keys_server=True,
                 eval_P=0, rep_pen=0.0, gate="sigmoid", dyn_target=0.0, rep_decay=0.0,
                 bal_cand=False, gs_min=0.0, out_bias=False, pass_offset=False, head_bias=False,
                 key_spread=0.0, key_thr=0.97, att_experts=False, att_window=64,
                 pass_rot=False, **_):
        self.d, self.heads, self.hd = d, heads, d // heads
        self.layers, self.h_mlp, self.W, self.V = layers, h_mlp, W, V
        self.C1, self.C2, self.pk_heads, self.k = C1, C2, pk_heads, k
        self.h_exp, self.dk, self.topn = h_exp, dk, topn
        self.dense_h, self.bal, self.bal_stride = dense_h, bal, bal_stride
        self.pmin, self.pmax, self.window = pmin, pmax, window
        self.ragged_every, self.keys_server = ragged_every, bool(keys_server)
        # bal_cand: the balance loss's gradient reaches only each position's
        # top-n candidate key rows (2026-12-14: the full-softmax gradient
        # pulled every never-picked row toward the mean router output, and
        # ~77% of both key tables bunched onto one direction)
        # gs_min: the trainer clamps each head's gate scale to >= gs_min
        # after every step (2026-12-14: head 3's scale went negative and its
        # gate sat at 0.015 for good)
        self.bal_cand, self.gs_min = bool(bal_cand), float(gs_min)
        # out_bias: a learned per-token offset on the output logits (V
        # numbers on the device, no decay), so the token-frequency prior
        # needs no state dimensions (2026-12-14 reading: 7 of 64 dimensions
        # carry it, and the loop layer and router norm switch them off)
        self.out_bias = bool(out_bias)
        # pass_offset: a learned gate offset per pass and head (pmax x H
        # numbers, no decay, start 0) added to the gate score, so the gate
        # can fall with pass depth without the router lowering the key
        # scores (2026-12-15: gates fall 0.99 -> 0.45 over 32 passes, and
        # the only route to a lower gate was a lower score, i.e. keys
        # pushed away from the router outputs)
        self.pass_offset = bool(pass_offset)
        # head_bias: each head's query half gets a fixed direction of its own
        # (orthogonal across heads, not learned) times a learned strength per
        # key table (start 1), added before the unit scaling, so the heads
        # search different parts of the shared key tables (2026-12-15: all 4
        # heads' router slices read the same state direction, |cos|
        # 0.94-0.98, and their A queries point the same way)
        self.head_bias = bool(head_bias)
        # key_spread > 0: penalty on key-row pairs (same table) whose cosine
        # is above key_thr: key_spread * mean over rows of sum over other
        # rows of relu(cos - key_thr)^2, added to the balance term once per
        # micro-batch (2026-12-15: the language-loss gradient pulls key rows
        # into tight groups; freeing them with key eps 1e-20 took the used
        # A rows from ~1,800 to ~450 per head in 500 steps). key_thr 0.97 is
        # the 99th percentile of the nearest-row cosine of 2,048 random rows
        # in 8 dimensions, so ordinary spacing is not pushed.
        self.key_spread, self.key_thr = float(key_spread), float(key_thr)
        # att_experts (2026-12-16, my idea): every pass also picks
        # pk_heads experts from the SAME bank through a second router (qa,
        # gsa, gba[, gpa]) and uses each as a 2-wide attention head over the
        # last att_window tokens' expert inputs of this pass:
        #   look for a = x_l @ gate, match b_j = x_j @ up, content
        #   v_j = x_j @ gate, b_j rotated by (l - j) * ATT_SPEED[slot]
        #   (one rotating pair: slot 0 fast .. slot 3 slow), softmax over
        #   j in (l - att_window, l], output = gate weight * aso[slot] *
        #   (sum softmax * v) @ down. Runs before the MLP picks; fetch per
        #   pass doubles. aso: learned output scale per slot.
        self.att_experts, self.att_window = bool(att_experts), int(att_window)
        assert not self.att_experts or (k == 1 and not pointers
                                        and h_exp == 2 and gate == "sigmoid")
        # pass_rot: the expert input (both kinds) is rotated pair by pair by
        # pr * pass * PASS_SPEED[pair] (fixed speeds, 1 .. 1/32 rad per
        # pass), so one expert sees where it sits in the chain; pr is one
        # learned scale (a warm start sets it to 0: no change at first)
        self.pass_rot = bool(pass_rot)
        self.eval_P = eval_P or pmax
        # repeat penalty (gate-score units; inf = never re-pick): subtracted,
        # for picking only, from experts this token already picked in an
        # earlier pass or an earlier head of this pass
        self.rep_pen = float(rep_pen)
        # rep_decay > 0 (soft ban with decay): the penalty for an expert this
        # token used a passes ago is rep_pen * rep_decay ** (a - 1); an earlier
        # head of the same pass counts as a = 1. used then holds id * 64 + pass.
        self.rep_decay = float(rep_decay)
        assert not self.rep_decay or (0 < self.rep_decay < 1 and self.rep_pen
                                      and not math.isinf(self.rep_pen) and pmax <= 64)
        # gate shape; "relu" (ReMoE, Wang et al. ICLR 2025): gate =
        # max(0, scale * score + offset), a pick with gate 0 is not fetched.
        # dyn_target > 0: dynamic count, the k picks per head are candidate
        # slots, the open ones (gate > 0) are fetched, an L1 penalty with a
        # step-wise controlled coefficient keeps the average open slots per
        # token per pass at dyn_target, and each expert's pointer row has
        # one more number (count vote) added to the next pass's gate offset
        self.gate, self.dyn_target = gate, float(dyn_target)
        self.dyn = self.dyn_target > 0
        assert gate in ("sigmoid", "relu") and (not self.dyn or gate == "relu")
        assert 1 <= pmin <= pmax and pmin <= self.eval_P <= pmax
        assert dk % 2 == 0 and k <= min(topn, C1) * min(topn, C2)
        self.experts_on = not dense_h
        self.pointers = bool(pointers) and self.experts_on and pmax > 1
        self.votes = self.dyn and self.pointers
        self.E = C1 * C2 if self.experts_on else 0
        # te_train compatibility
        self.A = self.P_max = 0
        self.S = 1
        self.mode, self.reader, self.skip = "chain", "pk", "-"

    def marks(self):
        """Pass counts scored in every eval (loss after that many passes)."""
        return sorted({m for m in (self.pmin, 8, 16, self.eval_P)
                       if self.pmin <= m <= self.eval_P})

    def __repr__(self):
        kind = (f"dense loop MLP {self.dense_h}" if self.dense_h else
                f"experts C={self.C1}x{self.C2} heads={self.pk_heads} "
                f"k={self.k} h_exp={self.h_exp} dk={self.dk} topn={self.topn} "
                f"pointers={self.pointers} keys_server={self.keys_server}"
                + (f" repeat_penalty={self.rep_pen}" if self.rep_pen else "")
                + (f" decay={self.rep_decay}" if self.rep_decay else "")
                + (f" attention experts window {self.att_window}"
                   if self.att_experts else "")
                + (" pass rotation" if self.pass_rot else "")
                + (f" gate={self.gate}" if self.gate != "sigmoid" else "")
                + (f" dynamic count target {self.dyn_target:g} of "
                   f"{self.pk_heads * self.k} slots, votes={self.votes}"
                   if self.dyn else ""))
        return (f"ChainCfg(V={self.V} d={self.d} layers={self.layers} "
                f"mlp={self.h_mlp} {kind} passes {self.pmin}..{self.pmax} "
                f"window={self.window} ragged_every={self.ragged_every} "
                f"bal={self.bal}/{self.bal_stride} W={self.W} | device "
                f"{device_weights(self):,} fetched/pass "
                f"{fetch_per_pass(self):,} size at {self.pmin} passes "
                f"{inference_size(self, self.pmin):,}, at {self.pmax} "
                f"{inference_size(self, self.pmax):,}, bank "
                f"{bank_weights(self):,})")


def shapes(c):
    d, L = c.d, c.layers
    s = {"emb": (c.V, d), "nf": (d,)}
    if getattr(c, "out_bias", False):
        s["ob"] = (c.V,)
    for i in range(L):
        s.update({f"a{i}n": (d,), f"A{i}": (d, d), f"B{i}": (d, d),
                  f"C{i}": (d, d), f"O{i}": (d, d), f"m{i}n": (d,)})
        h = c.h_mlp if i < L - 1 else c.dense_h
        if h:
            s.update({f"m{i}g": (d, h), f"m{i}u": (d, h), f"m{i}d": (h, d)})
    if c.experts_on:
        H, dk = c.pk_heads, c.dk
        s.update({"q": (d, H * dk), "ka": (c.C1, dk // 2),
                  "kb": (c.C2, dk // 2), "gs": (H,),
                  "xb": (c.E, 3 * d * c.h_exp)})
        # gate offset: learned per head; dynamic count: one offset per
        # model moved by the count controller (no gradient)
        s.update({"cb": ()} if c.dyn else {"gb": (H,)})
        if getattr(c, "pass_offset", False):
            s["gp"] = (c.pmax, H)
        if getattr(c, "head_bias", False):
            s["hs"] = (2,)
        if getattr(c, "att_experts", False):
            s.update({"qa": (d, H * dk), "gsa": (H,), "gba": (H,),
                      "aso": (H,)})
            if getattr(c, "pass_offset", False):
                s["gpa"] = (c.pmax, H)
        if getattr(c, "pass_rot", False):
            s["pr"] = (1,)
        if c.pointers:
            s.update({"xp": (c.E, xp_width(c)), "pa": (c.pmax, H)})
    return s


def xp_width(c):
    """Pointer row: H * dk numbers, plus the count vote (dynamic count)."""
    return c.pk_heads * c.dk + (1 if c.votes else 0)


def is_expert(name):
    return name in ("xb", "xp")


def row_sparse(name):
    """Tables updated row by row (own step count per row): bank rows, and
    the per-pass pointer gains (a pass row gets gradient only when that
    pass is inside the gradient window)."""
    return name in ("xb", "xp", "pa")


def no_decay(name):
    """Unit-RMS key rows, gate scale/offset and pointer gains."""
    return name in ("ka", "kb", "gs", "gb", "pa", "cb", "ob", "gp", "hs",
                    "gsa", "gba", "gpa", "aso", "pr")


def count(c):
    return sum(math.prod(v) for v in shapes(c).values())


def bank_weights(c):
    return sum(math.prod(v) for n, v in shapes(c).items() if is_expert(n))


def key_weights(c):
    return sum(math.prod(v) for n, v in shapes(c).items() if n in ("ka", "kb"))


def device_weights(c):
    """Weights the device keeps: all but the bank (and the key tables when
    the server scores them)."""
    return count(c) - bank_weights(c) - (key_weights(c) if c.keys_server
                                         else 0)


def fetch_per_pass(c):
    """Fetched per token per pass (no cache): every pick brings its expert
    row and, with pointers, its pointer row (ids may repeat; counted as
    separate fetches, an upper bound)."""
    if not c.experts_on:
        return 0
    row = 3 * c.d * c.h_exp + (xp_width(c) if c.pointers else 0)
    # dynamic count: the target average of open slots (the eval script
    # reports the measured average)
    n = c.dyn_target if c.dyn else c.pk_heads * c.k
    if getattr(c, "att_experts", False):
        n = n * 2                      # attention picks fetch whole rows too
    return int(round(n * row))


def fetch_per_expert(c):
    """Fetched per open pick: expert row plus pointer row (with pointers)."""
    if not c.experts_on:
        return 0
    return 3 * c.d * c.h_exp + (xp_width(c) if c.pointers else 0)


def inference_size(c, passes):
    return device_weights(c) + passes * fetch_per_pass(c)


def init_params(c, seeds, device="cpu"):
    """te_pk rules (norms 1, embedding d^-0.5, input matrices fan-in^-0.5,
    output matrices half that, expert D by the live hidden width of one
    pass); gate scale 1 / offset 0 (= te_pk's gate at init); pointer rows
    std (picks per pass)^-0.5 so their gated sum starts near unit RMS;
    pointer gains start at 0.3 (= 1.5 tanh(raw)). Looped models scale the
    loop's output projections by 1/sqrt(average passes)."""
    M, out = len(seeds), {}
    d, hh = c.d, c.h_exp
    live = c.pk_heads * c.k * hh
    # loop outputs (attention O, expert D, looped MLP down) scaled by
    # 1/sqrt(average pass count), as deep stacks scale residual outputs by
    # depth; one-pass models keep the te_pk rules
    deep = (2 / (c.pmin + c.pmax)) ** 0.5 if c.pmax > 1 else 1.0
    Lp = c.layers - 1
    for name, shp in shapes(c).items():
        t = torch.empty((M,) + shp)
        for m, sd in enumerate(seeds):
            g = torch.Generator().manual_seed(sd * 1_000_003
                                              + zlib.crc32(name.encode()))
            if name in ("gb", "cb", "ob", "gp", "gba", "gpa"):
                t[m] = 0.0
            elif name == "gs" and c.gate == "relu":
                # max(0, 0.5 x ~1.8) ~ 0.9 for a fresh pick, near the sigmoid
                # gate's 0.86
                t[m] = 0.5
            elif name == "pr":
                t[m] = 1.0
            elif name == "pa":
                t[m] = math.atanh(0.3 / 1.5)
            elif len(shp) == 1:
                t[m] = 1.0
            elif name == "emb":
                t[m] = torch.randn(shp, generator=g) * d ** -0.5
            elif name in ("ka", "kb"):
                t[m] = torch.randn(shp, generator=g) * shp[-1] ** -0.5
            elif name == "xb":
                E = shp[0]
                t[m] = torch.cat([
                    torch.randn(E, d * hh, generator=g) * d ** -0.5,
                    torch.randn(E, d * hh, generator=g) * d ** -0.5,
                    torch.randn(E, hh * d, generator=g) * live ** -0.5 * deep],
                    -1)
            elif name == "xp":
                t[m] = torch.randn(shp, generator=g) * (c.pk_heads * c.k) ** -0.5
                if c.votes:
                    t[m][:, -1] = 0.0          # count votes start neutral
            else:
                outp = name.startswith("O") or (name.startswith("m")
                                                and name.endswith("d"))
                t[m] = torch.randn(shp, generator=g) * shp[0] ** -0.5 * \
                    (0.5 if outp else 1.0) * \
                    (deep if name in (f"O{Lp}", f"m{Lp}d") else 1.0)
        out[name] = t.to(device).requires_grad_(True)
    if c.dyn:
        calibrate_dyn(c, out, seeds)
    return out


GATE0 = 0.85     # mean gate of a fresh pick in the sigmoid / ReLU-4 arms


def calibrate_dyn(c, p, seeds, n=2048):
    """Dynamic count at init: the 12 candidate scores of a token sit close
    together (top picks of 262K combinations; sd 0.06 on the real bank), so
    with gate scale 0.5 an offset that closes 8 of 12 slots leaves the open
    gates at ~0.02 (measured), 40x below the other arms. Set the scale and
    the count offset per model so that at init dyn_target slots are open on
    average and an open slot's mean gate is GATE0, from the scores of n
    random router inputs (pass 1, no pointers)."""
    with torch.no_grad():
        gs, cb = p["gs"].clone(), p["cb"].clone()
        p["gs"].fill_(1.0)
        p["cb"].fill_(10.0)                   # all open: w = score + 10
        h = torch.stack([torch.randn(n, c.d, generator=torch.Generator(
            ).manual_seed(sd * 7919 + 17)) for sd in seeds]).to(p["q"].device)
        _, w, _ = route(c, p, h.to(p["q"].dtype), None, 0, want_bal=False)
        cv = w.float().reshape(len(seeds), -1) - 10.0       # raw scores
        Kp = c.pk_heads * c.k
        for m in range(len(seeds)):
            tau = torch.quantile(cv[m], 1 - c.dyn_target / Kp)
            exc = (cv[m] - tau)[cv[m] > tau].mean().clamp(min=1e-4)
            gs[m] = GATE0 / exc
            cb[m] = -gs[m, 0] * tau
        p["gs"].copy_(gs)
        p["cb"].copy_(cb)


_HEAD_DIRS = {}


def head_dirs(H, dh, device):
    """Fixed per-head query directions (H, dh) for the A and the B table:
    orthogonal across heads (needs H <= dh), unit RMS like the queries,
    the same on every machine (fixed seed, CPU QR)."""
    key = (H, dh, str(device))
    if key not in _HEAD_DIRS:
        assert H <= dh
        g = torch.Generator().manual_seed(20261215)
        out = []
        for _ in range(2):
            qm, _ = torch.linalg.qr(torch.randn(dh, dh, generator=g,
                                                dtype=torch.float64))
            out.append((qm[:, :H].T * dh ** 0.5).float().to(device))
        _HEAD_DIRS[key] = out
    return _HEAD_DIRS[key]


def key_spread_penalty(c, p):
    """(M,) penalty on near-duplicate key rows (see Cfg.key_spread)."""
    out = 0.0
    for name in ("ka", "kb"):
        k = up(p[name])
        u = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-12)
        cs = u @ u.transpose(-1, -2)
        eye = torch.eye(cs.shape[-1], dtype=torch.bool, device=cs.device)
        ex = torch.relu(cs.masked_fill(eye, -1.0) - c.key_thr)
        out = out + ex.pow(2).sum(-1).mean(-1)
    return c.key_spread * out


def soft_unit(x):
    """x scaled by 1/sqrt(mean(x^2) + 1): below unit RMS always, smooth at
    0 (unit() would divide by ~0 there). Keeps the pointer term bounded."""
    xf = up(x)
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1.0)
            ).to(x.dtype)


def bank_rows(p, name, M, E, row, flat):
    """te_pk.bank_rows, but a plain gather when no gradient is recorded (the
    passes before the gradient window), so the sparse sink only ever holds
    rows that get a backward.
    Under autocast, with a 16-bit copy of the bank in p["_<name>16"] (the
    trainer's --bank16) and no autograd path to the bank itself (sparse
    sink or no gradient), rows come from that copy: the expert matmuls
    round them to 16 bits anyway, so forward values and row gradients are
    unchanged and half the bytes move."""
    src = p[name]
    if (f"_{name}16" in p and torch.is_autocast_enabled()
            and (not torch.is_grad_enabled() or "_sink" in p)):
        src = p[f"_{name}16"]
    if not torch.is_grad_enabled():
        return src.detach().reshape(M * E, *row)[flat]
    if src is p[name]:
        return K.bank_rows(p, name, M, E, row, flat)
    sink, m0, anchor = p["_sink"]
    return K._BankRows.apply(anchor, src.reshape(M * E, *row), flat,
                             sink.setdefault(name, []), m0 * E)


def pick_dot(q, kt, r):
    """q (M, ..., H, dh) . kt[r] for picked rows r (M, ..., H, k) -> (M, ...,
    H, k) in fp32; kt (M, C, dh)."""
    M = q.shape[0]
    mi = torch.arange(M, device=r.device).view(M, *([1] * (r.dim() - 1)))
    rows = kt[mi, r]                                  # (M, ..., H, k, dh)
    return (up(q)[..., None, :] * up(rows)).sum(-1)


def repeat_pick(c, cand, cid, used, sc, t=0):
    """Top-k candidates per head under the repeat penalty. cand / cid
    (M, ..., H, n): candidate pair scores (selection units = gate score /
    sc) and their expert ids; used (M, ..., U) sorted ids this token picked
    in earlier passes, or None. Heads pick in order, so a later head also
    avoids what earlier heads of this pass took. Returns (M, ..., H, k)
    candidate indices."""
    if used is not None:
        lead = cid.shape[:-2]
        uf = used.reshape(-1, used.shape[-1]).contiguous()
        cf = cid.reshape(uf.shape[0], -1).contiguous()
        if c.rep_decay:
            # last (most recent) entry with this id: keys are id * 64 + pass
            pos = (torch.searchsorted(uf, cf * 64 + 63, right=True) - 1).clamp(min=0)
            got = uf.gather(-1, pos)
            hit = (torch.div(got, 64, rounding_mode="floor") == cf).view(cid.shape)
            age = (t - got % 64).view(cid.shape).clamp(min=1)
            pen = c.rep_pen * c.rep_decay ** (age.to(cand.dtype) - 1)
        else:
            pos = torch.searchsorted(uf, cf).clamp(max=uf.shape[-1] - 1)
            hit = (uf.gather(-1, pos) == cf).view(cid.shape)
    else:
        hit = torch.zeros(cid.shape, dtype=torch.bool, device=cid.device)
    if c.rep_decay and used is None:
        pen = torch.zeros(cid.shape, dtype=cand.dtype, device=cid.device)
    picked, cis = [], []
    for hd in range(cand.shape[-2]):
        hh, ch_ids = hit[..., hd, :], cid[..., hd, :]
        same = torch.zeros_like(hh)
        for prev in picked:
            same = same | (ch_ids[..., :, None] == prev[..., None, :]).any(-1)
        v = cand[..., hd, :]
        if c.rep_decay:
            ph = torch.where(same, torch.full_like(pen[..., hd, :], c.rep_pen),
                             torch.where(hh, pen[..., hd, :], 0))
            v = v - ph / sc
        elif math.isinf(c.rep_pen):
            hh = hh | same
            v = v.masked_fill(hh, float("-inf"))
        else:
            hh = hh | same
            v = v - hh.to(v.dtype) * (c.rep_pen / sc)
        ci = v.topk(c.k, -1)[1]
        cis.append(ci)
        picked.append(torch.gather(ch_ids, -1, ci))
    return torch.stack(cis, -2)


def route(c, p, h, ptr, t, act=None, want_bal=True, used=None, dyn=None):
    """te_pk.route with the previous pass's pointers mixed into the router
    input, a learned gate scale/offset per head, and the balance softmax on
    every bal_stride-th position (same loss in expectation). The balance
    loss counts running tokens only (act) and is skipped when unused."""
    lead = h.shape[:-1]
    M = h.shape[0]
    H, dk, n = c.pk_heads, c.dk, c.topn
    bshape = (M,) + (1,) * (len(lead) - 1) + (H, 1)
    q = mm(h, p["q"]).view(*lead, H, dk)
    q1, q2 = unit(q[..., :dk // 2]), unit(q[..., dk // 2:])
    if "hs" in p:
        b1, b2 = head_dirs(H, dk // 2, h.device)
        hs = up(p["hs"]).view((M,) + (1,) * len(lead) + (2,))
        q1 = unit(up(q1) + hs[..., 0:1] * b1).to(q1.dtype)
        q2 = unit(up(q2) + hs[..., 1:2] * b2).to(q2.dtype)
    off = None
    if ptr is not None and c.votes:
        # gated sum of the previous pass's count votes -> gate offset
        off, ptr = up(ptr[..., -1:]).view(*lead, 1, 1), ptr[..., :-1]
    if ptr is not None:
        a = (1.5 * torch.tanh(up(p["pa"][:, t]))).view(bshape)
        r = ptr.view(*lead, H, dk)
        q1 = unit(q1 + (a * up(soft_unit(r[..., :dk // 2]))).to(q1.dtype))
        q2 = unit(q2 + (a * up(soft_unit(r[..., dk // 2:]))).to(q2.dtype))
    ka, kb = unit(p["ka"]), unit(p["kb"])
    sc = (dk // 2) ** -1.0
    n1, n2 = min(n, c.C1), min(n, c.C2)
    table = ROUTER_BACKWARD == "table" and torch.is_grad_enabled()
    if table:
        # the gate's gradient through the full key-score tables (dense
        # matmuls; no scatter of picked key rows)
        s1g = torch.einsum("m...hk,mck->m...hc", q1, ka.to(q1.dtype))
        s2g = torch.einsum("m...hk,mck->m...hc", q2, kb.to(q2.dtype))
    with torch.no_grad():
        # selection only: the full key-score tables never enter the graph
        if table:
            s1, s2 = s1g.detach(), s2g.detach()
        else:
            s1 = torch.einsum("m...hk,mck->m...hc", q1, ka.to(q1.dtype))
            s2 = torch.einsum("m...hk,mck->m...hc", q2, kb.to(q2.dtype))
        v1, i1 = s1.topk(n1, -1)
        v2, i2 = s2.topk(n2, -1)
        cand = (v1[..., :, None] + v2[..., None, :]).flatten(-2)
        if c.rep_pen:
            cid = (i1[..., :, None] * c.C2 + i2[..., None, :]).flatten(-2)
            ci = repeat_pick(c, cand, cid, used, sc, t)
        else:
            ci = cand.topk(c.k, -1)[1]
        r1 = torch.gather(i1, -1, ci // n2)
        r2 = torch.gather(i2, -1, ci % n2)
        del s1, s2, v1, v2
    ids = r1 * c.C2 + r2
    # the gate's score, recomputed for the picks only (fp32): the gradient
    # reaches the router and both key rows exactly as through the tables
    if table:
        cv = (up(torch.gather(s1g, -1, r1)) + up(torch.gather(s2g, -1, r2))) * sc
        del s1g, s2g
    else:
        cv = (pick_dot(q1, ka, r1) + pick_dot(q2, kb, r2)) * sc
    z = up(cv) * up(p["gs"]).view(bshape)
    if not c.dyn:
        # dynamic count: the controller owns the shared offset (a learned
        # one drifts up against it; CPU test 2026-12-11)
        z = z + up(p["gb"]).view(bshape)
    if "gp" in p:
        z = z + up(p["gp"][:, t]).view(bshape)
    if off is not None:
        z = z + off
    if c.dyn:
        # count offset: moved by the trainer's controller, never by gradient
        z = z + up(p["cb"]).detach().view((M,) + (1,) * (z.dim() - 1))
    w = (torch.relu(z) if c.gate == "relu" else torch.sigmoid(z)).to(h.dtype)
    if PROBE is not None:
        PROBE(t, z, w, r1, r2)
    bal = torch.zeros(M, device=h.device)
    opn = (w > 0) if c.gate == "relu" else None
    if c.dyn and dyn is not None:
        # open-slot count for the controller; with L1 control (ReMoE) also
        # the L1 term (mean over running tokens of the summed gates)
        coef, acc = dyn.get("l1"), dyn["open"]
        per = up(w).sum((-1, -2)).reshape(M, -1)
        nop = opn.sum((-1, -2)).reshape(M, -1).float()
        if act is None:
            run = torch.full((M,), float(per.shape[1]), device=h.device)
            l1 = per.mean(1)
            op = nop.sum(1)
        else:
            am_ = act.reshape(M, -1).float()
            run = am_.sum(1)
            l1 = (per * am_).sum(1) / run.clamp(min=1)
            op = (nop * am_).sum(1)
        with torch.no_grad():
            acc[:, 0] += op
            acc[:, 1] += run
            # gate-score sum / square sum over the running tokens' slots:
            # the controller steps in units of their spread
            zf = z.detach().reshape(M, -1, z.shape[-2] * z.shape[-1])
            zm = torch.ones_like(zf[..., 0]) if act is None else am_
            acc[:, 2] += (zf.sum(-1) * zm).sum(1)
            acc[:, 3] += (zf.pow(2).sum(-1) * zm).sum(1)
        if want_bal and coef is not None:
            bal = bal + coef * l1
    if c.bal and want_bal:
        am = None if act is None else act.reshape(M, -1)
        for qh, kt, r_, C, ic in ((q1, ka, r1, c.C1, i1), (q2, kb, r2, c.C2, i2)):
            # its own small graph: every bal_stride-th position, all keys
            qs = qh.reshape(M, -1, H, dk // 2)[:, ::c.bal_stride]
            ss = torch.einsum("mnhk,mck->mnhc", qs, kt.to(qs.dtype)) * sc
            if c.bal_cand:
                icd = ic.reshape(M, -1, H, ic.shape[-1])[:, ::c.bal_stride]
                cm = torch.zeros(ss.shape, dtype=torch.bool, device=ss.device
                                 ).scatter_(-1, icd, True)
                ss = torch.where(cm, ss, ss.detach())
            sm = torch.softmax(up(ss), -1).mean(2)              # (M, n, C)
            rr = r_.reshape(M, math.prod(lead[1:]), -1)     # (M, pos, H*k)
            if am is None:
                pm = sm.mean(1)
                wt = torch.ones(rr.shape, device=h.device)
            else:
                wa = am[:, ::c.bal_stride].to(sm.dtype)
                pm = (sm * wa[..., None]).sum(1) / wa.sum(1, keepdim=True
                                                          ).clamp(min=1)
                wt = am[..., None].expand(rr.shape).float()
            if opn is not None:           # dynamic count: open slots only
                wt = wt * opn.reshape(rr.shape).float()
            f = torch.zeros(M, C, device=h.device)
            f.scatter_add_(1, rr.reshape(M, -1), wt.reshape(M, -1))
            f = f / f.sum(1, keepdim=True).clamp(min=1e-9)
            bal = bal + c.bal * C * (f.detach() * pm).sum(1)
    return ids.flatten(-2), w.flatten(-2), bal


def _scatter(act, vals, shape):
    """Put per-active-token rows back into a zero tensor of `shape`."""
    if act is None:
        return vals.view(shape)
    return vals.new_zeros(shape).index_put((act,), vals)


def remote(c, p, h, ids, w, act=None, need_ptr=True, ptr_grad=False,
           pact=None):
    """Picked experts of the ACTIVE tokens only (stopped tokens fetch
    nothing). h (M, B, L, d); ids/w (M, B, L, K); act (M, B, L) bool or
    None. Returns (expert output (M, B, L, d), gated pointer sum
    (M, B, L, H*dk) or None). Pointer rows are fetched for the tokens in
    pact (default act): a token that stops after this pass needs none.
    ptr_grad: build the pointer sum with a gradient even inside
    torch.no_grad (last pass before the window)."""
    M, E, d, hh = h.shape[0], c.E, c.d, c.h_exp
    Kp = ids.shape[-1]
    mi = torch.arange(M, device=ids.device).view(M, *([1] * (ids.dim() - 1)))
    gid = ids + mi * E
    if act is None:
        hs, gi, ws = h.reshape(-1, d), gid.reshape(-1, Kp), w.reshape(-1, Kp)
    else:
        hs, gi, ws = h[act], gid[act], w[act]
    N = hs.shape[0]
    flat = gi.reshape(-1)
    K.check_copy(flat.numel() * 3 * d * hh)
    rows = bank_rows(p, "xb", M, E, (3 * d * hh,), flat).view(N, Kp, -1)
    wg = rows[..., :d * hh].view(N, Kp, d, hh)
    wu = rows[..., d * hh:2 * d * hh].view(N, Kp, d, hh)
    wd = rows[..., 2 * d * hh:].view(N, Kp, hh, d)
    x = hs.unsqueeze(-2)
    if not torch.is_autocast_enabled():
        x = x.to(wg.dtype)
    xe = x.expand(N, Kp, d)
    a = F.silu(torch.einsum("nkd,nkdh->nkh", xe, wg)) * \
        torch.einsum("nkd,nkdh->nkh", xe, wu)
    a = a * ws[..., None].to(a.dtype)
    o = torch.einsum("nkh,nkhd->nd", a, wd)
    out = _scatter(act, o, h.shape[:-1] + (d,))
    nptr = None
    if c.pointers and need_ptr:
        if pact is None or pact is act:
            pact, pf, pw = act, flat, ws
        else:
            pf, pw = gid[pact].reshape(-1), w[pact]
        with torch.enable_grad() if ptr_grad else nullcontext():
            pr = bank_rows(p, "xp", M, E, (xp_width(c),), pf
                           ).view(pw.shape[0], Kp, -1)
            ps = (pw[..., None].to(pr.dtype) * pr).sum(1)
            nptr = _scatter(pact, ps, h.shape[:-1] + (ps.shape[-1],))
    return out, nptr


def remote_dyn(c, p, h, ids, w, act=None, need_ptr=True, ptr_grad=False,
               pact=None):
    """remote() for the dynamic count: only OPEN picks (gate > 0) of
    running tokens fetch their expert and pointer rows; outputs and pointer
    sums are added per token in fp32. Same returns as remote()."""
    M, E, d, hh = h.shape[0], c.E, c.d, c.h_exp
    Kp = ids.shape[-1]
    full = h.shape[:-1]
    Nt = math.prod(full)
    mi = torch.arange(M, device=ids.device).view(M, *([1] * (ids.dim() - 1)))
    gid = (ids + mi * E).reshape(Nt, Kp)
    wf = w.reshape(Nt, Kp)
    opn = wf > 0
    run = opn if act is None else opn & act.reshape(Nt, 1)
    tok, slot = run.nonzero(as_tuple=True)
    n = tok.numel()
    K.check_copy(n * 3 * d * hh)
    rows = bank_rows(p, "xb", M, E, (3 * d * hh,), gid[tok, slot]).view(
        n, 1, 3 * d * hh)
    wg = rows[..., :d * hh].view(n, 1, d, hh)
    wu = rows[..., d * hh:2 * d * hh].view(n, 1, d, hh)
    wd = rows[..., 2 * d * hh:].view(n, 1, hh, d)
    x = h.reshape(Nt, d)[tok].unsqueeze(-2)
    if not torch.is_autocast_enabled():
        x = x.to(wg.dtype)
    a = F.silu(torch.einsum("nkd,nkdh->nkh", x, wg)) * \
        torch.einsum("nkd,nkdh->nkh", x, wu)
    a = a * wf[tok, slot][:, None, None].to(a.dtype)
    o = up(torch.einsum("nkh,nkhd->nd", a, wd))
    out = torch.zeros(Nt, d, device=h.device, dtype=o.dtype
                      ).index_add(0, tok, o).view(*full, d)
    nptr = None
    if c.pointers and need_ptr:
        if pact is None or pact is act:
            ptk, psl = tok, slot
        else:
            ptk, psl = (opn & pact.reshape(Nt, 1)).nonzero(as_tuple=True)
        wid = xp_width(c)
        with torch.enable_grad() if ptr_grad else nullcontext():
            pr = bank_rows(p, "xp", M, E, (wid,), gid[ptk, psl])
            ps = up(wf[ptk, psl])[:, None].to(pr.dtype) * pr
            nptr = torch.zeros(Nt, wid, device=h.device, dtype=ps.dtype
                               ).index_add(0, ptk, ps).view(*full, wid)
    return out, nptr


def att_view(p):
    """The attention picks' router: same key tables and bank, own lookup
    (qa), gate scale / offset (gsa, gba) and per-pass offset (gpa)."""
    v = {n: t for n, t in p.items() if n not in ("q", "gs", "gb", "gp", "hs")}
    v.update(q=p["qa"], gs=p["gsa"], gb=p["gba"], _att=True)
    if "gpa" in p:
        v["gp"] = p["gpa"]
    return v


def pass_rotate(c, p, x, t):
    """x (M, ..., d) with each pair (2i, 2i+1) rotated by
    pr * t * 32 ** (-i / (d/2 - 1)) (fast pair 1 rad per pass, slowest
    1/32): the pass number as a position the experts can read."""
    if "pr" not in p or t == 0:
        return x
    M, d = x.shape[0], x.shape[-1]
    sp = 32.0 ** (-torch.arange(d // 2, device=x.device).float() / (d // 2 - 1))
    ang = up(p["pr"]).view((M,) + (1,) * (x.dim() - 1)) * (t * sp)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = up(x[..., 0::2]), up(x[..., 1::2])
    y = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    return y.flatten(-2).to(x.dtype)


def att_speeds(c, device):
    """Rotation speed of each attention slot (rad per token of distance):
    1 for slot 0 down to 1/att_window for the last slot."""
    H = c.pk_heads
    i = torch.arange(H, device=device).float()
    return float(c.att_window) ** (-i / max(1, H - 1))


def att_remote(c, p, x, ids, w, act=None):
    """Picked experts used as 2-wide attention heads (Cfg.att_experts).
    x (M, B, L, d): this pass's expert inputs of every token (stopped
    tokens included: active tokens still read them); ids / w (M, B, L, H)
    picks and gates (k = 1, slot = head). Only active tokens fetch and
    compute. Returns (M, B, L, d)."""
    M, B, L, d = x.shape
    E, hh, Wn = c.E, c.h_exp, c.att_window
    Kp = ids.shape[-1]
    mi = torch.arange(M, device=ids.device).view(M, 1, 1, 1)
    gid = ids + mi * E
    pos = torch.arange(L, device=x.device).view(1, 1, L).expand(M, B, L)
    sca = up(p["aso"]).view(M, 1, 1, Kp).expand(ids.shape)
    # window of the last Wn inputs ending at each token (zeros before 0)
    xw = F.pad(x, (0, 0, Wn - 1, 0)).unfold(2, Wn, 1)        # (M,B,L,d,Wn)
    if act is None:
        xs, gi, ws = x.reshape(-1, d), gid.reshape(-1, Kp), w.reshape(-1, Kp)
        xw_, ps, sa = xw.reshape(-1, d, Wn), pos.reshape(-1), sca.reshape(-1, Kp)
    else:
        xs, gi, ws, xw_, ps, sa = (x[act], gid[act], w[act], xw[act],
                                   pos[act], sca[act])
    N = xs.shape[0]
    flat = gi.reshape(-1)
    K.check_copy(flat.numel() * 3 * d * hh)
    rows = bank_rows(p, "xb", M, E, (3 * d * hh,), flat).view(N, Kp, -1)
    wg = rows[..., :d * hh].view(N, Kp, d, hh)
    wu = rows[..., d * hh:2 * d * hh].view(N, Kp, d, hh)
    wd = rows[..., 2 * d * hh:].view(N, Kp, hh, d)
    if not torch.is_autocast_enabled():
        xs, xw_ = xs.to(wg.dtype), xw_.to(wg.dtype)
    a = up(torch.einsum("nd,nkdh->nkh", xs, wg))              # look for
    b = up(torch.einsum("ndw,nkdh->nkwh", xw_, wu))           # match
    v = torch.einsum("ndw,nkdh->nkwh", xw_, wg)               # content
    dist = torch.arange(Wn - 1, -1, -1, device=x.device).float()   # l - j
    ang = att_speeds(c, x.device)[:, None] * dist[None]       # (K, Wn)
    cos, sin = ang.cos(), ang.sin()
    b0, b1 = b[..., 0], b[..., 1]
    br = torch.stack([b0 * cos - b1 * sin, b0 * sin + b1 * cos], -1)
    sc = (a[:, :, None, :] * br).sum(-1) * hh ** -0.5        # (N, K, Wn)
    ok = dist[None, :] <= ps[:, None].float()                 # j >= 0
    sc = sc.masked_fill(~ok[:, None, :], float("-inf"))
    sm = torch.softmax(sc, -1)
    o2 = (sm[..., None].to(v.dtype) * v).sum(2)               # (N, K, hh)
    o2 = o2 * (up(ws) * sa)[..., None].to(o2.dtype)
    o = torch.einsum("nkh,nkhd->nd", o2, wd)
    return _scatter(act, o, (M, B, L, d))


def rope_tables(L, hd, device, dtype):
    """cos/sin of te_model.rope for positions 0..L-1, computed once per
    forward (same values: angles in the dtype rope() uses)."""
    f = (10000.0 ** (-torch.arange(0, hd, 2, device=device).float() / hd)
         ).to(dtype)
    a = torch.arange(L, device=device).to(dtype)[:, None] * f[None]
    return a.cos()[:, None, :], a.sin()[:, None, :]


def rope_cs(x, cs):
    cos, sin = cs
    x1, x2 = up(x[..., 0::2]), up(x[..., 1::2])
    y = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)
    return y.flatten(-2).to(x.dtype)


def attention(c, p, i, x, cs):
    """te_pk.attention with precomputed RoPE tables."""
    M, B, L, d = x.shape
    H, hd = c.heads, c.hd
    h = rms(x, p[f"a{i}n"])
    q = rope_cs(mm(h, p[f"A{i}"]).view(M, B, L, H, hd), cs)
    k = rope_cs(mm(h, p[f"B{i}"]).view(M, B, L, H, hd), cs)
    v = mm(h, p[f"C{i}"]).view(M, B, L, H, hd)
    q, k, v = (t.reshape(M * B, L, H, hd).transpose(1, 2) for t in (q, k, v))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return mm(o.transpose(1, 2).reshape(M, B, L, d), p[f"O{i}"])


def trunk(c, p, x, cs):
    s = embed(p, x)
    for i in range(c.layers - 1):
        s = s + attention(c, p, i, s, cs)
        s = s + swiglu(rms(s, p[f"m{i}n"]), p[f"m{i}g"], p[f"m{i}u"],
                       p[f"m{i}d"])
    return s


def _with_bias(p, hn):
    """Output bias as one more input feature: hn gets a constant-1 column
    and the tied table a bias column, so every head path (plain or chunked)
    adds ob to the logits and its gradient reaches ob unchanged."""
    if "ob" not in p:
        return hn, p["emb"]
    one = torch.ones(*hn.shape[:-1], 1, device=hn.device, dtype=hn.dtype)
    W = torch.cat([p["emb"], p["ob"][..., None].to(p["emb"].dtype)], -1)
    return torch.cat([hn, one], -1), W


def head(c, p, s):
    hn, W = _with_bias(p, rms(s, p["nf"]))
    return mm(hn, W.transpose(1, 2))


class _HeadCE(torch.autograd.Function):
    """Per-token cross-entropy of the tied head, in token chunks: the full
    (tokens x vocab) logits are never stored. Forward keeps one number per
    token (log-sum-exp); backward recomputes each chunk's logits and forms
    softmax - one-hot (as in Cut Cross-Entropy, Wijmans et al. 2024, and
    Liger Kernel's fused linear cross-entropy). Matmuls follow the autocast
    state of the forward (custom_fwd / custom_bwd), like mm() + ce()."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, h, W, y, chunk):
        Wt = W.transpose(1, 2)
        lse, tgt = [], []
        for i in range(0, h.shape[1], chunk):
            lg = up(torch.bmm(h[:, i:i + chunk], Wt.to(h.dtype)
                              if not torch.is_autocast_enabled() else Wt))
            lse.append(torch.logsumexp(lg, -1))
            tgt.append(lg.gather(-1, y[:, i:i + chunk, None])[..., 0])
            del lg
        lse, tgt = torch.cat(lse, 1), torch.cat(tgt, 1)
        ctx.save_for_backward(h, W, y, lse)
        ctx.chunk = chunk
        return lse - tgt

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, g):
        h, W, y, lse = ctx.saved_tensors
        ac = torch.is_autocast_enabled()
        Wm = W if ac else W.to(h.dtype)
        gh = torch.empty_like(h)
        gW = torch.zeros(W.shape, device=W.device, dtype=up(W).dtype)
        for i in range(0, h.shape[1], ctx.chunk):
            hc = h[:, i:i + ctx.chunk]
            pr = torch.exp(up(torch.bmm(hc, Wm.transpose(1, 2)))
                           - lse[:, i:i + ctx.chunk, None])
            pr.scatter_add_(-1, y[:, i:i + ctx.chunk, None],
                            torch.full_like(pr[..., :1], -1.0))
            pr = pr * g[:, i:i + ctx.chunk, None].to(pr.dtype)
            gh[:, i:i + ctx.chunk] = torch.bmm(
                pr if ac else pr.to(h.dtype), Wm).to(h.dtype)
            gW += up(torch.bmm((pr if ac else pr.to(h.dtype)).transpose(1, 2),
                               hc)).to(gW.dtype)
            del pr
        return gh, gW.to(W.dtype), None, None


# speed-only switches (same math; set by te_train --head-chunk /
# --router-backward). Kaggle T4 2026-12-11: the chunked head was slower on
# the dense arm and the picked-score backward on the 84-pick arm.
HEAD_CHUNK = 8192            # 0 = plain head + loss (logits kept for backward)
ROUTER_BACKWARD = "picked"   # "table" = through the full key-score tables
# PROBE(t, z, w, r1, r2): measurement hook called in route() (te_keyprobe)
PROBE = None


def head_ce(c, p, s, y, chunk=None):
    """Per-token loss (M, ...) = ce(head(c, p, s), y), chunked over tokens
    (chunk 0 = plain, the logits stored for the backward)."""
    chunk = HEAD_CHUNK if chunk is None else chunk
    if chunk <= 0:
        return ce(head(c, p, s), y)
    M = s.shape[0]
    hn, W = _with_bias(p, rms(s, p["nf"]))
    out = _HeadCE.apply(hn.reshape(M, -1, hn.shape[-1]), W,
                        y.reshape(M, -1), chunk)
    return out.view(y.shape)


def one_pass(c, p, s, t, ptr, cs, act=None, aux=None, counts=None,
             need_ptr=True, ptr_grad=False, pact=None, used=None, dyn=None,
             att=None):
    """One pass of the loop layer. Returns (new state, pointer sum for the
    next pass or None, picked ids or None). Stopped tokens (act False) keep
    their state; the attention of active tokens still reads them.
    att: dict holding the attention picks' repeat history ("used"),
    updated here (Cfg.att_experts)."""
    i = c.layers - 1
    sn = s + attention(c, p, i, s, cs)
    hn = rms(sn, p[f"m{i}n"])
    if getattr(c, "att_experts", False):
        # attention experts first, then the MLP picks read the new state
        ida, wa, bala = route(c, att_view(p), hn, None, t, act,
                              want_bal=aux is not None,
                              used=None if att is None else att.get("used"))
        if aux is not None:
            aux.append(bala)
        sn = sn + att_remote(c, p, pass_rotate(c, p, hn, t), ida, wa,
                             act).to(sn.dtype)
        if att is not None and c.rep_pen:
            new = ida * 64 + t if c.rep_decay else ida
            u = att.get("used")
            att["used"] = (new if u is None else torch.cat([u, new], -1)
                           ).sort(-1)[0]
        hn = rms(sn, p[f"m{i}n"])
    ids = nptr = None
    if c.dense_h:
        sn = sn + swiglu(hn, p[f"m{i}g"], p[f"m{i}u"], p[f"m{i}d"])
    else:
        ids, w, bal = route(c, p, hn, ptr, t, act, want_bal=aux is not None,
                            used=used, dyn=dyn)
        if aux is not None:
            aux.append(bal)
        o, nptr = (remote_dyn if c.gate == "relu" else remote)(
            c, p, pass_rotate(c, p, hn, t), ids, w, act, need_ptr, ptr_grad,
            pact)
        sn = sn + o.to(sn.dtype)
        if c.gate == "relu":
            ids = ids.masked_fill(w == 0, -1)   # closed slots: not fetched
        if counts is not None:
            fl = ids if act is None else torch.where(act[..., None], ids, c.E)
            fl = fl.masked_fill(fl < 0, c.E)
            fl = fl.reshape(ids.shape[0], -1)
            counts.scatter_add_(1, fl, torch.ones_like(fl, dtype=counts.dtype))
    if act is not None:
        sn = torch.where(act[..., None], sn, s)
    return sn, nptr, ids


def loop(c, p, x, T, exits=None, window=0, aux=None, counts=None, stop=None,
         hook=None, dyn=None):
    """Trunk once, then up to T passes of the loop layer.
    exits (M, B, L): token runs passes 1..exits (frozen after).
    window > 0: gradient only through the last `window` passes.
    stop(t, s) -> (M, B, L) bool: tokens that stop after pass t+1 (eval).
    hook(t, s_before, s_after, ids, act): per-pass statistics (eval).
    Returns the final state."""
    cs = rope_tables(x.shape[-1], c.hd, x.device, up(p["emb"]).dtype)
    h0 = trunk(c, p, x, cs)
    s, ptr = h0, None
    start = max(0, T - window) if window else 0
    act = (torch.ones(x.shape, dtype=torch.bool, device=x.device)
           if stop is not None else None)
    # ragged micro-batch: every token runs passes 1..lo, so those passes
    # need no mask (a mask costs GPU-CPU waits for the gathers)
    lo = int(exits.min()) if exits is not None and stop is None else 0
    used = None                  # sorted ids each token picked so far
    att = {}                     # same for the attention picks
    for t in range(T):
        if exits is not None and t < lo:
            act = None
        elif exits is not None:
            act = (t < exits) if act is None or stop is None else \
                act & (t < exits)
        if 0 < start == t:
            # earlier passes' updates held fixed; trunk output keeps its path
            s = s.detach() + (h0 - h0.detach())
        grad = t >= start
        # tokens still running on the next pass (known when exits are given)
        if exits is None or t + 1 < lo:
            pact = None
        else:
            pact = (t + 1 < exits) if act is None else act & (t + 1 < exits)
        with nullcontext() if grad else torch.no_grad():
            sn, ptr, ids = one_pass(c, p, s, t, ptr, cs, act,
                                    aux if grad else None, counts,
                                    need_ptr=t < T - 1,
                                    ptr_grad=(t == start - 1), pact=pact,
                                    used=used, dyn=dyn, att=att)
        if c.rep_pen and ids is not None and t < T - 1:
            new = ids * 64 + t if c.rep_decay else ids
            used = (new if used is None else torch.cat([used, new], -1)
                    ).sort(-1)[0]
        if hook is not None:
            hook(t, s, sn, ids, act)
        s = sn
        if stop is not None and t + 1 >= c.pmin and t < T - 1:
            act = act & ~stop(t, s)
            if not bool(act.any()):
                break
    return s


# ------------------------------------------------ te_model-compatible API

def rollout(c, p, hp, x, y, gen=None):
    return x[..., None], torch.ones_like(x, dtype=torch.bool)[..., None]


def draw_exits(c, T, shape, device, gen=None):
    """Per-token stop passes for a ragged micro-batch: uniform inside the
    gradient window (so every token trains at least one pass) and >= pmin."""
    lo = max(c.pmin, T - (c.window or T) + 1)
    return torch.randint(lo, T + 1, shape, device=device, generator=gen)


def forward(c, p, hp, tok, valid, y, gen=None, **_):
    """Training pass. hp["T"] = pass count of this micro-batch (int),
    hp["ragged"] = draw a stop pass per token (bool)."""
    x = tok[..., 0]
    T_ = int(hp.get("T", c.pmax))
    exits = (draw_exits(c, T_, x.shape, x.device, gen)
             if hp.get("ragged") and T_ > c.pmin else None)
    aux = []
    # dynamic count: open-slot counter (M, 2) from the trainer, and with L1
    # control (ReMoE) its coefficient (M,), whose term rides in "balance";
    # the bias controller moves p["cb"] after the step
    dyn = ({"open": hp["open"], "l1": hp.get("l1")}
           if c.dyn and "open" in hp else None)
    s = loop(c, p, x, T_, exits=exits, window=c.window, aux=aux, dyn=dyn)
    bl = head_ce(c, p, s, y)
    bal = (torch.stack(aux).mean(0) if aux
           else torch.zeros(bl.shape[0], device=bl.device))
    if getattr(c, "key_spread", 0.0) > 0 and "ka" in p:
        bal = bal + key_spread_penalty(c, p).to(bal.dtype)
    return {"byte_loss": bl, "labels": [], "balance": bal}


def losses(c, o):
    lb = o["byte_loss"].mean(dim=(1, 2))
    return lb, torch.zeros_like(lb), o["balance"].to(lb.dtype)


@torch.no_grad()
def eval_seq(c, p, hp, x, y, forced=None, gen=None, **_):
    """Fixed eval_P passes for every token. Returns (loss after eval_P
    passes (M, B, W), zeros, pick counts (M, E+1), summed loss after each
    pass count in c.marks() (M, len(marks)))."""
    M = x.shape[0]
    marks = c.marks()
    counts = torch.zeros(M, c.E + 1, device=x.device)
    ext = torch.zeros(M, len(marks), device=x.device)
    last = {}

    def hook(t, s0, s1, ids, act):
        if t + 1 in marks:
            lt = head_ce(c, p, s1, y)
            ext[:, marks.index(t + 1)] = up(lt).sum(dim=(1, 2))
            last["l"] = lt

    loop(c, p, x, c.eval_P, counts=counts, hook=hook)
    loss = last["l"].to(up(p["emb"]).dtype)
    return loss, torch.zeros_like(loss), counts, ext


def skip_gate(c, p, s):
    return torch.ones(s.shape[0], device=s.device)
