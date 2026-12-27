"""Qwen3.5-35B-A3B for a browser: small pieces, a two-stage router, one
working set of pieces and one set of attention heads per document, 8 new
trainable experts per layer; one run that tests all of it (2026-10-19).
One run: target W = 64 with 50% heads on 80% of the rows,
8 new experts per layer).

Starts from the QWEN_PIECES result (qwen_pieces_s0.pt: trained attention,
shared experts, 1024-way piece router, unit order).

Pieces. Every expert's 512 units: the earlier run's 4 groups of 128, each
cut into 4 groups of 32 by balanced k-means on co-activation (as before,
inside each group of 128), so 16 pieces per expert, 4,096 per layer,
104,448 bytes each at 4 bits. A piece's output is the sum of its units'
contributions, so the 16 pieces add up to the expert exactly.

Router, two stages, per layer:
  stage 1: 264 rows (256 experts + 8 new) -> softmax -> top-4 parents,
           weights rescaled to sum to 1
  stage 2: each parent has 4 rows (one per old 128-unit group, from the
           trained 1024-way router) plus a low-rank part: a resident
           2048 -> 64 projection and a 64 x 16 table per parent (starts
           at 0). Score of piece f = row[f // 4] . x + proj(x) . table[:, f]
           -> softmax over the parent's 16 -> top-4, rescaled
  piece weight = parent weight x piece weight x a learned factor (starts
  at the trained one); 16 pieces per token = one old expert's bytes.
At step 0 the 4 pieces of a parent tie with their old group's score, so
each parent contributes its best old 128-unit group.

Working set (rows drawn "restricted", 80%). Per document and layer, in
one pass: every token's probability for each of the 4,224 pieces
(stage 1 x stage 2) is summed over the document's first `plen` tokens
(the prompt; plen drawn per row from 16 / 64 / 256); the W = 64 largest
form the set. After the prompt, every 256 tokens the set grows by 16: the
largest sums over the previous 256 tokens outside the set. Every token of
the document (prompt too) may only use pieces of its set; a parent with
none is not picked. No distillation loss on prompt tokens: their outputs
depend on later prompt tokens through the set.

Heads. Each layer's attention has 16 units (full attention: a query head;
linear attention: a key head with its 2 value heads). A resident scorer
(2048 -> 16, starts at 0) plus a term from the previous layer's picked
parents (a 64 x 16 table per parent, starts at 0) gives each token a gate
2 x sigmoid(score) per unit (1 at step 0). Restricted rows keep 8 units
per document: the largest mean scores over the prompt (+ a fixed
importance bias, so step 0 keeps the most important half); the others
are 0 for the whole document, so their state and cache are never read.

New experts. 8 per layer, copies of the 8 most used experts: gate and up
with 10% noise, down at 0 (output 0 at step 0), stage-1 row copied with
-0.5 bias, trained (rounded to 4 bits on the fly, straight through).

Loss per token = KL(teacher || student), on non-prompt tokens only
  + 0.1 x (stage-1 CE to the teacher's parent shares + stage-2 CE to the
    teacher's piece shares inside each parent; both within the set)
  + lambda x coverage: -log(stage-1 probability inside the set), restricted
    rows, after the prompt; lambda ramps 0 -> 0.02 over 30% of the tokens.
Teacher: the released model, top-8, all heads, bf16.

Arms (2026-10-21: every conversation pays for its download, so paired
arms, then continue the winner). Start from a QWEN_WS result
(--init with "perm16"). --vocab-ids: 65,536 kept output rows + each
document's prompt tokens, in training (student and teacher logits on those
rows only) and evals. Per-token gates are per head piece (32 output dims of
a unit): 2 x sigmoid(unit logit + piece logit), the piece logit starting at
0. --head-mode unit keeps whole units per document (round(16 x heads));
piece fills the same bytes with pieces by score, a unit's fixed part paid
once. Linear attention: RMS norm over each value head's kept dims only.
--split (linear attention): each value head becomes its own unit owning
half of its key head's comparison dims; the other half is scaled by r,
1 -> 0 over --split-ramp of the tokens (r = 1: the unsplit model).

Data: data_files.py positions (no repeats, held-out file never trained).
Resumable .part every 90 min.
    python qwen_ws.py --init qwen_pieces_s0.pt --out /content/qwen_ws_s0.pt
CPU checks: remote_experts/test_qwen_ws.py
"""
import argparse
import gc
import json
import math
import os
import random
import sys
import time
import types

# fewer fragmentation OOMs (set before torch touches CUDA)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import qwen_pieces as qp          # noqa: E402
import qwen_stage_a as qa
import rounding as rd         # noqa: E402

log = qa.log
FINE = 16               # pieces per expert
GROUPS = 4              # old 128-unit groups per expert
TOP_PARENTS, TOP_FINE = 4, 4
RANK = 64               # low-rank part of stage 2 and of the head tables
NEW = 8                 # new experts per layer
NEW_BIAS = -0.5
NEW_NOISE = 0.1
ALPHA, COVER, COVER_RAMP = 0.1, 0.02, 0.3
LR = {"base": 1e-5, "router": 1e-4, "scale": 1e-3, "new": 1e-4}
RESTRICT_SHARE = 0.8
PLENS = (16, 64, 256)
TARGET = {"W": 64, "grow": 16, "win": 256, "heads": 0.5,
          "head_mode": "unit"}
PIECE_W = 32            # head piece: 32 output dims of a unit (tiny: 4)


class R:
    """Switches and per-forward data read by the patched modules."""
    tok = None          # dict: docs, pos, plen, restricted, loss (N,)
    auto = None         # eval: {"W", "grow", "win", "heads", "kind"}
    train = False
    fq = False          # round old pieces to 4 bits on the fly
    bits = 4            # rounding of the new experts (straight through)
    pmethod = "rtn"     # rounding.py method of the old pieces on the fly
    new_off = False
    losses = {}
    head_term = {}      # layer -> (N, units) score term for layer + 1
    gate = {}           # layer -> (N, units) head gates
    gen = None          # generation state per layer
    next_pos = 0
    record = None       # layer -> list of (N, 16) piece ids (-1 = unused)
    heads_rec = None    # layer -> list of (rows, units) kept heads
    # training: discrete choices of each layer's first forward, replayed
    # when gradient checkpointing recomputes it. 2026-10-19 run crashed at
    # update ~70: a recompute picked other pieces (near-tie sums, the 4
    # sibling pieces of an old group start with equal scores) -> shapes
    # differed -> CheckpointError
    replay = None
    keep = {}           # layer -> (N, pieces) kept head pieces (0/1)
    split_r = 1.0       # split ramp: weight of a unit's other comparison dims
    split_mask = None   # (value heads, key dims) for the current layer
    split_calls = 0     # delta-rule calls that applied split_mask
    vocab = None        # kept output rows (ids) when training trimmed
    lm_rows = None      # output rows the head computes (None = all)
    ids = None          # eval: input ids of the current forward
    prompt_ids = None   # eval: (rows, plen) prompt tokens (vocab rows)
    full_norm = False       # diagnosis: the norm over all dims despite pieces
    top = None              # (parents, pieces per parent) per token
    held_hash = ()          # held-out text hashes (GPTQ calibration skips)
    mmlu = None             # MMLU-style held-out rows (mmlu_rows), or None


def blocks(model):
    return [ly.mlp for ly in model.model.layers]


# ---------------------------------------------------------------- split

def activation_stats(model, rows):
    """Released routing on calibration rows -> per layer: G (E, I, I)
    summed outer products of |unit activation| and expert pick counts."""
    import torch
    import torch.nn.functional as F
    bl = blocks(model)
    E, I2, H = bl[0].experts.gate_up_proj.shape
    I = I2 // 2
    k = bl[0].gate.top_k
    dev = bl[0].experts.gate_up_proj.device
    G = [torch.zeros(E, I, I, device=dev) for _ in bl]
    cnt = [torch.zeros(E, device=dev) for _ in bl]
    hooks = []
    for li, b in enumerate(bl):
        def pre(mod, args, li=li):
            x = args[0].reshape(-1, H)
            p = torch.softmax(F.linear(x, mod.gate.weight).float(), -1)
            idx = p.topk(k, -1).indices
            cnt[li] += torch.bincount(idx.reshape(-1), minlength=E).float()
            order, slot, C = qp.pad_dispatch(idx.reshape(-1), E)
            X = qp.padded(x, order, slot, k, E, C)
            h = torch.bmm(X, mod.experts.gate_up_proj.transpose(1, 2))
            h = (F.silu(h[..., :I]) * h[..., I:]).float().abs()
            G[li] += torch.bmm(h.transpose(1, 2), h)
        hooks.append(b.register_forward_pre_hook(pre))
    with torch.no_grad():
        for x in rows:
            model(input_ids=x)
    for hk in hooks:
        hk.remove()
    return G, cnt


def fine_perm(G, perm4):
    """Old order perm4 (E, I) (4 groups of I/4) -> order with every group
    cut into GROUPS..FINE: balanced k-means inside each old group."""
    import torch
    E, I = perm4.shape
    w4 = I // GROUPS
    sub = FINE // GROUPS
    p = perm4.to(G.device).long()
    out = []
    for c in range(GROUPS):
        u = p[:, c * w4:(c + 1) * w4]                          # (E, w4)
        Gs = torch.gather(torch.gather(G, 1, u[:, :, None].expand(
            E, w4, I)), 2, u[:, None, :].expand(E, w4, w4))
        a, _, _ = qp.balanced_kmeans(Gs, Pp=sub)
        o = torch.argsort(a * w4 + torch.arange(w4, device=a.device), -1)
        out.append(torch.gather(u, 1, o))
    return torch.cat(out, 1)


def regroup(blk, perm):
    """Fused experts -> gu (E, FINE, 2, w, H), dn (E, FINE, H, w)."""
    import torch
    from torch import nn
    ex = blk.experts
    W, D = ex.gate_up_proj.data, ex.down_proj.data
    E, I2, H = W.shape
    I = I2 // 2
    w = I // FINE
    idx = perm.to(W.device).long()
    ix = idx[..., None].expand(E, I, H)
    g = torch.gather(W[:, :I], 1, ix).view(E, FINE, w, H)
    u = torch.gather(W[:, I:], 1, ix).view(E, FINE, w, H)
    gu = torch.stack([g, u], 2)
    del g, u
    d = torch.gather(D, 2, idx[:, None, :].expand(E, H, I))
    dn = d.view(E, H, FINE, w).permute(0, 2, 1, 3).contiguous()
    del d, ex.gate_up_proj, ex.down_proj
    ex.gu = nn.Parameter(gu, requires_grad=False)
    ex.dn = nn.Parameter(dn, requires_grad=False)


# ---------------------------------------------------------------- heads

def attn_units(model):
    """-> per layer (module, output projection, units, columns per unit)."""
    return [(m, proj, n, w) for _, m, proj, n, w in qa.attn_parts(model)]


def unit_bytes(model, bits=4):
    """Per layer: bytes of one head unit at `bits` (its rows and output
    columns; one 2-byte scale per 128 weights), and of the always-on part
    (full attention: the shared match / content projections)."""
    out = []
    for (m, proj, n, w) in attn_units(model):
        # the head scorers (h_score, h_piece) are resident, not per unit
        tot = sum(p.numel() for nm, p in m.named_parameters()
                  if not nm.startswith("h_"))
        always = sum(p.numel() for nm, p in m.named_parameters()
                     if nm.startswith(("k_proj", "v_proj")))
        # conv kernels stay 16-bit (FMT)
        conv = sum(p.numel() for nm, p in m.named_parameters()
                   if nm.startswith("conv1d"))
        per = (tot - always - conv) / n
        b = lambda c: c * bits / 8 + c / 128 * 2           # noqa: E731
        out.append((b(per) + 2 * conv / n, b(always)))
    return out


def piece_importance(model, batches):
    """Mean length of each head piece's contribution (PIECE_W input
    columns of the output projection) to its layer's output, z-scored per
    layer (released model, like qa.importance for whole units)."""
    import torch
    parts = attn_units(model)
    sums = [None] * len(parts)
    count = [0]
    hooks = []
    for i, (m, proj, n, w) in enumerate(parts):
        def pre(mod, args, i=i, n=n, w=w):
            P = n * w // PIECE_W
            x = args[0].reshape(-1, P, PIECE_W).float()
            W = mod.weight.float().reshape(mod.weight.shape[0], P, PIECE_W)
            tot = torch.zeros(P, dtype=torch.float64, device=x.device)
            for c in range(0, x.shape[0], 256):
                y = torch.einsum("npc,opc->npo", x[c:c + 256], W)
                tot += y.norm(dim=-1).sum(0).double()
            sums[i] = tot if sums[i] is None else sums[i] + tot
        hooks.append(proj.register_forward_pre_hook(pre))
    with torch.no_grad():
        for x in batches:
            model(x)
            count[0] += x.numel()
    for h in hooks:
        h.remove()
    out = []
    for v in sums:
        v = (v / count[0]).float().cpu()
        out.append(((v - v.mean()) / v.std().clamp_min(1e-6)).tolist())
    return out


def install_heads(model, imp, pimp=None):
    """Unit scorer, piece scorer, importance biases, the two hooks per
    layer; linear attention: the norm over kept dims and the split hook."""
    import torch
    from torch import nn
    units = attn_units(model)
    for li, ((m, proj, n, w), ly) in enumerate(zip(units,
                                                   model.model.layers)):
        H = model.config.hidden_size
        dev = proj.weight.device
        dt = proj.weight.dtype
        P = w // PIECE_W
        m.h_score = nn.Linear(H, n, bias=True, device=dev, dtype=dt)
        nn.init.zeros_(m.h_score.weight)
        nn.init.zeros_(m.h_score.bias)
        m.h_piece = nn.Linear(H, n * P, bias=False, device=dev, dtype=dt)
        nn.init.zeros_(m.h_piece.weight)
        z = torch.tensor(imp[li], dtype=torch.float32)
        z = (z - z.mean()) / z.std().clamp_min(1e-6)
        m.register_buffer("h_imp", z.to(dev), persistent=False)
        pz = (torch.tensor(pimp[li], dtype=torch.float32) if pimp is not None
              else torch.zeros(n * P))
        m.register_buffer("p_imp", pz.to(dev), persistent=False)
        m.h_idx, m.h_n, m.h_w, m.h_P = li, n, w, P
        m.h_kind = "full" if hasattr(m, "q_proj") else "linear"
        m.split = 1
        m.register_forward_pre_hook(head_pre, with_kwargs=True)
        proj.register_forward_pre_hook(
            lambda mod, args, li=li, n=n, w=w: proj_pre(args, li, n, w))
        if m.h_kind == "linear":
            m.norm.forward = kept_norm(m)
            for name in ("chunk_gated_delta_rule",
                         "recurrent_gated_delta_rule"):
                if callable(getattr(m, name, None)):
                    setattr(m, name, split_wrap(getattr(m, name)))
    import sys as _s
    mod = _s.modules[type(units[0][0]).__module__]
    for name in ("torch_chunk_gated_delta_rule",
                 "torch_recurrent_gated_delta_rule"):
        if callable(getattr(mod, name, None)):
            setattr(mod, name, split_wrap(getattr(mod, name)))


def split_wrap(fn):
    """Delta-rule kernel with the current layer's split mask applied to
    the comparison vectors (query and key, after the per-value-head
    repeat): a unit's own dims x 1, its partner's dims x R.split_r."""
    if getattr(fn, "_ws_split", False):
        return fn

    def f(query, key, value, *args, **kwargs):
        M = R.split_mask
        if M is not None:
            R.split_calls += 1
            M = M.to(query.device, query.dtype)
            query, key = query * M, key * M
        return fn(query, key, value, *args, **kwargs)
    f._ws_split = True
    return f


def split_mask(m):
    """(value heads, key dims): value head v = per * j + t owns the t-th
    of `per` equal chunks of key head j's dims."""
    import torch
    nv, nk, dk = m.num_v_heads, m.num_k_heads, m.head_k_dim
    per = nv // nk
    c = dk // per
    M = torch.full((nv, dk), float(R.split_r))
    for v in range(nv):
        t = v % per
        M[v, t * c:(t + 1) * c] = 1.0
    return M


def kept_norm(m):
    """The gated RMS norm of a linear-attention layer over each value
    head's kept dims only (dropped pieces are never read); without kept
    pieces (teacher, no restriction) the module's own forward."""
    import torch
    import torch.nn.functional as F
    norm = m.norm
    orig = norm.forward

    def fwd(hidden_states, gate):
        keep = R.keep.get(m.h_idx)
        if keep is None or R.full_norm:
            return orig(hidden_states, gate)
        dt = hidden_states.dtype
        x = hidden_states.float()
        dv = x.shape[-1]
        mk = keep.to(x.dtype).reshape(-1, dv // PIECE_W).repeat_interleave(
            PIECE_W, -1)
        cnt = mk.sum(-1, keepdim=True)
        var = (x * x * mk).sum(-1, keepdim=True) / cnt.clamp_min(1)
        y = x * torch.rsqrt(var + norm.variance_epsilon) * mk
        y = norm.weight * y.to(dt)
        y = y * F.silu(gate.to(torch.float32))
        return y.to(dt)
    return fwd


def head_units(m, r=None):
    """-> (unit of each piece (pieces,), fixed bytes per unit (units,),
    bytes per piece), 4 bits with one 2-byte scale per 128 weights.
    Full attention: unit = query head, fixed = its comparison rows, piece =
    PIECE_W gate rows + PIECE_W output columns. Linear attention: unit =
    key head with its value heads (fixed = comparison rows of both kinds,
    their conv channels, the value heads' step/decay rows), piece = PIECE_W
    content rows, conv channels, z rows, output columns; split at r = 0:
    unit = value head with its own half of the comparison dims."""
    import torch
    r = R.split_r if r is None else r
    b = lambda c: c * 0.5 + c / 128 * 2                     # noqa: E731
    H = m.h_score.in_features
    NP = m.h_n * m.h_P
    if m.h_kind == "full":
        fixed = torch.full((m.h_n,), b(m.head_dim * H))
        return (torch.arange(NP) // m.h_P, fixed, b(2 * PIECE_W * H))
    K = m.conv_kernel_size
    dk, dv = m.head_k_dim, m.head_v_dim
    per = m.num_v_heads // m.num_k_heads
    # conv kernels 16-bit (FMT): 2 bytes per weight
    piece = b(3 * PIECE_W * H) + 2 * PIECE_W * K
    if m.split > 1 and r == 0:
        c = dk // per
        fixed = torch.full((m.num_v_heads,),
                           b(2 * c * H + 2 * H) + 2 * 2 * c * K + 4)
        return torch.arange(NP) // (dv // PIECE_W), fixed, piece
    fixed = torch.full((m.h_n,), b(2 * dk * H + 2 * per * H)
                       + 2 * 2 * dk * K + 4 * per)
    return torch.arange(NP) // m.h_P, fixed, piece


def fill_budget(score, m, frac):
    """(D, pieces) scores -> (D, pieces) 0/1: pieces in score order while
    the bytes (a unit's fixed part counted with its first piece) stay
    within frac of all the layer's head bytes."""
    import torch
    uop, fixed, pb = head_units(m)
    dev = score.device
    uop, fixed = uop.to(dev), fixed.to(dev)
    D, NP = score.shape
    budget = frac * (float(fixed.sum()) + NP * pb)
    order = score.argsort(-1, descending=True)
    u = uop[order]
    pos = torch.arange(NP, device=dev).expand(D, NP)
    first = torch.full((D, fixed.numel()), NP, device=dev,
                       dtype=torch.long).scatter_reduce(1, u, pos, "amin")
    is_first = first.gather(1, u) == pos
    cost = pb + fixed[u] * is_first
    ok = (cost.cumsum(-1) <= budget * (1 + 1e-9)).float()
    return torch.zeros(D, NP, device=dev).scatter(1, order, ok)


def head_pre(m, args, kwargs):
    """Per-piece gates and kept pieces for this layer (student only)."""
    import torch
    if qp.S.mode == "teacher" or R.tok is None:
        R.gate.pop(m.h_idx, None)
        R.keep.pop(m.h_idx, None)
        R.split_mask = None
        return None
    hs = kwargs.get("hidden_states", args[0] if args else None)
    B, T, H = hs.shape
    x = hs.reshape(-1, H)
    s = m.h_score(x).float()
    prev = R.head_term.get(m.h_idx - 1)
    if prev is not None and prev.shape[0] == s.shape[0]:
        s = s + prev
    sp = s.repeat_interleave(m.h_P, -1) + m.h_piece(x).float()
    gate = 2 * torch.sigmoid(sp)
    key = ("head", m.h_idx)
    if R.replay is not None and key in R.replay:
        keep = R.replay[key]
    else:
        keep = head_keep(m, s.detach(), sp.detach())
        if R.replay is not None:
            R.replay[key] = keep
    R.gate[m.h_idx] = gate * keep
    R.keep[m.h_idx] = keep
    R.split_mask = (split_mask(m) if m.h_kind == "linear" and m.split > 1
                    else None)
    return None


def head_keep(m, s, sp):
    """(N, pieces) 0/1: the document's kept head pieces (restricted
    tokens): whole units by mean prompt score + importance (unit mode), or
    pieces filled to the same bytes (piece mode)."""
    import torch
    tk = R.tok
    n, P = m.h_n, m.h_P
    N = s.shape[0]
    frac = tk.get("heads_full", tk["heads"]) if m.h_kind == "full" else (
        tk["heads"])
    keep = torch.ones(N, n * P, device=s.device)
    r = tk["restricted"]
    if frac >= 1 or not bool(r.any()):
        return keep
    g = R.gen.get(("h", m.h_idx)) if R.gen is not None else None
    if g is not None and N == 1:                    # decoding: stored set
        keep[0] = g
        return keep
    ri = r.nonzero().squeeze(1)
    ud, dd = torch.unique(tk["docs"][ri], return_inverse=True)
    pre = (tk["pos"][ri] < tk["plen"][ri]).float()
    c = s.new_zeros(len(ud)).index_add(0, dd, pre).clamp_min(1)
    if tk.get("head_mode", "unit") == "unit":
        k = max(1, round(n * frac))
        sm = s.new_zeros(len(ud), n).index_add(0, dd, s[ri] * pre[:, None])
        score = sm / c[:, None] + m.h_imp
        sel = torch.zeros_like(score).scatter_(
            1, score.topk(k, -1).indices, 1).repeat_interleave(P, -1)
    else:
        sm = sp.new_zeros(len(ud), n * P).index_add(0, dd,
                                                    sp[ri] * pre[:, None])
        sel = fill_budget(sm / c[:, None] + m.p_imp, m, frac)
    keep[ri] = sel[dd]
    if R.gen is not None:
        R.gen[("h", m.h_idx)] = sel[0].clone()
    if R.heads_rec is not None:
        R.heads_rec[m.h_idx].append(sel.bool().cpu())
    return keep


def proj_pre(args, li, n, w):
    g = R.gate.get(li)
    if g is None:
        return None
    y = args[0]
    sh = y.shape
    y = (y.reshape(-1, g.shape[1], PIECE_W) * g.to(y.dtype)[:, :, None]
         ).reshape(sh)
    return (y,) + tuple(args[1:])


# ---------------------------------------------------------------- router

def install(model, perm16, init, src_new, imp, pimp=None):
    """Regroup, routers (from `init` = the QWEN_PIECES result, or the
    released router), new experts, head hooks, patched MoE forward."""
    import torch
    from torch import nn
    bl = blocks(model)
    qp.S.k_teacher = bl[0].gate.top_k
    tw = init["train_weights"] if init else None
    for li, b in enumerate(bl):
        regroup(b, perm16[li])
        Wr = b.gate.weight.data
        E, H = Wr.shape
        b.register_buffer("t_router", Wr.clone(), persistent=False)
        if tw is not None:
            rows = tw[f"{li}.router"].to(Wr.device, Wr.dtype).view(
                E, GROUPS, H)
            scale = float(tw[f"{li}.scale"])
        else:
            rows = Wr[:, None].expand(E, GROUPS, H).clone()
            scale = float(TOP_FINE)
        src = src_new[li].to(Wr.device).long()
        dev, dt = Wr.device, Wr.dtype
        Pn = E + NEW
        b.E, b.En, b.idx = E, NEW, li
        b.coarse = nn.Parameter(torch.cat([rows, rows[src]]).contiguous())
        r1 = rows.float().mean(1)               # one row per parent
        b.r1 = nn.Parameter(torch.cat([r1, r1[src]]).to(dt).contiguous())
        bias = torch.zeros(Pn, device=dev)
        bias[E:] = NEW_BIAS
        b.r1_bias = nn.Parameter(bias)
        g = torch.Generator(device="cpu").manual_seed(1234 + li)
        b.proj = nn.Parameter((torch.randn(RANK, H, generator=g)
                               / math.sqrt(H)).to(dev, dt))
        b.T = nn.Parameter(torch.zeros(Pn, RANK, FINE, device=dev))
        n_units = attn_units(model)[min(li + 1, len(bl) - 1)][2]
        b.HT = nn.Parameter(torch.zeros(Pn, RANK, n_units, device=dev))
        b.scale = nn.Parameter(torch.tensor(scale, device=dev))
        ex = b.experts
        gu = ex.gu.data[src].clone()
        std = gu.float().std()
        gu = (gu.float() + NEW_NOISE * std * torch.randn(
            gu.shape, generator=g).to(dev)).to(dt)
        b.new_gu = nn.Parameter(gu)
        b.new_dn = nn.Parameter(torch.zeros_like(ex.dn.data[src]))
        b.t_ids = b.t_c = None
        b.next = None
        del b.gate.weight
        b.forward = types.MethodType(moe_forward, b)
        gc.collect()
        if Wr.is_cuda:
            torch.cuda.empty_cache()
    for b, nb in zip(bl, bl[1:]):
        b.next = [nb]
    install_heads(model, imp, pimp)
    install_rows(model)
    # tokens of each forward: set by the trainer, or derived here in evals
    model.model.register_forward_pre_hook(prepare_tokens, with_kwargs=True)


def install_rows(model):
    """The output head computes only R.lm_rows when set (training with
    the trimmed vocabulary: the logits are those rows' columns)."""
    import torch.nn.functional as F
    lm = model.lm_head
    orig = lm.forward

    def fwd(h):
        if R.lm_rows is None:
            return orig(h)
        return F.linear(h, lm.weight[R.lm_rows])
    lm.forward = fwd


def vocab_rows(x, tk, kept):
    """Training rows: the kept ids, then every prompt token of the batch
    outside them -> (rows (U,), (B*T, U - len(kept)) additive mask on the
    extra columns: -1e9 on a prompt row of another document)."""
    import torch
    ids = x.reshape(-1)
    pre = tk["pos"] < tk["plen"]
    pid, pdoc = ids[pre], tk["docs"][pre]
    out = ~torch.isin(pid, kept)
    extra, inv = torch.unique(pid[out], return_inverse=True)
    rows = torch.cat([kept, extra])
    nd = int(tk["docs"].max()) + 1
    ok = torch.zeros(nd, extra.numel(), dtype=torch.bool, device=x.device)
    ok[pdoc[out], inv] = True
    return rows, (~ok[tk["docs"]]).float() * -1e9


def prepare_tokens(mod, args, kwargs):
    """Eval: token positions, prompt length and the set mode from the
    input shape (R.auto); training sets R.tok itself."""
    import torch
    a = R.auto
    if a is None:
        return None
    ids = kwargs.get("input_ids", args[0] if args else None)
    B, T = ids.shape
    dev = ids.device
    kind = a["kind"]
    hf = a.get("heads_full", a["heads"])
    restricted = a["W"] is not None or a["heads"] < 1 or hf < 1
    cap = a.get("lp_cap") or 256        # tokens the picker reads (prompt)
    if kind == "gen" and restricted:
        # unrestricted generation needs no state and may run batched
        assert B == 1, "generation with a working set runs one row at a time"
        if T > 1 or not R.gen:
            R.gen = {}
            pos = torch.arange(T, device=dev)
            R.gen_plen = min(cap, T)
            R.next_pos = T
        else:
            pos = torch.tensor([R.next_pos], device=dev)
            R.next_pos += 1
        plen = torch.full((T,), R.gen_plen, device=dev)
    else:
        R.gen = None
        lp = a.get("lp") or (256 if kind == "held"
                             else min(cap, max(1, T - 16)))
        pos = torch.arange(T, device=dev).repeat(B)
        plen = torch.full((B * T,), lp, device=dev)
    docs = torch.arange(B, device=dev).repeat_interleave(T)
    R.tok = {"docs": docs, "pos": pos.reshape(-1), "plen": plen,
             "restricted": torch.full((B * T,), restricted, device=dev),
             "W": a["W"], "grow": a["grow"], "win": a["win"],
             "heads": a["heads"], "heads_full": hf,
             "head_mode": a.get("head_mode", "unit")}
    R.head_term = {}
    R.ids = ids
    if T > 1:                   # prompt rows of the trimmed vocabulary
        R.prompt_ids = ids[:, :int(plen[0])]
    return None


def topk_mask(s, k):
    import torch
    m = torch.zeros_like(s, dtype=torch.bool)
    k = min(k, s.shape[-1])
    return m.scatter_(-1, s.topk(k, -1).indices, True)


def build_allowed(joint, tk):
    """joint (N, nf) piece probabilities (no gradient) -> (N, nf) bool:
    the pieces each token may use (see the module notes)."""
    import torch
    N, nf = joint.shape
    allowed = torch.ones(N, nf, dtype=torch.bool, device=joint.device)
    r = tk["restricted"]
    if tk["W"] is None or not bool(r.any()):
        return allowed
    W, grow, win = tk["W"], tk["grow"], tk["win"]
    ri = r.nonzero().squeeze(1)
    ud, dd = torch.unique(tk["docs"][ri], return_inverse=True)
    D = len(ud)
    jp = joint[ri]
    ps, pl = tk["pos"][ri], tk["plen"][ri]
    pre = ps < pl
    s0 = jp.new_zeros(D, nf).index_add(0, dd[pre], jp[pre])
    sets = [topk_mask(s0, W)]
    wk = torch.where(pre, torch.full_like(ps, -1), (ps - pl) // win)
    K = int(wk.max()) + 1 if bool((~pre).any()) else 0
    for k in range(1, K):
        sel = wk == k - 1
        sk = jp.new_zeros(D, nf).index_add(0, dd[sel], jp[sel])
        sk = sk.masked_fill(sets[-1], -1.0)
        add = topk_mask(sk, grow) & (sk > 0)
        sets.append(sets[-1] | add)
    st = torch.stack(sets)
    allowed[ri] = st[wk.clamp_min(0), dd]
    if R.gen is not None:                       # prefill: keep the state
        last = max(K - 1, 0)
        acc = jp.new_zeros(nf)
        if K > 0:
            acc = jp[wk == K - 1].sum(0)
        R.gen.setdefault("layers", {})[R.cur_layer] = {
            "set": st[last, 0].clone(), "acc": acc, "win": last}
    return allowed


def decode_allowed(joint, li):
    """One generated token: grow the set at a window change, then add
    this token's probabilities to the window sum."""
    tk = R.tok
    st = R.gen["layers"][li]
    p = int(tk["pos"][0])
    pl = int(tk["plen"][0])
    if p >= pl:
        k = (p - pl) // tk["win"]
        if k > st["win"]:
            sk = st["acc"].masked_fill(st["set"], -1.0)
            add = topk_mask(sk[None], tk["grow"])[0] & (sk > 0)
            st["set"] = st["set"] | add
            st["acc"] = st["acc"] * 0
            st["win"] = k
        st["acc"] = st["acc"] + joint[0]
    return st["set"][None]


def moe_forward(self, hidden_states):
    import torch
    B, T, H = hidden_states.shape
    x = hidden_states.reshape(-1, H)
    shared = (torch.sigmoid(self.shared_expert_gate(x))
              * self.shared_expert(x))
    if qp.S.mode == "teacher":
        y = qp.teacher_moe(self, x)
    else:
        y = student_moe(self, x)
    return (y + shared).view(B, T, H)


def stage2_logits(blk, C, z, ip):
    """Stage-2 scores of the parents ip (N, j) -> (N, j, FINE)."""
    import torch
    N, j = ip.shape
    rows = C.gather(1, ip[..., None].expand(N, j, GROUPS))
    low = torch.einsum("nk,njkf->njf", z, blk.T[ip].float())
    return rows.repeat_interleave(FINE // GROUPS, -1) + low


def new_pieces(blk):
    """New experts' pieces rounded to R.bits, straight through."""
    import torch
    En, F_, _, w, H = blk.new_gu.shape
    gu = blk.new_gu.view(En * F_, 2 * w, H)
    dn = blk.new_dn.view(En * F_, H, w)
    with torch.no_grad():
        qg = qp.fake_quant(gu, bits=R.bits) - gu
        qd = qp.fake_quant(dn, bits=R.bits) - dn
    return gu + qg, dn + qd


def student_moe(blk, x):
    import torch
    import torch.nn.functional as F
    N, H = x.shape
    E, Pn = blk.E, blk.E + blk.En
    nf = Pn * FINE
    R.cur_layer = blk.idx
    tk = R.tok
    l1 = F.linear(x, blk.r1).float() + blk.r1_bias
    C = F.linear(x, blk.coarse.view(-1, H)).float().view(N, Pn, GROUPS)
    z = F.linear(x, blk.proj).float()
    parent_ok = torch.ones(N, Pn, dtype=torch.bool, device=x.device)
    if R.new_off:
        parent_ok[:, E:] = False
    allowed = None
    need_set = (tk is not None and tk["W"] is not None
                and bool(tk["restricted"].any()))
    rk = ("moe", blk.idx)
    cached = R.replay.get(rk) if R.replay is not None else None
    if need_set and cached is not None:
        allowed = cached["allowed"]
        parent_ok = parent_ok & allowed.view(-1, Pn, FINE).any(-1)
    elif need_set:
        with torch.no_grad():
            p1 = torch.softmax(l1.masked_fill(~parent_ok, -1e9), -1)
            l2a = (C.repeat_interleave(FINE // GROUPS, -1)
                   + torch.einsum("nk,pkf->npf", z, blk.T.float()))
            joint = (p1[:, :, None] * torch.softmax(l2a, -1)).reshape(N, nf)
            del l2a
            decoding = (R.gen is not None and N == 1
                        and blk.idx in R.gen.get("layers", {}))
            if decoding:
                allowed = decode_allowed(joint, blk.idx)
            else:
                allowed = build_allowed(joint, tk)
            del joint
        parent_ok = parent_ok & allowed.view(-1, Pn, FINE).any(-1)
    l1m = l1.masked_fill(~parent_ok, -1e9)
    p1m = torch.softmax(l1m, -1)
    # indices without gradient, then gather: the same ops in the first
    # forward and in a replayed recompute (same saved tensors)
    tp, tf = R.top or (TOP_PARENTS, TOP_FINE)
    if cached is not None:
        ip = cached["ip"]
    else:
        ip = p1m.detach().topk(tp, -1).indices
    wp = p1m.gather(1, ip)
    okp = parent_ok.gather(1, ip)
    wp = wp / wp.sum(-1, keepdim=True) * okp
    l2 = stage2_logits(blk, C, z, ip)                         # (N, 4, 16)
    if allowed is not None:
        af = allowed.view(-1, Pn, FINE).expand(N, Pn, FINE).gather(
            1, ip[..., None].expand(N, tp, FINE))
        l2 = l2.masked_fill(~af, -1e9)
    else:
        af = None
    p2 = torch.softmax(l2, -1)
    if cached is not None:
        jf = cached["jf"]
    else:
        jf = p2.detach().topk(tf, -1).indices                 # (N, 4, 4)
        if R.replay is not None:
            R.replay[rk] = {"allowed": allowed, "ip": ip, "jf": jf}
    wf = p2.gather(2, jf)
    okf = okp[..., None].expand_as(wf)
    if af is not None:
        okf = okf & af.gather(2, jf)
    wf = wf / wf.sum(-1, keepdim=True) * okf
    ids = (ip[..., None] * FINE + jf).reshape(N, -1)          # (N, 16)
    # pieces are slices of an expert (weight 1 each in the sum); wf is
    # normalized over the tf picked, so more pieces per parent scale up
    wts = (wp[..., None] * wf).reshape(N, -1) * blk.scale * (tf / TOP_FINE)
    out = pieces_out(blk, x, ids, wts)
    if blk.next is not None:
        R.head_term[blk.idx] = torch.einsum(
            "nj,nk,njkh->nh", wp, z, blk.HT[ip].float())
    if R.train:
        R.losses[blk.idx] = router_losses(blk, l1, l1m, C, z, parent_ok,
                                          allowed)
    if R.record is not None:
        R.record[blk.idx].append(
            torch.where(wts > 0, ids, -1).short().cpu())
    return out


def fq_rows(W, ids):
    """W[ids] rounded on the fly to R.bits with R.pmethod: plain rounding
    at the default width through qp.fq_layer (compiled on CUDA), the rest
    eager, 64 rows at a time. 2026-10-21: the held-out pass always rounded
    plainly while the benchmarks rounded with the config's method (clip
    configs' held KL had plain-rounded pieces)."""
    import torch
    if R.bits == qp.BITS and R.pmethod == "rtn":
        return qp.fq_layer(W, ids=ids)
    out = W.new_empty((ids.numel(),) + tuple(W.shape[1:]))
    with torch.no_grad():
        for i in range(0, ids.numel(), 64):
            out[i:i + 64] = rd.quant(W[ids[i:i + 64]], R.pmethod, R.bits)
    return out


def pieces_out(blk, x, ids, wts):
    """sum_k wts[:, k] * piece ids[:, k] (x); old pieces rounded on the fly
    with R.fq, new pieces with gradient."""
    import torch
    import torch.nn.functional as F
    N, H = x.shape
    k = ids.shape[1]
    ex = blk.experts
    E = blk.E
    _, F_, _, w, _ = ex.gu.shape
    n_old = E * F_
    n = n_old + blk.En * F_
    groups, order, buckets = qp.bucket_plan(ids.reshape(-1), n)
    old = groups < n_old
    GU_o, DN_o = ex.gu.view(n_old, 2 * w, H), ex.dn.view(n_old, H, w)
    og = groups[old]
    if R.fq:
        go, do = fq_rows(GU_o, og), fq_rows(DN_o, og)
    else:
        go, do = GU_o[og], DN_o[og]
    if getattr(blk, "tp_gu", None) is not None:
        sl = blk.tp_map[og]
        hit = (sl >= 0).nonzero().squeeze(1)
        if hit.numel():
            tg, td = train_pieces_q(blk)
            go = go.index_put((hit,), tg[sl[hit]].to(go.dtype))
            do = do.index_put((hit,), td[sl[hit]].to(do.dtype))
    if bool((~old).any()):
        ngu, ndn = new_pieces(blk)
        ng = groups[~old] - n_old
        GU = torch.empty((len(groups), 2 * w, H), dtype=go.dtype,
                         device=x.device)
        pos_o, pos_n = old.nonzero().squeeze(1), (~old).nonzero().squeeze(1)
        GU = GU.index_put((pos_o,), go).index_put((pos_n,), ngu[ng].to(
            go.dtype))
        DN = torch.empty((len(groups), H, w), dtype=do.dtype,
                         device=x.device)
        DN = DN.index_put((pos_o,), do).index_put((pos_n,), ndn[ng].to(
            do.dtype))
    else:
        GU, DN = go, do
    ys = []
    for a, b, cap, p0, p1, slot in buckets:
        X = qp.bucket_rows(x, order[p0:p1] // k, slot, b - a, cap)
        h = torch.bmm(X, GU[a:b].transpose(1, 2)).view(b - a, cap, 2, w)
        h = F.silu(h[:, :, 0]) * h[:, :, 1]
        ys.append(torch.bmm(h, DN[a:b].transpose(1, 2)).reshape(-1, H)[slot])
    Y = torch.cat(ys)[torch.argsort(order)]
    return (Y.view(N, k, H) * wts[..., None].to(Y.dtype)).sum(1)


def router_losses(blk, l1, l1m, C, z, parent_ok, allowed):
    """(stage-1 CE, stage-2 CE, coverage) for this layer."""
    import torch
    N = l1.shape[0]
    Pn = blk.E + blk.En
    zero = l1.new_zeros(())
    ce1 = ce2 = zero
    if blk.t_ids is not None:
        tid = blk.t_ids.view(N, -1, FINE)
        tpar = tid[:, :, 0] // FINE                              # (N, 8)
        tlen = blk.t_c.view(N, -1, FINE).float()
        if allowed is not None:
            at = allowed.view(-1, Pn, FINE).expand(N, Pn, FINE).gather(
                1, tpar[..., None].expand(-1, -1, FINE))
            tlen = tlen * at
        share = tlen.sum(-1)
        tot = share.sum(-1)
        ok = tot > 0
        if bool(ok.any()):
            t1 = share / tot.clamp_min(1e-12)[:, None]
            lp1 = torch.log_softmax(l1m, -1).gather(1, tpar)
            ce1 = -(t1 * lp1).sum(-1)[ok].mean()
            l2t = stage2_logits(blk, C, z, tpar)
            if allowed is not None:
                l2t = l2t.masked_fill(~at, -1e9)
            lp2 = torch.log_softmax(l2t, -1)
            t2 = tlen / tlen.sum(-1, keepdim=True).clamp_min(1e-12)
            ce2 = -(t1[..., None] * t2 * lp2).sum((-1, -2))[ok].mean()
    cov = zero
    tk = R.tok
    if allowed is not None:
        m = tk["restricted"] & tk["loss"]
        if bool(m.any()):
            p = torch.softmax(l1, -1)
            inside = (p * parent_ok).sum(-1).clamp_min(1e-12)
            cov = -inside.log()[m].mean()
    return ce1, ce2, cov


# ---------------------------------------------------------------- training

def trainable(model):
    out = []
    for li, ly in enumerate(model.model.layers):
        att = getattr(ly, "self_attn", None) or ly.linear_attn
        for n, p in att.named_parameters():
            key = "router" if n.startswith(("h_score", "h_piece")) else "base"
            out.append((f"{li}.attn.{n}", p, key))
        for tag, m in (("shared", ly.mlp.shared_expert),
                       ("sgate", ly.mlp.shared_expert_gate)):
            for n, p in m.named_parameters():
                out.append((f"{li}.{tag}.{n}", p, "base"))
        b = ly.mlp
        for n in ("r1", "r1_bias", "coarse", "proj", "T", "HT"):
            out.append((f"{li}.{n}", getattr(b, n), "router"))
        out.append((f"{li}.scale", b.scale, "scale"))
        out.append((f"{li}.new_gu", b.new_gu, "new"))
        out.append((f"{li}.new_dn", b.new_dn, "new"))
        if getattr(b, "tp_gu", None) is not None:
            out.append((f"{li}.tp_gu", b.tp_gu, "base"))
            out.append((f"{li}.tp_dn", b.tp_dn, "base"))
    return out


def load_init(params, init):
    """Attention / shared experts / gates from the QWEN_PIECES weights."""
    import torch
    tw = init["train_weights"]
    n = 0
    with torch.no_grad():
        for name, p, key in params:
            if key == "base" and name in tw:
                p.copy_(tw[name].to(p.device, p.dtype))
                n += 1
    return n


def load_ws(params, init):
    """Every trained tensor of a QWEN_WS result, by name. Only the head
    piece scorers (new 2026-10-21) may be missing; nothing of the result
    may be left unused. -> (tensors loaded, names kept at start values)."""
    import torch
    tw = init["train_weights"]
    n, missing = 0, []
    with torch.no_grad():
        for name, p, key in params:
            if name in tw:
                t = tw[name]
                assert tuple(t.shape) == tuple(p.shape), (name, t.shape,
                                                          p.shape)
                p.copy_(t.to(p.device, p.dtype))
                n += 1
            else:
                missing.append(name)
    unused = sorted(set(tw) - {nm for nm, _, _ in params})
    assert not unused, f"result tensors with no parameter: {unused[:5]}"
    bad = [nm for nm in missing if ".attn.h_piece" not in nm]
    assert not bad, f"trained tensors missing from the result: {bad[:5]}"
    return n, missing


def check_split(model):
    """Invariant: with a split, the delta-rule hook must have run (a
    transformers version calling its kernel some other way would silently
    train the unsplit model)."""
    if (any(m.split > 1 for m, _, _, _ in attn_units(model))
            and R.split_calls == 0):
        raise RuntimeError("split is on, but the delta-rule hook never ran")


def row_plan(docs, B, T, rng, dev, target=TARGET):
    """Per row: restricted (RESTRICT_SHARE) or free; prompt length drawn
    from PLENS. -> R.tok for the student pass."""
    import torch
    d = docs.reshape(B, T)
    key = d + torch.arange(B, device=dev)[:, None] * (int(d.max()) + 1)
    uid = torch.unique(key, return_inverse=True)[1].reshape(-1)
    # position within the document: index minus the document's first index
    idx = torch.arange(T, device=dev).expand(B, T)
    starts = torch.full((int(uid.max()) + 1,), T, dtype=torch.long,
                        device=dev).scatter_reduce(
        0, uid, idx.reshape(-1), "amin")
    pos = idx.reshape(-1) - starts[uid]
    restricted = torch.tensor([rng.random() < RESTRICT_SHARE
                               for _ in range(B)], device=dev)
    plen_row = torch.tensor([rng.choice(PLENS) for _ in range(B)],
                            device=dev)
    rr = restricted.repeat_interleave(T)
    plen = plen_row.repeat_interleave(T)
    loss = ~rr | (pos >= plen)
    return {"docs": uid, "pos": pos, "plen": plen, "restricted": rr,
            "loss": loss, "W": target["W"], "grow": target["grow"],
            "win": target["win"], "heads": target["heads"],
            "head_mode": target.get("head_mode", "unit")}


def kl_masked(tl, sl, mask, chunk=512, extra=None):
    """Mean KL(teacher || student) over the masked tokens. extra = (mask
    (B, T, n), k): additive mask on the columns from k on (trimmed
    vocabulary: prompt rows of other documents)."""
    import torch
    import torch.nn.functional as F
    B, T, _ = tl.shape
    m = mask.view(B, T).float()
    tot = 0

    def add(z, c):
        z = z.float()
        if extra is None:
            return z
        e, k = extra
        return torch.cat([z[..., :k], z[..., k:] + e[:, c:c + chunk]], -1)
    for c in range(0, T, chunk):
        tp = F.log_softmax(add(tl[:, c:c + chunk], c), -1)
        sp = F.log_softmax(add(sl[:, c:c + chunk], c), -1)
        tot = tot + ((tp.exp() * (tp - sp)).sum(-1) * m[:, c:c + chunk]).sum()
    return tot / m.sum().clamp_min(1)


def train_step(model, swap, x, docs, accum, lam, rng):
    import torch
    B, T = x.shape
    tk = row_plan(docs, B, T, rng, x.device)
    vmask = None
    if R.vocab is not None:
        # trimmed vocabulary: both passes compute the kept rows + the
        # prompts' own rows only; the teacher is renormalized over them
        R.lm_rows, vmask = vocab_rows(x, tk, R.vocab)
        vmask = vmask.view(B, T, -1)
        nk = R.vocab.numel()
    model.eval()
    swap()
    qp.S.mode, qp.S.collect = "teacher", True
    R.tok = None
    try:
        with torch.no_grad():
            tl = model(input_ids=x).logits
    finally:
        swap()
        qp.S.collect = False
    model.train()
    R.tok = tk
    qp.S.mode = "student"
    R.fq = R.train = True
    R.losses, R.head_term, R.gate, R.keep = {}, {}, {}, {}
    R.replay = {}
    try:
        sl = model(input_ids=x).logits
        kl = kl_masked(tl, sl, R.tok["loss"],
                       extra=None if vmask is None else (vmask, nk))
        del tl
        L = len(R.losses)
        ce1 = sum(v[0] for v in R.losses.values()) / L
        ce2 = sum(v[1] for v in R.losses.values()) / L
        cov = sum(v[2] for v in R.losses.values()) / L
        loss = kl + ALPHA * (ce1 + ce2) + lam * cov
        (loss / accum).backward()
    finally:
        R.train = R.fq = False
        R.losses, R.head_term, R.gate, R.keep = {}, {}, {}, {}
        R.replay = None
        R.tok = None
        R.lm_rows = R.split_mask = None
        for b in blocks(model):
            b.t_ids = b.t_c = None
    return float(kl), float(ce1), float(ce2), float(cov)


class OffloadAdam(qp.Adam):
    """qp.Adam with the moment estimates in (pinned) CPU memory, moved to
    the GPU one tensor at a time inside step(). 2026-10-19 bench: 2.55B
    trainable weights -> 10 GB of states on the GPU, out of memory even at
    1 row per micro-batch."""

    def __init__(self, params, betas=(0.9, 0.95), eps=1e-8):
        import torch
        self.params = params
        self.b1, self.b2, self.eps = *betas, eps
        pin = params[0][1].is_cuda

        def mk(p):
            return torch.zeros(p.shape, dtype=p.dtype, device="cpu",
                               pin_memory=pin)
        self.m = [mk(p) for _, p, _ in params]
        self.v = [mk(p) for _, p, _ in params]
        self.t = 0

    def step(self, lr_mult, clip=1.0):
        import torch
        with torch.no_grad():
            gn = math.sqrt(sum(float(p.grad.float().pow(2).sum())
                               for _, p, _ in self.params
                               if p.grad is not None))
            f = min(1.0, clip / (gn + 1e-6))
            self.t += 1
            c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
            for (n, p, key), m, v in zip(self.params, self.m, self.v):
                if p.grad is None:
                    continue
                g = p.grad.float() * f
                m32 = m.to(p.device, non_blocking=True).float()
                v32 = v.to(p.device, non_blocking=True).float()
                m32.mul_(self.b1).add_(g, alpha=1 - self.b1)
                v32.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
                m.copy_(m32.to(m.dtype))
                v.copy_(v32.to(v.dtype))
                upd = (m32 / c1) / ((v32 / c2).sqrt() + self.eps)
                w32 = p.data.float().add_(upd, alpha=-qp.LR[key] * lr_mult)
                p.data.copy_(qp.sr_round(w32, p.dtype))
                p.grad = None
                del g, m32, v32, upd, w32
        return gn


def piece_bytes(H, w, bits=4):
    """gate/up rows are rounded in groups of 128 inputs, down rows in
    groups of w (qp.piece_bytes uses min(128, w) for both)."""
    gu, dn = 2 * w * H, H * w
    return ((gu + dn) * bits // 8 + gu // min(128, H) * 2
            + dn // min(128, w) * 2)


# ---------------------------------------------------------------- eval

CONFIGS = {
    "target": dict(W=64, grow=16, win=256, heads=0.5),
    "free": dict(W=None, grow=0, win=256, heads=1.0),
    "w128": dict(W=128, grow=32, win=256, heads=0.5),
    "w256": dict(W=256, grow=64, win=256, heads=0.5),
    "heads100": dict(W=64, grow=16, win=256, heads=1.0),
    "newoff": dict(W=64, grow=16, win=256, heads=0.5, new_off=True),
    "vocab": dict(W=64, grow=16, win=256, heads=0.5, vocab=True),
    "bits3": dict(W=64, grow=16, win=256, heads=0.5, bits=3),
    "bits2": dict(W=64, grow=16, win=256, heads=0.5, bits=2),
    # 2026-10-21 arms: the arm's own config (heads, head mode, trimmed
    # vocab from the run's flags), the same at 50% / 100% head bytes, and
    # the last run's target (whole units, full vocabulary)
    "arm": dict(W=64, grow=16, win=256, heads=0.8125, vocab=True),
    "arm_h50": dict(W=64, grow=16, win=256, heads=0.5, vocab=True),
    "arm_h100": dict(W=64, grow=16, win=256, heads=1.0, vocab=True),
    "old_target": dict(W=64, grow=16, win=256, heads=0.5, head_mode="unit"),
    # 2026-10-21 diagnosis (arm C started at held KL 5.2, MMLU chance):
    # one change at a time at step 0, held-out only
    "d_unit": dict(W=64, grow=16, win=256, heads=0.8125, head_mode="unit",
                   vocab=True),
    "d_unit_nv": dict(W=64, grow=16, win=256, heads=0.8125,
                      head_mode="unit"),
    "d_piece_nv": dict(W=64, grow=16, win=256, heads=0.8125,
                       head_mode="piece"),
    "d_piece": dict(W=64, grow=16, win=256, heads=0.8125,
                    head_mode="piece", vocab=True),
    "d_piece_fn": dict(W=64, grow=16, win=256, heads=0.8125,
                       head_mode="piece", vocab=True, full_norm=True),
    "d_all": dict(W=64, grow=16, win=256, heads=1.0, vocab=True),
    "d_free": dict(W=None, grow=0, win=256, heads=1.0),
}
# 2026-10-21, on the continuation's end weights. q4:
# every 2-D weight rounded in the benchmarks too (attention, shared
# experts, routers, embedding, output head), as the download counts them.
# Rerun on the fixed format (same evening): clip scales (qdecide: clip 0.4202 vs GPTQ 0.4053 MMLU
# 100/subject, plain 0.3596 at 20/subject), FMT bits, and the held-out
# pass rounded as the benchmarks (q4_held). _ARM keeps plain rounding for
# the diagnosis configs below.
_ARM = dict(W=64, grow=16, win=256, heads=0.8125, vocab=True, q4="rtn")
_Q4 = dict(_ARM, q4="clip", q4_held=True)
CONFIGS.update({
    "arm_q4": dict(_Q4),
    "free_q4": dict(W=None, grow=0, win=256, heads=1.0, vocab=True,
                    q4="clip", q4_held=True),
    # pieces per token from the same downloaded set: parents x pieces
    "arm_q4_p8": dict(_Q4, top=(8, 4)),
    "arm_q4_f8": dict(_Q4, top=(4, 8)),
    "arm_q4_p8f8": dict(_Q4, top=(8, 8)),
    # bytes moved: 3-bit expert pieces + all heads (+26 MB); fewer pieces +
    # all heads (~equal bytes); all full-attention heads (+~24 MB)
    "arm_q4_b3h100": dict(_Q4, bits=3, heads=1.0),
    "arm_q4_w44h100": dict(_Q4, W=44, grow=11, heads=1.0),
    "arm_q4_fa100": dict(_Q4, heads_full=1.0),
    # clip rest, plain-rounded expert pieces (as in training)
    "arm_q4_prtn": dict(_Q4, pieces="rtn"),
    # the picker reads the whole prompt, not its first 256 tokens
    "arm_q4_lpall": dict(_Q4, lp_cap=1 << 20),
})


class Config:
    """Switch the student to an eval config (and back)."""

    def __init__(self, name, kind, tiny=False, lp=None):
        c = dict(CONFIGS[name])
        if tiny and c["W"] is not None:
            c["W"], c["grow"], c["win"] = c["W"] // 4, c["grow"] // 4, 16
        self.c, self.kind, self.lp = c, kind, lp

    def __enter__(self):
        c = self.c
        R.auto = {"W": c["W"], "grow": c["grow"], "win": c["win"],
                  "heads": c["heads"], "kind": self.kind, "lp": self.lp,
                  "head_mode": c.get("head_mode", "unit"),
                  "heads_full": c.get("heads_full", c["heads"]),
                  "lp_cap": c.get("lp_cap")}
        R.top = c.get("top")
        R.new_off = c.get("new_off", False)
        R.full_norm = c.get("full_norm", False)
        qp.S.mode = "student"
        return self

    def __exit__(self, *exc):
        R.auto = R.tok = R.gen = R.ids = R.prompt_ids = None
        R.new_off = False
        R.head_term, R.gate, R.keep = {}, {}, {}
        R.split_mask = None
        R.full_norm = False
        R.top = None


def round_all(model, bits, d, method="rtn"):
    """Old pieces rounded in place (restored later from disk copy `d`);
    new pieces: R.bits."""
    import torch
    for b in blocks(model):
        ex = b.experts
        E, F_, _, w, H = ex.gu.shape
        for t, shp in ((ex.gu, (E * F_, 2 * w, H)), (ex.dn, (E * F_, H, w))):
            v = t.data.view(shp)
            with torch.no_grad():
                for i in range(0, v.shape[0], 64):
                    v[i:i + 64] = rd.quant(v[i:i + 64], method, bits)
    R.bits = bits


def rest_weights(model):
    """-> [(name, param)] the download counts at 4 bits besides the expert
    pieces: attention (incl. the always-on part and the conv kernels),
    head scorers, shared experts, stage-1 routers, stage-2 tables (coarse,
    proj, T, HT), embedding, output head. Left 16-bit as counted: norms,
    biases, the shared-expert gate, scale, and any tensor not a whole
    number of 128-weight groups (none in the released model)."""
    out = []
    for n, p in model.named_parameters():
        if (p.dim() < 2 or ".experts." in n or n.endswith(
                ("new_gu", "new_dn", "tp_gu", "tp_dn",
                 "shared_expert_gate.weight"))
                or p.numel() % 128):
            continue
        out.append((n, p))
    return out


def rest_group(n):
    """Which part of the model a rest weight belongs to (2026-10-21
    diagnosis: rounding everything dropped MMLU 0.42 -> 0.27)."""
    if "embed_tokens" in n:
        return "embed"
    if n.startswith("lm_head"):
        return "head"
    if ".h_score." in n or ".h_piece." in n:
        return "scorers"
    if ".conv1d." in n:
        return "conv"
    if ".self_attn." in n or ".linear_attn." in n:
        return "attn"
    if ".shared_expert." in n:
        return "shared"
    if n.endswith((".mlp.r1", ".mlp.proj")):
        return "routers"
    if n.endswith((".mlp.coarse", ".mlp.T", ".mlp.HT")):
        return "tables"
    raise ValueError(n)


REST_GROUPS = ("attn", "conv", "scorers", "routers", "tables", "shared",
               "embed", "head")
# rounding format after the diagnosis (bits per group of rest_weights, 16 =
# kept at 16 bits; MMLU 20/subject, everything else unrounded): conv
# kernels 16 (groups of 128 = 32 channels sharing one scale rounded 6-13%
# of channels to zero, -11.4 points), stage-2 tables and head scorers 8
# (-3.9 / -1.4 at 4 bits, a few MB), the rest 4. All at 8 bits: -0.
FMT = {"conv": 16, "tables": 8, "scorers": 8}
FMTS = {"fmt": FMT, "fmt_h8": dict(FMT, head=8), "all4": {}}


def cfg_fmt(cfg):
    """The rounding format of a config's benchmarks (FMTS name, q4_fmt);
    configs without q4 leave the rest unrounded."""
    c = CONFIGS[cfg]
    return FMTS[c.get("q4_fmt", "fmt")] if c.get("q4") else {}


def rest_bits(fmt=None, bits=4):
    """-> [(name-group) -> bits] function of a format (default FMT)."""
    fmt = FMT if fmt is None else fmt
    return lambda g: fmt.get(g, bits)


def round_rest(model, method="rtn", only=None, bits=4, fmt=None,
               skip=()):
    """rest_weights (or only the groups in `only`) rounded in place, each
    group to its bits in `fmt` (default FMT; groups not listed: `bits`; 16
    = left alone), one 2-byte scale per 128 consecutive weights (along
    rows: every row length here is a multiple of 128 or a divisor of it),
    tensors in `skip` (ids) left for the caller, -> CPU copies to undo
    it. 2026-10-21: until now only the expert pieces
    were rounded in the benchmarks while the bytes counted everything at 4
    bits."""
    gb = rest_bits(fmt, bits)
    snap = {}
    for n, p in rest_weights(model):
        g = rest_group(n)
        if ((only is not None and g not in only) or gb(g) >= 16
                or id(p) in skip):
            continue
        snap[n] = p.detach().to("cpu", copy=True)
        rd.quant_(p.data.view(-1, 128), method, gb(g), 128)
    return snap


GPTQ_GROUPS = ("attn", "shared", "head")
GQ = {}                     # GPTQ calibration rows, built once per run


def gptq_rest(model, rows, ctx, method="clip", fmt=None):
    """round_rest with GPTQ (gptq.py; it beat clip on dense Qwen3.5-2B,
    full MMLU 0.5490 vs 0.5230, 2026-10-21, format fix and GPTQ): the
    4-bit linear layers of attention, shared experts and the output head
    rounded column by column from the calibration inputs `rows`, each
    forward inside ctx() (the config's working set and head units, the
    expert pieces rounded), layer by layer in order, each layer from
    inputs that passed through the layers already rounded; scales by
    `method`. Everything else as round_rest, rounded first: embedding and
    routers 4-bit plain, tables and scorers 8-bit, conv 16. -> (CPU copies
    to undo it, {"vs_plain": GPTQ output error / plain rounding's on the
    calibration inputs, per layer, head})."""
    import torch.nn as nn
    import gptq as gq
    gb = rest_bits(fmt)
    names = {id(p): n for n, p in rest_weights(model)}

    def target(m):
        if not isinstance(m, nn.Linear) or id(m.weight) not in names:
            return False
        g = rest_group(names[id(m.weight)])
        return g in GPTQ_GROUPS and gb(g) < 16
    tg = {id(m.weight) for m in model.modules() if target(m)}
    snap = round_rest(model, method, fmt=fmt, skip=tg)
    tot = [0.0, 0.0]

    def do(mods, Hs):
        e = [0.0, 0.0]
        for m in mods:
            n = names[id(m.weight)]
            W = m.weight.data
            k = W.shape[1]
            # tiny model: rows shorter than a group get one scale per row
            assert k % 128 == 0 or 128 % k == 0, (n, k)
            grp = min(k, 128)
            bits = gb(rest_group(n))
            snap[n] = W.to("cpu", copy=True)
            Q, _ = gq.gptq(W, Hs[m], method, bits, group=grp)
            P = rd.quant(W.float(), method, bits, grp)
            e[0] += gq.out_err(W, Q, Hs[m])
            e[1] += gq.out_err(W, P, Hs[m])
            W.copy_(Q.to(W.dtype))
            tg.discard(id(m.weight))
            Hs[m] = None
        tot[0] += e[0]
        tot[1] += e[1]
        return e[0] / max(e[1], 1e-30)
    per = []
    for ly in model.model.layers:
        mods = [m for m in ly.modules() if isinstance(m, nn.Linear)
                and id(m.weight) in tg]
        per.append(do(mods, gq.collect(model, rows, mods, stop_at=ly,
                                       ctx=ctx)) if mods else None)
    head = None
    if id(model.lm_head.weight) in tg:
        head = do([model.lm_head],
                  gq.collect(model, rows, [model.lm_head], ctx=ctx))
    assert not tg, "linear layers GPTQ did not reach"
    return snap, {"vs_plain": tot[0] / max(tot[1], 1e-30),
                  "per_layer": per, "head": head, "rows": len(rows)}


def gptq_rows(tok, a, dev):
    """GPTQ calibration rows for our model: the training mix on data seed
    5001 (no run read these files), held-out documents excluded, one
    document row per forward as held_eval (built once per run)."""
    if "rows" not in GQ:
        n = 4 if a.tiny else a.gptq_rows
        mix = qp.Mix(tok, 5001, 1, a.seq, a.tiny, exclude=R.held_hash)
        GQ["rows"] = [mix.next(dev)[0] for _ in range(n)]
        del mix
    return GQ["rows"]


def rest_round(model, tok, a, dev, cfg, q4, kw):
    """round_rest, or gptq_rest for q4 = "gptq_<scales>" -> (snap, GPTQ
    stats or None)."""
    if not q4.startswith("gptq_"):
        return round_rest(model, q4, **kw), None
    assert kw["only"] is None and kw["bits"] == 4, cfg
    t = time.time()
    lp = 16 if a.tiny else 256
    snap, st = gptq_rest(model, gptq_rows(tok, a, dev),
                         lambda: Config(cfg, "held", a.tiny, lp=lp),
                         q4[5:], kw["fmt"])
    st["seconds"] = round(time.time() - t, 1)
    log(f"gptq [{cfg}]: output error {st['vs_plain']:.3f} of plain "
        f"{q4[5:]} ({st['rows']} rows, head "
        + ("-" if st["head"] is None else f"{st['head']:.3f}")
        + f", {st['seconds']:.0f} s)")
    return snap, st


def piece_method(q4):
    """The expert pieces' rounding for a q4 method (GPTQ: its scales)."""
    return q4[5:] if q4 and q4.startswith("gptq_") else (q4 or "rtn")


class QAT:
    """Rounding in the training loop (2026-10-21):
    for each update, rest_weights rounded in place (the FMT bits, as the
    benchmarks and the download; scales by `method`, clip by default since
    the qfix session: plain 0.3596 vs clip 0.4211 MMLU 20/subject); the
    student's forward and backward run
    on the rounded values; the unrounded values come back before the
    optimizer step, so the gradient taken at the rounded point updates the
    unrounded weights (straight through). The teacher reads the released
    copies through Swap, which then also holds the embedding and the
    output head (make_swap)."""

    def __init__(self, model, method="clip"):
        import torch
        self.method = method
        gb = rest_bits()
        rw = [(p, gb(rest_group(n))) for n, p in rest_weights(model)]
        self.ps = [p for p, b in rw if b < 16]
        self.bits = [b for p, b in rw if b < 16]
        self.cuda = self.ps[0].is_cuda
        self.buf = [torch.empty(p.shape, dtype=p.dtype, pin_memory=self.cuda)
                    for p in self.ps]

    def round(self):
        import torch
        with torch.no_grad():
            for p, b in zip(self.ps, self.buf):
                b.copy_(p.data, non_blocking=True)
            if self.cuda:
                torch.cuda.synchronize()
            for p, b in zip(self.ps, self.bits):
                rd.quant_(p.data.view(-1, 128), self.method, b, 128,
                          chunk=65536)

    def restore(self):
        import torch
        with torch.no_grad():
            for p, b in zip(self.ps, self.buf):
                p.data.copy_(b, non_blocking=True)
            if self.cuda:
                torch.cuda.synchronize()


def make_swap(model, params, qat=False):
    """The teacher's released copies: attention and shared experts; with
    QAT also the embedding and the output head (rounded with the rest in
    the student's passes)."""
    extra = []
    if qat:
        emb, head = model.model.embed_tokens.weight, model.lm_head.weight
        extra = [("embed", emb, "base")] + (
            [] if head is emb else [("lm_head", head, "base")])
    return qp.Swap([(n, p, k) for n, p, k in params if k == "base"
                    and ".attn.h_score" not in n] + extra)


def count_pieces(model, rows, k):
    """Per layer the k old pieces the student picks most (no working set,
    all heads) on calibration rows -> (layers, k) ids, sorted."""
    import torch
    bl = blocks(model)
    R.record = {b.idx: [] for b in bl}
    try:
        with torch.no_grad(), Config("free", "held"):
            for r in rows:
                model(input_ids=r)
        rec = R.record
    finally:
        R.record = None
    out = []
    for b in bl:
        n_old = b.E * FINE
        v = torch.cat(rec[b.idx]).reshape(-1).long()
        c = torch.bincount(v[(v >= 0) & (v < n_old)], minlength=n_old)
        out.append(c.topk(k).indices.sort().values.cpu())
    return torch.stack(out)


def add_train_pieces(model, ids):
    """Trainable copies of the old pieces ids[layer] (2026-10-21: are the
    frozen experts the cap?). The student reads the copy, rounded straight
    through to R.bits like the new experts; the teacher keeps reading the
    released pieces; the download is the same pieces at the same bytes."""
    import torch
    import torch.nn as nn
    for b, il in zip(blocks(model), ids):
        ex = b.experts
        E, F_, _, w, H = ex.gu.shape
        il = il.to(ex.gu.device).long()
        b.tp_map = torch.full((E * F_,), -1, dtype=torch.long,
                              device=il.device)
        b.tp_map[il] = torch.arange(len(il), device=il.device)
        b.tp_gu = nn.Parameter(ex.gu.data.view(E * F_, 2 * w, H)[il].clone())
        b.tp_dn = nn.Parameter(ex.dn.data.view(E * F_, H, w)[il].clone())


def train_pieces_q(blk):
    """The trainable piece copies rounded to R.bits, straight through."""
    import torch
    with torch.no_grad():
        qg = qp.fake_quant(blk.tp_gu, bits=R.bits) - blk.tp_gu
        qd = qp.fake_quant(blk.tp_dn, bits=R.bits) - blk.tp_dn
    return blk.tp_gu + qg, blk.tp_dn + qd


def unround_rest(model, snap):
    import torch
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in snap:
                p.copy_(snap[n].to(p.device))


def pair_logits(model, swap, x, cfg, a, lp):
    """Teacher logits (released weights) and student logits in cfg, the
    working set picked from the first lp tokens of x."""
    swap()
    qp.S.mode = "teacher"
    R.auto = None
    R.tok = None
    try:
        tl = model(input_ids=x).logits
    finally:
        swap()
    with Config(cfg, "held", a.tiny, lp=lp):
        sl = model(input_ids=x).logits
    return tl, sl


def trimmed(vocab, x, lp):
    """A trimmed output head gives the teacher's other tokens probability
    0, so KL to the full teacher is infinite (2026-10-20 run printed
    3.2e7): -1e9 outside the kept rows + this row's prompt rows, added to
    both logits (teacher renormalized over them)."""
    v = vocab.clone()
    v[x[0, :lp]] = 0
    return v


def held_eval(model, swap, held, cfg, a, dev, vocab=None):
    """KL to the teacher and top-1 agreement on the held-out documents
    (prompt = first 256 tokens, not scored), plus routing records."""
    import torch
    model.eval()
    kls, agree, n, outside, n_rows = 0.0, 0, 0, 0.0, 0
    R.record = {b.idx: [] for b in blocks(model)}
    R.heads_rec = {i: [] for i in range(len(blocks(model)))}
    lp = 16 if a.tiny else 256
    with torch.no_grad():
        for i in range(held.shape[0]):
            x = held[i:i + 1].long().to(dev)
            tl, sl = pair_logits(model, swap, x, cfg, a, lp)
            T = x.shape[1]
            m = torch.arange(T, device=dev) >= lp
            top = tl.argmax(-1)              # the full teacher's top token
            if vocab is not None:
                # and report the teacher mass outside the kept rows
                v = trimmed(vocab, x, lp)
                n_rows += int((v == 0).sum())
                pt = torch.softmax(tl[0, m].float(), -1)
                outside += float((pt * (v != 0)).sum())
                sl = sl + v
                tl = tl + v
            kls += float(kl_masked(tl, sl, m)) * int(m.sum())
            agree += int((top == sl.argmax(-1))[0, m].sum())
            n += int(m.sum())
    picks = {li: torch.cat(v) for li, v in R.record.items()}
    heads = {li: torch.cat(v) if v else None
             for li, v in R.heads_rec.items()}
    R.record = R.heads_rec = None
    extra = {} if vocab is None else {"teacher_mass_outside": outside / n}
    return {"held_kl": kls / n, "held_top1_agree": agree / n, **extra,
            **doc_bytes(model, picks, heads, held, lp,
                        None if vocab is None
                        else n_rows / held.shape[0],
                        CONFIGS[cfg].get("bits", 4),
                        cfg_fmt(cfg).get("head", 4))}, picks


# 2026-10-22: GPTQ and all three QAT arms lowered held KL on web text and
# MMLU together. A second held-out set in the benchmark's own format
# tells whether web-text KL is the wrong yardstick (MMLU-style KL tracks
# MMLU across configs where web KL does not) or the training data is
# (QAT moves MMLU-style KL up while web KL goes down).
MMLU_SUBJECTS = (
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_medicine",
    "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics",
    "formal_logic", "global_facts", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology",
    "high_school_statistics", "high_school_us_history",
    "high_school_world_history", "human_aging", "human_sexuality",
    "international_law", "jurisprudence", "logical_fallacies",
    "machine_learning", "management", "marketing", "medical_genetics",
    "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition",
    "philosophy", "prehistory", "professional_accounting",
    "professional_law", "professional_medicine", "professional_psychology",
    "public_relations", "security_studies", "sociology",
    "us_foreign_policy", "virology", "world_religions")


def mmlu_rows(tok, a, per_subject=2):
    """Each subject's dev + validation questions (the benchmark scores the
    test split) in the benchmark's few-shot format (lm_eval mmlu: header,
    question, A-D choices, "Answer:", " X", blank line), whole questions
    packed into rows of up to held_t tokens (256 tiny), per_subject rows
    per subject, each row starting with the header. -> (rows: list of
    (1, n) int64, answers: list of (positions whose logits score the
    answer letter, gold letter index), letter token ids (4,))."""
    import torch
    from datasets import load_dataset
    T = 256 if a.tiny else a.held_t
    lp = 16 if a.tiny else 256
    subs = MMLU_SUBJECTS[:2] if a.tiny else MMLU_SUBJECTS
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa
    letters = [enc(" " + c) for c in "ABCD"]
    assert all(len(t) == 1 for t in letters), letters
    letters = [t[0] for t in letters]
    sep = enc("\n\n")
    rows, answers = [], []
    for s in subs:
        ds = load_dataset("cais/mmlu", s)
        head = enc("The following are multiple choice questions (with "
                   f"answers) about {s.replace('_', ' ')}.\n\n")
        row, pos, n_s = list(head), [], 0
        for d in list(ds["dev"]) + list(ds["validation"]):
            ctx = enc(d["question"].strip() + "".join(
                f"\n{c}. {t}" for c, t in zip("ABCD", d["choices"]))
                + "\nAnswer:")
            q = ctx + [letters[d["answer"]]] + sep
            if len(row) + len(q) > T:
                if any(p >= lp for p, _ in pos):
                    rows.append(row)
                    answers.append(pos)
                    n_s += 1
                if n_s == per_subject:
                    break
                row, pos = list(head), []
                if len(row) + len(q) > T:        # longer than a row
                    continue
            pos.append((len(row) + len(ctx) - 1, d["answer"]))
            row += q
        else:
            if any(p >= lp for p, _ in pos):
                rows.append(row)
                answers.append(pos)
    rows = [torch.tensor([r]) for r in rows]
    answers = [[(p, g) for p, g in pos if p >= lp] for pos in answers]
    return rows, answers, torch.tensor(letters)


def mmlu_kl(model, swap, mm, cfg, a, dev, vocab=None):
    """On the MMLU-style rows (prompt = first 256 tokens, not scored): KL
    to the teacher over every token after the prompt; at the answer
    positions over the whole (trimmed) vocabulary and over the 4 letters
    renormalized (what the benchmark compares); letter accuracy of the
    student and of the teacher, and how often they pick the same letter."""
    import torch
    rows, answers, letters = mm
    letters = letters.to(dev)
    lp = 16 if a.tiny else 256
    kl_all = kl_ans = kl4 = 0.0
    n_all = n_ans = s_ok = t_ok = same = 0
    with torch.no_grad():
        for x, pos in zip(rows, answers):
            x = x.to(dev)
            tl, sl = pair_logits(model, swap, x, cfg, a, lp)
            if vocab is not None:
                v = trimmed(vocab, x, lp)
                sl = sl + v
                tl = tl + v
            T = x.shape[1]
            m = torch.arange(T, device=dev) >= lp
            kl_all += float(kl_masked(tl, sl, m)) * int(m.sum())
            n_all += int(m.sum())
            p = torch.tensor([q for q, _ in pos], device=dev)
            g = torch.tensor([q for _, q in pos], device=dev)
            ma = torch.zeros(T, dtype=torch.bool, device=dev)
            ma[p] = True
            kl_ans += float(kl_masked(tl, sl, ma)) * len(pos)
            lt = torch.log_softmax(tl[0, p][:, letters].float(), -1)
            ls = torch.log_softmax(sl[0, p][:, letters].float(), -1)
            kl4 += float((lt.exp() * (lt - ls)).sum())
            s_ok += int((ls.argmax(-1) == g).sum())
            t_ok += int((lt.argmax(-1) == g).sum())
            same += int((ls.argmax(-1) == lt.argmax(-1)).sum())
            n_ans += len(pos)
    return {"mmlu_kl": kl_all / n_all, "mmlu_ans_kl": kl_ans / n_ans,
            "mmlu_ans_kl4": kl4 / n_ans, "mmlu_ans_acc": s_ok / n_ans,
            "mmlu_ans_acc_teacher": t_ok / n_ans,
            "mmlu_ans_agree": same / n_ans, "mmlu_n_ans": n_ans,
            "mmlu_n_rows": len(rows)}


def resident_bytes(model, vocab_n=None, bits=4, head_bits=4):
    """Bytes every document needs whatever it routes to: the output head
    (all rows, or the vocab_n kept rows), the always-on attention part,
    shared experts and their gates, stage-1 routers, the stage-2
    projections, norms (2 bytes). 2026-10-20: doc_bytes left these out, so
    the 726 MB per document of the first run was missing ~350 MB."""
    b = lambda c: c * bits / 8 + c / 128 * 2               # noqa: E731
    b8 = lambda c: c + c / 128 * 2                         # noqa: E731
    V, H = model.lm_head.weight.shape
    tot = (vocab_n or V) * H * (head_bits / 8 + 2 / 128)
    for (_, always), ly in zip(unit_bytes(model, bits), model.model.layers):
        mlp = ly.mlp
        tot += always
        att = getattr(ly, "self_attn", None) or ly.linear_attn
        if hasattr(att, "h_piece"):                 # head scorers
            tot += b8(att.h_score.weight.numel()
                      + att.h_piece.weight.numel())
            tot += 2 * att.h_score.bias.numel()
        tot += b(sum(p.numel() for p in mlp.shared_expert.parameters()))
        tot += b(mlp.r1.numel() + mlp.proj.numel())
        tot += 2 * (mlp.shared_expert_gate.weight.numel()
                    + mlp.r1_bias.numel() + mlp.scale.numel()
                    + ly.input_layernorm.weight.numel()
                    + ly.post_attention_layernorm.weight.numel())
    return tot + 2 * model.model.norm.weight.numel()


def doc_bytes(model, picks, heads, held, lp, vocab_n=None, bits=4,
              head_bits=4):
    """MB per held-out document (1 prompt of lp tokens + the rest): pieces
    used, their parents' headers, kept head units, embedding rows, and the
    resident part (output head, shared experts, routers...)."""
    import torch
    bl = blocks(model)
    _, F_, _, w, H = bl[0].experts.gu.shape
    pb = piece_bytes(H, w, bits)
    hc = GROUPS * H + 2 * RANK * FINE                       # 8-bit (FMT)
    header = hc + hc / 128 * 2 + 64
    nd, T = held.shape
    pieces = parents = head_b = 0.0
    for li, p in picks.items():
        p = p.view(nd, T, -1).long()
        for d in range(nd):
            u = torch.unique(p[d][p[d] >= 0])
            pieces += len(u) * pb
            parents += len(torch.unique(u // F_)) * header
        # heads: kept pieces + the fixed part of every unit with one
        # (whole units in unit mode give the old per-unit bytes)
        am = attn_units(model)[li][0]
        uop, fixed, hpb = head_units(am)
        h = heads.get(li)
        h = (torch.ones(nd, uop.numel(), dtype=torch.bool) if h is None
             else h.view(nd, -1).bool())
        used = torch.zeros(nd, fixed.numel()).index_add_(
            1, uop, h.float()) > 0
        head_b += float(h.float().sum() * hpb + (used.float() * fixed).sum())
    emb = sum(len(torch.unique(held[d])) for d in range(nd)) * (
        H * 0.5 + H / 128 * 2)
    mb = lambda v: v / nd / 1e6                              # noqa: E731
    res = resident_bytes(model, vocab_n, head_bits=head_bits) * nd
    return {"doc_MB": {"pieces": mb(pieces), "headers": mb(parents),
                       "heads": mb(head_b), "embedding_rows": mb(emb),
                       "resident": mb(res),
                       "total": mb(pieces + parents + head_b + emb + res)},
            "pieces_per_layer": pieces / pb / nd / len(picks)}


def vocab_add(vocab, o):
    """Benchmarks with the trimmed vocabulary: -1e9 outside the kept rows
    and each row's prompt tokens, shaped to add to logits o (B, T, V)."""
    v = vocab.to(o.dtype)
    pi = R.prompt_ids
    if pi is None or pi.shape[0] != o.shape[0]:
        return v
    vv = v.expand(pi.shape[0], -1).clone()
    vv.scatter_(1, pi.to(o.device), 0)
    return vv[:, None, :]


# benchmark name -> (lm_eval task, few-shot examples): the Stage A
# settings (the released model's numbers exist for all of them), + MMLU
# 0-shot (2026-10-21: does the per-conversation pick need a long prompt?)
TASK_SPEC = {"mmlu": ("mmlu", 5), "mmlu0": ("mmlu", 0),
             "arc_challenge": ("arc_challenge", 25),
             "hellaswag": ("hellaswag", 10),
             "winogrande": ("winogrande", 5), "gsm8k": ("gsm8k", 5),
             "chat": ("chat", 0)}
# short questions a tester might type, answered greedily (base model, so a
# plain Question/Answer frame)
CHAT = ["What is the capital of Australia?",
        "Explain why the sky is blue in two sentences.",
        "Write a Python function that returns the n-th Fibonacci number.",
        "A farmer has 17 sheep, buys 5 more and sells 8. How many sheep "
        "does he have now?",
        "Translate into French: Good morning, how are you?",
        "What causes the seasons on Earth?",
        "List three differences between a virus and a bacterium.",
        "Summarize the plot of Romeo and Juliet in three sentences.",
        "What is 15% of 240?",
        "Who wrote Pride and Prejudice, and when was it published?"]


def chat_samples(model, tok, a, cfg, n_new=96):
    """Greedy answers to CHAT in one config (restricted generation runs
    one row at a time, the working set picked from the question)."""
    import torch
    out = []
    qs = CHAT[:2] if a.tiny else CHAT
    for q in qs:
        ids = tok(f"Question: {q}\nAnswer:", return_tensors="pt"
                  ).input_ids.to(model.device)
        with torch.no_grad(), Config(cfg, "gen", a.tiny):
            g = model.generate(ids, attention_mask=torch.ones_like(ids),
                               max_new_tokens=8 if a.tiny else n_new,
                               do_sample=False, use_cache=True,
                               pad_token_id=tok.pad_token_id
                               or tok.eos_token_id)
        text = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
        text = text.split("\nQuestion:")[0].split("\n\n")[0].strip()
        out.append({"q": q, "a": text})
        log(f"  [{cfg}] Q: {q}\n      A: {text}")
    return {"samples": out, "n": len(out)}


def bench(model, tok, a, cfg, task, limit):
    """One lm_eval task in one config."""
    name, shots = TASK_SPEC[task]
    if name == "chat":
        return chat_samples(model, tok, a, cfg)
    kind = "gen" if name == "gsm8k" else "loglik"
    restricted = CONFIGS[cfg]["W"] is not None
    qa.TASKS = [(name, shots, limit)]
    b = a.batch
    a.batch = 1 if restricted else a.batch
    try:
        with Config(cfg, kind, a.tiny):
            return qa.evaluate(model, tok, a)[name]
    finally:
        a.batch = b


def evaluate_at(model, tok, swap, held, a, dev, tag, plan, opt, vocab_ids):
    """plan: [(config, [(task, limit), ...])]; held-out stats for every
    config, benchmarks as listed. Held-out stats first, on the released
    experts (the teacher reads them) with the student's pieces rounded on
    the fly; then, for the benchmarks, old pieces rounded in place (4 bits,
    or the config's bits), restored after."""
    import torch
    res = {"tag": tag, "configs": {}}
    t = time.time()
    parked = (opt.m + opt.v if opt and opt.m and opt.m[0].is_cuda
              else [])
    qp.offload(parked, "cpu")
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    new_copy = [(b.new_gu.data.clone(), b.new_dn.data.clone())
                for b in blocks(model)]
    try:
        for cfg, tasks in plan:
            bits = CONFIGS[cfg].get("bits", 4)
            vocab = None
            snap = None
            if CONFIGS[cfg].get("vocab") and vocab_ids is not None:
                V = model.lm_head.weight.shape[0]
                vocab = torch.full((V,), -1e9, device=dev)
                vocab[vocab_ids.to(dev)] = 0
            q4 = CONFIGS[cfg].get("q4")
            # the held-out pass rounds the pieces as the benchmarks do
            pm = CONFIGS[cfg].get("pieces") or piece_method(q4)
            R.pmethod = pm
            rest_kw = dict(only=CONFIGS[cfg].get("q4_only"),
                           bits=CONFIGS[cfg].get("q4_bits", 4),
                           fmt=cfg_fmt(cfg))
            gst = None
            try:
                if q4 and CONFIGS[cfg].get("q4_held"):
                    # GPTQ calibration sees the pieces rounded on the fly,
                    # as held_eval
                    R.bits, R.fq = bits, True
                    try:
                        snap, gst = rest_round(model, tok, a, dev, cfg, q4,
                                               rest_kw)
                    finally:
                        R.fq = False
                # 2026-10-20 run: rounding in place before this pass also
                # rounded the teacher (teacher_moe reads the same tensors),
                # and 2-bit "beat" 4-bit on held-out KL
                R.bits, R.fq = bits, True
                R.split_calls = 0
                try:
                    r, picks = held_eval(model, swap, held, cfg, a, dev,
                                         vocab)
                    if R.mmlu is not None:
                        r.update(mmlu_kl(model, swap, R.mmlu, cfg, a, dev,
                                         vocab))
                finally:
                    R.fq = False
                check_split(model)
                round_all(model, bits, a.experts_dir, pm)
                if q4 and snap is None:
                    snap, gst = rest_round(model, tok, a, dev, cfg, q4,
                                           rest_kw)
                if gst is not None:
                    r["gptq"] = gst
                r["log"] = {"picks": {k: v.view(held.shape[0], -1,
                                                v.shape[-1])
                                      for k, v in picks.items()}}
                if vocab is not None:
                    hook = model.lm_head.register_forward_hook(
                        lambda m, i, o: o + vocab_add(vocab, o))
                try:
                    for task, limit in tasks:
                        if a.tiny:
                            limit = 2
                        r[task] = bench(model, tok, a, cfg, task, limit)
                finally:
                    if vocab is not None:
                        hook.remove()
            finally:
                qp.restore_experts(model, a.experts_dir)
                if snap is not None:
                    unround_rest(model, snap)
                    snap = None
                for b, (g, d) in zip(blocks(model), new_copy):
                    b.new_gu.data.copy_(g)
                    b.new_dn.data.copy_(d)
                R.bits = 4
                R.pmethod = "rtn"
            res["configs"][cfg] = r
            mm = ("" if "mmlu_kl" not in r else
                  f"MMLU-style KL {r['mmlu_kl']:.4f}, at the answer "
                  f"{r['mmlu_ans_kl']:.4f} (4 letters {r['mmlu_ans_kl4']:.4f}"
                  f"), letter acc {r['mmlu_ans_acc']:.4f} (teacher "
                  f"{r['mmlu_ans_acc_teacher']:.4f}, same letter "
                  f"{r['mmlu_ans_agree']:.4f}, {r['mmlu_n_ans']} answers); ")
            log(f"eval {tag} [{cfg}]: held KL {r['held_kl']:.4f}, top-1 "
                f"{r['held_top1_agree']:.4f}; " + mm + "pieces/layer/doc "
                f"{r['pieces_per_layer']:.1f}; MB per doc "
                + ", ".join(f"{k} {v:.1f}" for k, v in r["doc_MB"].items())
                + "; " + ", ".join(
                    f"{k} {r[k]['n']} samples" if k == "chat" else
                    f"{k} {qa.summary(TASK_SPEC[k][0], r[k])}"
                    for k, _ in tasks))
    finally:
        qp.offload(parked, dev)
    res["seconds"] = round(time.time() - t, 1)
    return res


# 2026-10-21 arms: the arm's config at start (MMLU 100 per subject) and
# end (full MMLU), the same at 50% / 100% head bytes at the end; arm A also
# re-measures the last run's target at start (its held-out KL had a
# rounded teacher). main: the winner continued (start = held-out only:
# the arm end eval has full MMLU on the same weights), + GSM8K and free.
ARMS_START = [("arm", [("mmlu", 100)])]
OLD_START = [("old_target", [])]
ARMS_MID = [("arm", [])]
ARMS_END = [("arm", [("mmlu", None)]), ("arm_h50", [("mmlu", 100)]),
            ("arm_h100", [("mmlu", 100)])]
MAIN_END = [("arm", [("mmlu", None), ("gsm8k", 400)]),
            ("arm_h50", [("mmlu", 100)]), ("arm_h100", [("mmlu", 100)]),
            ("free", [("mmlu", 100)])]
# eval only (2026-10-21): the benchmarks the released
# model has Stage A numbers for, at the arm's config; full MMLU and
# GSM8K-400 are already in the run's own end eval
SUITE = [("arm", [("mmlu0", 100), ("arc_challenge", None),
                  ("hellaswag", 2000), ("winogrande", None)])]
# 2026-10-21: (a) the honest all-4-bit numbers for the
# dense comparison + chat samples; (b1, b2) one change at a time at MMLU
# 100 per subject, everything rounded
EVAL_A = [("arm_q4", [("mmlu", None), ("mmlu0", 100), ("arc_challenge",
                                                        None),
                      ("hellaswag", 2000), ("winogrande", None),
                      ("chat", None)]),
          ("free_q4", [("chat", None)])]
EVAL_B1 = [(c, [("mmlu", 100)]) for c in (
    "arm_q4", "arm_q4_p8", "arm_q4_f8", "arm_q4_p8f8", "arm_q4_lpall")]
EVAL_B2 = [(c, [("mmlu", 100)]) for c in (
    "arm_q4_b3h100", "arm_q4_w44h100", "arm_q4_fa100", "arm_q4_prtn")]
# rounding everything dropped MMLU to 0.268 (100/subject; 0.42 with only
# the expert pieces rounded): one group at a time, rounded for the
# held-out pass too (the teacher keeps the released weights: make_swap
# with the embedding and output head), + all at 4 and at 8 bits
_ARM_BF = {k: v for k, v in _ARM.items() if k not in ("q4", "q4_held")}
CONFIGS.update({f"q4g_{g}": dict(_ARM, q4_only=(g,), q4_held=True,
                                 q4_fmt="all4") for g in REST_GROUPS})
CONFIGS.update({"q4g_all": dict(_ARM, q4_held=True, q4_fmt="all4"),
                "q8g_all": dict(_ARM, q4_bits=8, q4_held=True,
                                q4_fmt="all4"),
                "q4g_none": dict(_ARM_BF)})
# the format fix (FMT), plain and clip rounding, output head at 4 or 8
# bits (+67 MB per conversation); GPTQ comes next
CONFIGS.update({f"qf_{m}{h}": dict(_ARM, q4=m, q4_held=True,
                                   q4_fmt="fmt_h8" if h else "fmt")
                for m in ("rtn", "clip") for h in ("", "_h8")})
QFIX = [(c, [("mmlu", 20)]) for c in ("qf_rtn", "qf_rtn_h8", "qf_clip",
                                      "qf_clip_h8")]
# GPTQ (gptq_rest) on the same format, clip scales, head at 4 or 8 bits
CONFIGS.update({f"qg_clip{h}": dict(_ARM, q4="gptq_clip", q4_held=True,
                                    q4_fmt="fmt_h8" if h else "fmt")
                for h in ("", "_h8")})
QGPTQ = [(c, [("mmlu", 20)]) for c in ("qg_clip", "qg_clip_h8")]
# GPTQ won held KL (0.843 vs 0.917) but not MMLU 20/subject (0.4175 vs
# 0.4211); 2026-10-21: decide on MMLU 100/subject + ARC-C. GPTQ
# ahead by > 1 point -> GPTQ for the expert pieces too, else clip
QDECIDE = [(c, [("mmlu", 100), ("arc_challenge", None)])
           for c in ("qf_clip", "qg_clip")]
# clip rest with plain-rounded expert pieces (as in training): does clip
# matter for the pieces themselves? ("pieces": their method, default the
# config's q4 scales; arm_q4_prtn in EVAL_B2 is the same config)
CONFIGS["qf_clip_prtn"] = dict(_ARM, q4="clip", q4_held=True, pieces="rtn")
QDIAG = [(c, [("mmlu", 20)]) for c in
         ["q4g_none"] + [f"q4g_{g}" for g in REST_GROUPS]
         + ["q4g_all", "q8g_all"]]
# 2026-10-22: 8 pieces per parent (+4.4 MMLU
# 100/subject) stacked with the heads-for-pieces trades (+3.3, +4.1)
CONFIGS.update({f"arm_q4_{t}_{h}": dict(_Q4, top=top, **hk)
                for t, top in (("f8", (4, 8)), ("p8f8", (8, 8)))
                for h, hk in (("b3h100", dict(bits=3, heads=1.0)),
                              ("w44h100", dict(W=44, grow=11, heads=1.0)))})
QSTACK = [(f"arm_q4_{t}_{h}", [("mmlu", 100)]) for t in ("f8", "p8f8")
          for h in ("b3h100", "w44h100")]
# held-out only (web text + MMLU-style rows, --mmlu-kl) on configs whose
# MMLU 100/subject is measured: does MMLU-style KL rank them as MMLU does
# where web KL did not (GPTQ, the pieces-for-heads trades)?
QKLRANK = [(c, []) for c in (
    "arm_q4", "arm_q4_p8", "arm_q4_f8", "arm_q4_p8f8", "arm_q4_lpall",
    "arm_q4_b3h100", "arm_q4_w44h100", "arm_q4_fa100", "qg_clip")]
EVAL_PLANS = {"evala": EVAL_A, "evalb1": EVAL_B1, "evalb2": EVAL_B2,
              "qdiag": QDIAG, "qfix": QFIX, "qgptq": QGPTQ,
              "qdecide": QDECIDE, "qstack": QSTACK, "qklrank": QKLRANK}
# training arms from the continuation's end weights (same day): held-out
# at start and middle, full MMLU with everything rounded at the end (the
# start's all-4-bit number is evala's)
QAT_START = [("arm", [])]
QAT_END = [("arm_q4", [("mmlu", None)])]
# plain QAT again (its weights were never banked), everything rounded at
# start and middle too, with --mmlu-kl: does QAT move MMLU-style KL up
# while web KL goes down?
QATKL_MID = [("arm_q4", [])]
EVAL_ONLY = ("diag", "suite") + tuple(EVAL_PLANS)
DIAG = [(c, []) for c in ("old_target", "d_free", "d_all", "d_unit_nv",
                           "d_unit", "d_piece_nv", "d_piece", "d_piece_fn")]
PLAN_START = [("free", [("mmlu", None)]), ("target", [("mmlu", None)])]
PLAN_MID = [("free", []), ("target", [("mmlu", None)])]
PLAN_END = [("target", [("mmlu", None), ("gsm8k", 400)]),
            ("free", [("mmlu", None), ("gsm8k", 400)]),
            ("w128", [("mmlu", 100)]), ("w256", [("mmlu", 100)]),
            ("heads100", [("mmlu", 100)]), ("newoff", [("mmlu", 100)]),
            ("vocab", [("mmlu", 100)]), ("bits3", [("mmlu", 100)]),
            ("bits2", [])]


# ---------------------------------------------------------------- main

def fetch_init(a):
    """The start checkpoint from its Kaggle dataset, when the queue did not
    put it there (2026-10-19: two bench launches found no file)."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    d, name = os.path.dirname(a.init), os.path.basename(a.init)
    os.makedirs(d, exist_ok=True)
    t = time.time()
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_file(a.init_ds, name, path=d, quiet=True)
    z = a.init + ".zip"
    if os.path.exists(z):
        import zipfile
        zipfile.ZipFile(z).extractall(d)
        os.remove(z)
    if not os.path.exists(a.init):
        raise SystemExit(f"init: {name} not found in {a.init_ds} "
                         f"(have {os.listdir(d)})")
    log(f"init: fetched {name} from {a.init_ds} "
        f"({os.path.getsize(a.init) / 1e9:.2f} GB, {time.time() - t:.0f} s)")


def main():
    global NEW
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=None)
    ap.add_argument("--init-ds", default="<private-dataset>")
    ap.add_argument("--tokens", type=float, default=165e6)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--calib-rows", type=int, default=64)
    ap.add_argument("--gptq-rows", type=int, default=64,
                    help="GPTQ calibration rows of --seq tokens (qgptq)")
    ap.add_argument("--mmlu-kl", action="store_true",
                    help="every eval also measures KL to the teacher on "
                         "MMLU-style rows (dev + validation questions)")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--no-tasks", dest="tasks", action="store_false")
    ap.add_argument("--experts-dir", default="/content/ws_experts")
    ap.add_argument("--part", default=None)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--held-t", type=int, default=qp.HELD_T)
    ap.add_argument("--stop-after", type=int, default=None)
    # 2026-10-21 training arms 
    ap.add_argument("--qat", action="store_true",
                    help="round every non-expert weight in the student's "
                         "training passes (straight through)")
    ap.add_argument("--qat-method", choices=("rtn", "clip"), default="clip",
                    help="QAT rounding scales (rounding.py)")
    ap.add_argument("--lr-base", type=float, default=None,
                    help="learning rate of the released weights (1e-5)")
    ap.add_argument("--train-pieces", type=int, default=0,
                    help="trainable copies of the K most used expert "
                         "pieces per layer")
    ap.add_argument("--bench-updates", type=int, default=None,
                    help="speed benchmark: this many updates, no evals")
    ap.add_argument("--data-seed", type=int, default=3000)
    ap.add_argument("--heads", type=float, default=TARGET["heads"],
                    help="head bytes kept per document (unit mode: "
                         "round(16 x heads) whole units)")
    ap.add_argument("--head-mode", choices=("unit", "piece"),
                    default="unit")
    ap.add_argument("--vocab-ids", default=None,
                    help="kept output rows (vocab_coverage.py --ids-out): "
                         "train and evaluate with them + prompt rows")
    ap.add_argument("--split", action="store_true",
                    help="linear attention: one unit per value head")
    ap.add_argument("--split-ramp", type=float, default=0.5,
                    help="share of the tokens over which r goes 1 -> 0 "
                         "(0: split from the start)")
    ap.add_argument("--plan", choices=("ws", "arms", "main", "diag",
                                       "suite", "evala", "evalb1",
                                       "evalb2", "qat", "qdiag",
                                       "qfix", "qgptq", "qdecide",
                                       "qstack", "qklrank", "qatkl"),
                    default="ws")
    ap.add_argument("--old-target", action="store_true",
                    help="arms plan: also the last run's target at start")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.part is None:
        a.part = a.out + ".part"
    global PIECE_W
    if a.tiny:
        NEW = 2
        PIECE_W = 4
    TARGET.update(heads=a.heads, head_mode=a.head_mode)
    for c in ("arm", "arm_h50", "arm_h100"):
        CONFIGS[c]["head_mode"] = a.head_mode
        CONFIGS[c]["vocab"] = a.vocab_ids is not None
    CONFIGS["arm"]["heads"] = a.heads
    if not a.tiny:
        qa.ensure_packages()
    dev = "cpu" if a.tiny else "cuda"
    torch.manual_seed(0)
    model, tok = qa.load(a, dev)
    if a.tiny:
        model.config.use_cache = False
    part = torch.load(a.part, weights_only=False) if os.path.exists(
        a.part) else None
    if a.init and part is None and not os.path.exists(a.init):
        fetch_init(a)
    init = torch.load(a.init, weights_only=False, mmap=True) if (
        a.init and part is None) else None
    res = part["results"] if part else {"evals": {}}
    res["args"] = vars(a)
    # a QWEN_WS result (2026-10-21 arms): its piece order, new-expert
    # sources and every trained tensor; else a QWEN_PIECES result
    ws_init = init is not None and "perm16" in init
    if part:
        held, held_hash = part["held"], part["held_hash"]
        perm16, src_new, imp = part["perm16"], part["src_new"], part["imp"]
        pimp = part.get("pimp")
        log(f"resume {part['resume'] + 1}: {part['tokens'] / 1e6:.1f}M "
            f"tokens, update {part['update']}")
    else:
        held, held_hash = qp.held_out(tok, a)
        calib = qp.Mix(tok, 555, 2, a.seq, a.tiny, exclude=held_hash)
        rows = [calib.next(dev)[0] for _ in range(max(1, a.calib_rows // 2))]
        del calib
        imp = qa.importance(model, rows)
        pimp = piece_importance(model, rows)
        if ws_init:
            perm16, src_new = init["perm16"], init["src_new"]
            log(f"init: piece order and new-expert sources from {a.init}")
        else:
            G, cnt = activation_stats(model, rows)
            if init is not None:
                perm4 = init["perm"]
            else:
                perm4 = qp.cluster(model, rows)[0]
            perm16, src_new = [], []
            for li in range(len(G)):
                perm16.append(fine_perm(G[li], perm4[li]).short().cpu())
                src_new.append(cnt[li].topk(min(NEW, cnt[li].numel()))
                               .indices.cpu())
                G[li] = None
            perm16 = torch.stack(perm16)
            src_new = torch.stack(src_new)
            del G
            log(f"split into {FINE} pieces per expert; new experts copy the"
                f" most used: layer 0 {src_new[0].tolist()}")
        if not a.train_pieces:
            del rows
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    install(model, perm16, None if ws_init else init, src_new, imp, pimp)
    R.held_hash = held_hash
    if a.mmlu_kl:
        R.mmlu = mmlu_rows(tok, a)
        log(f"MMLU-style rows: {len(R.mmlu[0])}, "
            f"{sum(map(len, R.mmlu[1]))} scored answers")
    if a.split:
        for m, _, _, _ in attn_units(model):
            if m.h_kind == "linear":
                m.split = m.num_v_heads // m.num_k_heads
    if a.vocab_ids:
        R.vocab = torch.load(a.vocab_ids)["ids"].long().to(dev)
        log(f"vocab: {R.vocab.numel()} kept output rows + prompt rows")
    tp_ids = (part.get("tp_ids") if part else
              init.get("train_pieces") if init is not None else None)
    if tp_ids is not None:
        add_train_pieces(model, tp_ids)
    params = trainable(model)
    for p in model.parameters():
        p.requires_grad_(False)
    for _, p, _ in params:
        p.requires_grad_(True)
    n_train = sum(p.numel() for _, p, _ in params)
    bl = blocks(model)
    E, F_, _, w, H = bl[0].experts.gu.shape
    log(f"pieces: {(E + NEW) * F_} per layer (new {NEW * F_}), width {w}, "
        f"{piece_bytes(H, w)} bytes at 4 bits; trainable "
        f"{n_train / 1e9:.3f}B")
    # the teacher's own embedding and head when the student's are rounded
    # before a held-out pass (QAT, the rounding diagnosis)
    swap = make_swap(model, params, a.qat or a.plan in EVAL_ONLY)
    if init is not None:
        if ws_init:
            n_ok, missing = load_ws(params, init)
            log(f"init: {n_ok} tensors from {a.init}; new (kept at their "
                f"start values): {len(missing)} ({missing[:3]}...)")
        else:
            log(f"init: {load_init(params, init)} tensors from {a.init}")
        del init
    if a.train_pieces and tp_ids is None:
        tp_ids = count_pieces(model, rows[:8], a.train_pieces)
        del rows
        add_train_pieces(model, tp_ids)
        have = {n for n, _, _ in params}
        for item in trainable(model):
            if item[0] not in have:
                item[1].requires_grad_(True)
                params.append(item)
        n_tp = sum(b.tp_gu.numel() + b.tp_dn.numel() for b in bl)
        log(f"train pieces: {tp_ids.shape[1]} most used per layer "
            f"({n_tp / 1e6:.0f}M weights), layer 0 {tp_ids[0][:8].tolist()}")
    qp.LR.update(LR)
    if a.lr_base:
        qp.LR["base"] = a.lr_base
        log(f"lr base {a.lr_base:g}")
    opt = OffloadAdam(params)
    if part:
        with torch.no_grad():
            for n, p, _ in params:
                p.copy_(part["train"][n])
        opt.load(part["opt"])
    qat = QAT(model, a.qat_method) if a.qat else None
    if qat is not None:
        log(f"QAT: {len(qat.ps)} tensors rounded in the student's training "
            f"passes ({sum(p.numel() for p in qat.ps) / 1e9:.2f}B weights, "
            f"{qat.method} scales)")
    if torch.cuda.is_available():
        log(f"memory after setup: {torch.cuda.memory_allocated() / 2 ** 30:.1f}"
            f" GiB on the GPU, optimizer states on the CPU "
            f"({4 * n_train / 2 ** 30:.1f} GiB)")
    qp.save_experts(model, a.experts_dir)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    total = int(a.tokens)
    per_update = a.rows * a.seq * a.accum
    n_updates = math.ceil(total / per_update)
    if a.bench_updates:
        n_updates = a.bench_updates
    plans = {"ws": (PLAN_START, PLAN_MID, PLAN_END),
             "arms": (ARMS_START + (OLD_START if a.old_target else []),
                      ARMS_MID, ARMS_END),
             "main": (ARMS_MID, ARMS_MID, MAIN_END),
             "diag": (DIAG, DIAG, DIAG),
             "suite": (SUITE, SUITE, SUITE),
             "qat": (QAT_START, QAT_START, QAT_END),
             "qatkl": (QATKL_MID, QATKL_MID, QAT_END),
             **{k: (v, v, v) for k, v in EVAL_PLANS.items()}}[a.plan]
    evals = {0: plans[0], n_updates // 2: plans[1], n_updates: plans[2]}
    if a.bench_updates or not a.tasks:
        evals = {k: [(c, []) for c, _ in v] for k, v in evals.items()}
    if a.bench_updates:
        # speed benchmark: training only, then a small timed eval of each
        # kind (5 MMLU questions per subject, 5 GSM8K problems)
        evals = {n_updates: [("target", [("mmlu", 5), ("gsm8k", 5)]),
                             ("free", [("mmlu", 5), ("gsm8k", 5)])]}
    u = part["update"] if part else 0
    tokens = part["tokens"] if part else 0
    resume = part["resume"] + 1 if part else 0
    data_state = part.get("data") if part else None
    vcount = part["vcount"] if part else torch.zeros(
        model.lm_head.weight.shape[0], dtype=torch.long)
    del part
    gc.collect()
    data = qp.Mix(tok, a.data_seed, a.rows, a.seq, a.tiny, state=data_state,
                  exclude=held_hash)
    rng = random.Random(a.data_seed * 31 + resume)
    B, accum = a.rows, a.accum

    def state():
        return {"update": u, "tokens": tokens, "resume": resume,
                "perm16": perm16, "src_new": src_new, "imp": imp,
                "pimp": pimp,
                "held": held, "held_hash": held_hash,
                "data": dict(data.state), "vcount": vcount,
                "results": res,
                "train": {n: p.detach().cpu() for n, p, _ in params},
                "tp_ids": tp_ids,
                "opt": opt.state()}

    def vocab_ids():
        if R.vocab is not None:
            return R.vocab.cpu()
        k = 32 if a.tiny else 32768
        return vcount.topk(min(k, vcount.numel())).indices

    def ramp():
        """Split ramp: r = 1 -> 0 over --split-ramp of the tokens."""
        if a.split:
            R.split_r = (0.0 if a.split_ramp <= 0 else
                         max(0.0, 1 - tokens / (a.split_ramp * total)))
    ramp()

    last_save = time.time()
    t_log, tok_log = time.time(), tokens
    acc = [0.0] * 5
    while True:
        ramp()
        if u in evals and str(u) not in res["evals"]:
            if a.split:
                log(f"split r {R.split_r:.3f} at update {u}")
            res["evals"][str(u)] = evaluate_at(
                model, tok, swap, held, a, dev,
                f"update {u} ({tokens / 1e6:.0f}M tokens)", evals[u], opt,
                vocab_ids())
            if a.plan not in EVAL_ONLY:
                qp.save_part(a.part, state())
            last_save = time.time()
        if u >= n_updates:
            break
        lam = COVER * min(1.0, tokens / (COVER_RAMP * total))
        if qat is not None:
            qat.round()
        try:
            for _ in range(accum):
                x, docs = data.next(dev)
                if x.shape[0] != B:
                    x = x[:B]
                    docs = docs[:B]
                vcount += torch.bincount(x.reshape(-1).cpu(),
                                         minlength=vcount.numel())
                R.split_calls = 0
                r = train_step(model, swap, x, docs, accum, lam, rng)
                check_split(model)
                for i, v in enumerate(r):
                    acc[i] += v
                acc[4] += 1
        except torch.OutOfMemoryError:
            for _, p, _ in params:
                p.grad = None
            gc.collect()
            torch.cuda.empty_cache()
            if B == 1:
                raise
            B, accum = B // 2, accum * 2
            data = qp.Mix(tok, a.data_seed, B, a.seq, a.tiny,
                          state=dict(data.state), exclude=held_hash)
            log(f"OOM: {B} rows x {accum} micro-batches per update")
            continue
        finally:
            if qat is not None:
                qat.restore()
        gn = opt.step(qp.lr_mult(u, n_updates))
        u += 1
        tokens += B * a.seq * accum
        if u % 20 == 0 or u == 1 or a.bench_updates:
            dt = time.time() - t_log
            mem = (torch.cuda.max_memory_allocated() / 2 ** 30
                   if dev == "cuda" else 0)
            nn_ = acc[4]
            new_n = sum(float(b.new_dn.float().norm()) for b in bl)
            log(f"update {u}/{n_updates} tokens {tokens / 1e6:.2f}M kl "
                f"{acc[0] / nn_:.4f} ce1 {acc[1] / nn_:.3f} ce2 "
                f"{acc[2] / nn_:.3f} cover {acc[3] / nn_:.3f} lam "
                f"{lam:.4f} gnorm {gn:.3f} lr x{qp.lr_mult(u, n_updates):.3f}"
                f" new-down norm {new_n:.3f} "
                + (f"split r {R.split_r:.3f} " if a.split else "")
                + f"{(tokens - tok_log) / dt:.0f} tok/s peak {mem:.1f} GB")
            t_log, tok_log = time.time(), tokens
            acc = [0.0] * 5
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
        if time.time() - last_save > qp.PART_EVERY:
            qp.save_part(a.part, state())
            last_save = time.time()
        if a.stop_after is not None and u == a.stop_after:
            qp.save_part(a.part, state())
            log(f"stop-after {u}: .part saved, exiting")
            sys.exit(3)
    if not a.bench_updates and a.plan not in EVAL_ONLY:
        res["train_weights"] = {n: p.detach().to(torch.bfloat16).cpu()
                                for n, p, _ in params}
    res["perm16"], res["src_new"] = perm16, src_new
    res["vocab_ids"] = vocab_ids()
    if tp_ids is not None:
        res["train_pieces"] = tp_ids
    torch.save(res, a.out)
    print(json.dumps(qp.strip_logs({k: v for k, v in res.items()
                                    if k not in ("train_weights", "perm16",
                                                 "src_new", "vocab_ids")}),
                     default=str)[:20000], flush=True)
    log(f"done: {tokens / 1e6:.1f}M tokens, {u} updates")
    print("done: qwen ws", flush=True)


if __name__ == "__main__":
    main()
