"""Qwen3.5-35B-A3B with each expert split into 4 pieces, 4-bit, top-8 pieces
(the bytes of 2 whole experts), healed by distillation (2026-10-17).

Split. An expert is down(silu(gate(x)) * up(x)) with 512 inner units; its
output is a sum over units, so 4 groups of 128 units are 4 smaller experts
whose outputs add up exactly to the original. Units that are active on the
same tokens go together: balanced k-means (4 groups of exactly 128) on the
cosine similarity of the units' |activation| profiles over calibration text
(MoEfication, Zhang et al. 2022). Storage, per layer:
  gu (E, 4, 2, 128, 2048)   piece view (1024, 256, 2048) = [gate; up] rows
  dn (E, 4, 2048, 128)      piece view (1024, 2048, 128)
Layer views are the same tensors, so the teacher still runs whole experts.

Teacher: the released model, top-8 whole experts, bf16 experts, the
original attention / shared experts (kept as frozen copies, swapped in by
pointer for the teacher pass). Student: a 1024-way router per layer,
top-8 pieces, expert weights rounded to 4 bits on the fly (symmetric, one
scale per 128 input weights), mixing weights = top-8 probabilities
rescaled to sum to 1, times a learned per-layer factor started at 4. The
router starts as a copy of the parent row for each of the 4 pieces, so
at step 0 the student picks exactly the 4 pieces of its top-2 parents and
equals the top-2 model (before rounding).

Trained: attention, routers, shared experts and their gates, the factor.
The expert bank stays as released (only rounded for the student).
Loss per token = KL(teacher || student) on the next-token distribution
  + 0.1 x contribution loss: cross-entropy between the student router's
    softmax and the teacher's 32 candidate pieces (its top-8 experts x 4),
    weighted by each piece's measured output length in the teacher pass
  - lambda x mutual information between document and piece: spread of the
    average usage over all documents minus the average spread within each
    document (ModuleFormer, Shen et al. 2023; Mod-Squad, Chen et al. 2023);
    lambda ramps from 0 to 0.01 over the first 30% of tokens.

Evals at 0 / 50% / 100% of the tokens: KL to the teacher on held-out text,
the routing log (pieces picked, next-layer guess = layer L+1's router on
layer L's input, next-token guess from layer 30's state through the head),
distinct pieces per document, then MMLU 5-shot and GSM8K 5-shot (first 400)
with the experts rounded in place (restored from a disk copy afterwards).

Matmuls: rows grouped per piece and padded to the largest group, then one
batched matmul per matrix (torch.bmm). On the G4 (sm_120) the grouped
kernel is a per-expert fallback, which would mean 1024 calls per matrix.

Resumable: a .part (trainable weights + Adam states, bf16) every 90 min.
    python qwen_pieces.py --out /content/qwen_pieces_s0.pt   (queue QWEN_PIECES)
CPU checks on a tiny random Qwen3.5-MoE: remote_experts/test_qwen_pieces.py
"""
import argparse
import gc
import json
import math
import os
import queue
import random
import sys
import threading
import time
import types

import qwen_stage_a as qa

log = qa.log
P = 4                   # pieces per expert
PARENTS = 2             # student budget in whole experts: top-(PARENTS*P) pieces
BITS, GROUP = 4, 128
ALPHA = 0.1             # contribution loss weight
LAMBDA = 0.01           # mutual-information loss weight after the ramp
MI_RAMP = 0.3           # share of the tokens over which lambda ramps from 0
LR = {"base": 1e-5, "router": 1e-4, "scale": 1e-3}
WARMUP = 100            # updates
PART_EVERY = 90 * 60    # seconds between .part saves
TASKS = [("mmlu", 5, None), ("gsm8k", 5, 400)]
# (name, share); files, field and skipped heads in data_files.SOURCES
MIX = (("fineweb", 0.70), ("finemath", 0.15), ("code", 0.10), ("wiki", 0.05))
HELD = {"fineweb": 48, "finemath": 8, "code": 4, "wiki": 4}
HELD_T = 1024           # held-out document length (tokens)


class S:
    """Switches read by the patched MoE blocks."""
    mode = "student"        # "teacher" | "student"
    k_teacher = 8
    k_student = PARENTS * P
    fq = False              # student: round expert weights to 4 bits on the fly
    collect = False         # teacher: keep candidates + contributions
    train = False           # student: compute the router losses
    docs = None             # (N,) document index per token
    losses = {}             # layer -> (contribution CE, mutual information)
    record = None           # layer -> list of (N, k) picks, or None
    guess = None            # layer -> list of (N, k) next-layer guesses


# ---------------------------------------------------------------- pieces

def fake_quant(w, bits=BITS, group=GROUP):
    """Symmetric round-to-nearest, one scale per `group` input weights
    (the last dimension), as qwen_stage_a.quantize_experts."""
    import torch
    qmax = 2 ** (bits - 1) - 1
    g = min(group, w.shape[-1])
    v = w.float().reshape(*w.shape[:-1], -1, g)
    s = v.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qmax
    q = torch.clamp(torch.round(v / s), -qmax, qmax)
    return (q * s).reshape(w.shape).to(w.dtype)


_FQ = [None]


def fq_layer(W, chunk=64, ids=None):
    """fake_quant of the stack W (n, out, in), or of W[ids], `chunk` rows of
    the stack at a time: full chunks through the compiled kernel (CUDA),
    a shorter tail eager, so varying sizes never recompile."""
    import torch
    n = W.shape[0] if ids is None else ids.numel()
    if _FQ[0] is None and W.is_cuda and n >= chunk:
        _FQ[0] = fake_quant
        try:
            f = torch.compile(fake_quant, dynamic=False)
            x = W[:chunk] if ids is None else W[ids[:chunk]]
            yc, ye = f(x).float(), fake_quant(x).float()
            # the fused kernel may divide differently and round a tie
            # the other way: accept at most one step on a few weights
            step = x.float().reshape(*x.shape[:-1], -1, min(
                GROUP, x.shape[-1])).abs().amax(-1).max() / (
                2 ** (BITS - 1) - 1)
            d = (yc - ye).abs()
            frac = float((d > 0).float().mean())
            if float(d.max()) <= float(step) * 1.01 and frac < 1e-2:
                _FQ[0] = f
                log(f"fq: compiled rounding, {frac:.2e} of weights "
                    f"one step apart from eager (ties)")
            else:
                log(f"fq: compiled rounding differs ({frac:.2e}, max "
                    f"{float(d.max()):.3g}), using eager")
        except Exception as ex:                       # noqa: BLE001
            log(f"fq: compile failed ({type(ex).__name__}), eager")
    fused = _FQ[0] or fake_quant
    ev = None
    if W.is_cuda and TIMES is not None:
        ev = (torch.cuda.Event(enable_timing=True),
              torch.cuda.Event(enable_timing=True))
        ev[0].record()
    with torch.no_grad():
        out = W.new_empty((n,) + tuple(W.shape[1:]))
        for i in range(0, n, chunk):
            src = W[i:i + chunk] if ids is None else W[ids[i:i + chunk]]
            out[i:i + chunk] = (fused if src.shape[0] == chunk
                                else fake_quant)(src)
    if ev:
        ev[1].record()
        TIMES["fq_events"].append(ev)
    return out


TIMES = None        # {"teacher": s, "student": s, "fq_events": [...]}


def piece_bytes(H, w, bits=BITS):
    n = 3 * H * w
    return n * bits // 8 + (n // min(GROUP, w)) * 2 if bits else n * 2


def pad_dispatch(ids, n):
    """Rows with group ids `ids` (S,) -> (order, slot, C): rows sorted by
    group (stable), slot = group * C + rank within the group, C = largest
    group rounded up to 8."""
    import torch
    counts = torch.bincount(ids, minlength=n)
    C = max(8, -(-int(counts.max().item()) // 8) * 8)
    order = torch.argsort(ids, stable=True)
    ids_s = ids[order]
    start = torch.cumsum(counts, 0) - counts
    rank = torch.arange(ids.numel(), device=ids.device) - start[ids_s]
    return order, ids_s * C + rank, C


def padded(x, order, slot, k, n, C):
    """(n, C, H): token rows for each pick, grouped and zero-padded."""
    H = x.shape[-1]
    z = x.new_zeros(n * C, H)
    return z.index_put((slot,), x[order // k]).view(n, C, H)


def bucket_plan(ids, n):
    """Picks with group ids (S,) -> (groups, order, buckets).

    groups: the active groups (any picks), busiest first. order: the picks
    sorted by that. Groups are cut into size classes (capacity 8, 16, 32,
    ... >= their pick count); each class is one batched multiply padded to
    its capacity, so padding is at most 2x (one capacity for all, as
    before, padded 1024 pieces to the busiest one: 8 s per 4k-token
    micro-batch on the G4). buckets: (a, b, cap, p0, p1, slot) for groups
    a..b-1, sorted picks p0..p1-1, slot = row in the (b-a, cap) block."""
    import torch
    counts = torch.bincount(ids, minlength=n)
    cs, groups = torch.sort(counts, descending=True)
    ch = cs.tolist()
    m = sum(1 for c in ch if c > 0)
    groups = groups[:m]
    rank = torch.full((n,), -1, dtype=torch.long, device=ids.device)
    rank[groups] = torch.arange(m, device=ids.device)
    pr = rank[ids]
    order = torch.argsort(pr, stable=True)
    pr_s = pr[order]
    starts, acc = [], 0
    for c in ch[:m]:
        starts.append(acc)
        acc += c
    st = torch.tensor(starts, dtype=torch.long, device=ids.device)
    rank_in = torch.arange(ids.numel(), device=ids.device) - st[pr_s]

    def cap_of(c):
        return max(8, 1 << (c - 1).bit_length())
    buckets = []
    a = 0
    while a < m:
        cap = cap_of(ch[a])
        b = a
        while b < m and cap_of(ch[b]) == cap:
            b += 1
        p0, p1 = starts[a], starts[b - 1] + ch[b - 1]
        slot = (pr_s[p0:p1] - a) * cap + rank_in[p0:p1]
        buckets.append((a, b, cap, p0, p1, slot))
        a = b
    return groups, order, buckets


def bucket_rows(x, rows, slot, nb, cap):
    """(nb, cap, H): token rows placed at their slots, zero elsewhere."""
    H = x.shape[-1]
    return x.new_zeros(nb * cap, H).index_put((slot,), x[rows]).view(
        nb, cap, H)


def teacher_moe(blk, x):
    """Released routing, whole experts (layer view), bf16. With S.collect,
    keeps the 32 candidate pieces and each one's output length."""
    import torch
    import torch.nn.functional as F
    ex = blk.experts
    E, Pp, _, w, H = ex.gu.shape
    N = x.shape[0]
    p = torch.softmax(F.linear(x, blk.t_router).float(), -1)
    top, idx = p.topk(S.k_teacher, -1)
    top = top / top.sum(-1, keepdim=True)
    k = idx.shape[1]
    groups, order, buckets = bucket_plan(idx.reshape(-1), E)
    GU = ex.gu.view(E, Pp * 2 * w, H)[groups]
    DN = ex.dn[groups]                                       # (m, P, H, w)
    ys, ns = [], []
    for a, b, cap, p0, p1, slot in buckets:
        X = bucket_rows(x, order[p0:p1] // k, slot, b - a, cap)
        h = torch.bmm(X, GU[a:b].transpose(1, 2)).view(b - a, cap, Pp, 2, w)
        h = F.silu(h[:, :, :, 0]) * h[:, :, :, 1]           # (nb, cap, P, w)
        tot, norms = 0, []
        for j in range(Pp):
            Y = torch.bmm(h[:, :, j], DN[a:b, j].transpose(1, 2))
            Y = Y.reshape(-1, H)[slot]
            if S.collect:
                norms.append(Y.float().norm(dim=-1))
            tot = tot + Y.float()
        ys.append(tot)
        if S.collect:
            ns.append(torch.stack(norms, -1))
    inv = torch.argsort(order)
    wt = top.reshape(-1, 1)
    Y = torch.cat(ys)[inv] * wt                              # (N*k, H) fp32
    if S.collect:
        blk.t_ids = (idx[..., None] * Pp
                     + torch.arange(Pp, device=x.device)).reshape(N, k * Pp)
        blk.t_c = (torch.cat(ns)[inv] * wt).reshape(N, k * Pp)
    return Y.view(N, k, H).sum(1).to(x.dtype)


def entropy(q):
    return -(q * q.clamp_min(1e-12).log()).sum(-1)


def student_moe(blk, x):
    import torch
    import torch.nn.functional as F
    ex = blk.experts
    E, Pp, _, w, H = ex.gu.shape
    n, N, k = E * Pp, x.shape[0], S.k_student
    logits = F.linear(x, blk.gate.weight).float()             # (N, n)
    p = torch.softmax(logits, -1)
    top, idx = p.topk(k, -1)
    wts = top / top.sum(-1, keepdim=True) * blk.scale
    groups, order, buckets = bucket_plan(idx.reshape(-1), n)
    GU, DN = ex.gu.view(n, 2 * w, H), ex.dn.view(n, H, w)
    if S.fq:                    # only the active pieces, gathered + rounded
        GU, DN = fq_layer(GU, ids=groups), fq_layer(DN, ids=groups)
    else:
        GU, DN = GU[groups], DN[groups]
    ys = []
    for a, b, cap, p0, p1, slot in buckets:
        X = bucket_rows(x, order[p0:p1] // k, slot, b - a, cap)
        h = torch.bmm(X, GU[a:b].transpose(1, 2)).view(b - a, cap, 2, w)
        h = F.silu(h[:, :, 0]) * h[:, :, 1]
        ys.append(torch.bmm(h, DN[a:b].transpose(1, 2)).reshape(-1, H)[slot])
    Y = torch.cat(ys)[torch.argsort(order)]
    out = (Y.view(N, k, H) * wts[..., None].to(Y.dtype)).sum(1)
    if S.train:
        ce = logits.new_zeros(())
        if getattr(blk, "t_ids", None) is not None:
            tgt = blk.t_c / blk.t_c.sum(-1, keepdim=True).clamp_min(1e-12)
            logp = torch.log_softmax(logits, -1)
            ce = -(tgt * logp.gather(1, blk.t_ids)).sum(-1).mean()
        docs = S.docs
        D = int(docs.max().item()) + 1
        cnt = torch.bincount(docs, minlength=D).float()
        u = (p.new_zeros(D, n).index_add(0, docs, p)
             / cnt.clamp_min(1)[:, None])
        mi = entropy(p.mean(0)) - (cnt / cnt.sum() * entropy(u)).sum()
        S.losses[blk.idx] = (ce, mi)
    if S.record is not None:
        S.record[blk.idx].append(idx.short().cpu())
        if blk.next is not None:
            g = F.linear(x, blk.next[0].gate.weight).topk(k, -1).indices
            S.guess[blk.idx].append(g.short().cpu())
    return out


def moe_forward(self, hidden_states):
    import torch
    B, T, H = hidden_states.shape
    x = hidden_states.reshape(-1, H)
    shared = (torch.sigmoid(self.shared_expert_gate(x))
              * self.shared_expert(x))
    y = teacher_moe(self, x) if S.mode == "teacher" else student_moe(self, x)
    return (y + shared).view(B, T, H)


# ---------------------------------------------------------------- split

def moe_blocks(model):
    return [ly.mlp for ly in model.model.layers]


def balanced_greedy(score, cap):
    """score (E, I, P) -> (E, I) group per unit, exactly `cap` units per
    group: pairs taken best-first, skipping full groups and placed units."""
    import torch
    E, I, Pp = score.shape
    order = score.reshape(E, -1).argsort(-1, descending=True)
    unit, grp = order // Pp, order % Pp
    assign = torch.full((E, I), -1, dtype=torch.long, device=score.device)
    count = torch.zeros(E, Pp, dtype=torch.long, device=score.device)
    for t in range(I * Pp):
        u, g = unit[:, t:t + 1], grp[:, t:t + 1]
        cur = assign.gather(1, u)
        ok = (cur < 0) & (count.gather(1, g) < cap)
        assign.scatter_(1, u, torch.where(ok, g, cur))
        count.scatter_add_(1, g, ok.long())
    return assign


def balanced_kmeans(G, Pp=P, iters=10):
    """G (E, I, I): summed outer products of |activation| per expert ->
    (assign (E, I), mean within-group similarity, same for index order)."""
    import torch
    E, I, _ = G.shape
    cap = I // Pp
    d = G.diagonal(dim1=1, dim2=2).clamp_min(1e-12).sqrt()
    cos = G / (d[:, :, None] * d[:, None, :])
    feat = cos / cos.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    base = (torch.arange(I, device=G.device) // cap).expand(E, I).clone()
    assign = base

    def within(a):
        same = (a[:, :, None] == a[:, None, :]).float()
        return float((cos * same).sum() / same.sum())

    for _ in range(iters):
        oh = torch.nn.functional.one_hot(assign, Pp).float()       # (E, I, P)
        cent = torch.bmm(oh.transpose(1, 2), feat)                 # (E, P, I)
        cent = cent / cent.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        new = balanced_greedy(torch.bmm(feat, cent.transpose(1, 2)), cap)
        if torch.equal(new, assign):
            break
        assign = new
    return assign, within(assign), within(base)


def cluster(model, rows):
    """Per layer and expert: the permutation of the 512 units that puts
    each piece's 128 units together, piece-major. -> (L, E, I) int16."""
    import torch
    import torch.nn.functional as F
    blocks = moe_blocks(model)
    ex0 = blocks[0].experts
    E, I2, H = ex0.gate_up_proj.shape
    I = I2 // 2
    k = blocks[0].gate.top_k
    G = [torch.zeros(E, I, I, device=ex0.gate_up_proj.device)
         for _ in blocks]
    hooks = []
    for li, b in enumerate(blocks):
        def pre(mod, args, li=li):
            x = args[0].reshape(-1, H)
            p = torch.softmax(F.linear(x, mod.gate.weight).float(), -1)
            idx = p.topk(k, -1).indices
            order, slot, C = pad_dispatch(idx.reshape(-1), E)
            X = padded(x, order, slot, k, E, C)
            h = torch.bmm(X, mod.experts.gate_up_proj.transpose(1, 2))
            h = (F.silu(h[..., :I]) * h[..., I:]).float().abs()  # (E, C, I)
            G[li] += torch.bmm(h.transpose(1, 2), h)
        hooks.append(b.register_forward_pre_hook(pre))
    t = time.time()
    with torch.no_grad():
        for x in rows:
            model(input_ids=x)
    for hk in hooks:
        hk.remove()
    log(f"split: activation profiles from {sum(r.numel() for r in rows)} "
        f"tokens ({time.time() - t:.0f} s)")
    t = time.time()
    perms, sims = [], []
    for li in range(len(blocks)):
        a, s_in, s_base = balanced_kmeans(G[li])
        G[li] = None
        Iar = torch.arange(I, device=a.device)
        perms.append(torch.argsort(a * I + Iar, -1).short().cpu())
        sims.append((s_in, s_base))
    m_in = sum(s for s, _ in sims) / len(sims)
    m_base = sum(s for _, s in sims) / len(sims)
    log(f"split: balanced k-means done ({time.time() - t:.0f} s); mean "
        f"within-piece similarity {m_in:.4f} (index order {m_base:.4f})")
    return torch.stack(perms), {"within": m_in, "within_index_order": m_base}


def regroup(blk, perm):
    """Fused (E, 2I, H) / (E, H, I) experts -> gu (E, P, 2, w, H) and
    dn (E, P, H, w) with units in `perm` order (E, I)."""
    import torch
    from torch import nn
    ex = blk.experts
    W, D = ex.gate_up_proj.data, ex.down_proj.data
    E, I2, H = W.shape
    I = I2 // 2
    w = I // P
    idx = perm.to(W.device).long()
    ix = idx[..., None].expand(E, I, H)
    g = torch.gather(W[:, :I], 1, ix).view(E, P, w, H)
    u = torch.gather(W[:, I:], 1, ix).view(E, P, w, H)
    gu = torch.stack([g, u], 2)
    del g, u
    d = torch.gather(D, 2, idx[:, None, :].expand(E, H, I))
    dn = d.view(E, H, P, w).permute(0, 2, 1, 3).contiguous()
    del d
    del ex.gate_up_proj, ex.down_proj
    ex.gu = nn.Parameter(gu, requires_grad=False)
    ex.dn = nn.Parameter(dn, requires_grad=False)


def install(model, perm):
    """Regroup every layer, add the piece router (parent rows copied), the
    teacher's router (frozen), the mixing factor, and patch forward."""
    import torch
    from torch import nn
    blocks = moe_blocks(model)
    S.k_teacher = blocks[0].gate.top_k
    for li, b in enumerate(blocks):
        regroup(b, perm[li])
        W = b.gate.weight.data
        b.register_buffer("t_router", W.clone(), persistent=False)
        b.gate.weight = nn.Parameter(W.repeat_interleave(P, 0).contiguous())
        b.gate.num_experts = W.shape[0] * P
        b.gate.top_k = S.k_student
        b.scale = nn.Parameter(torch.tensor(float(P), device=W.device))
        b.idx = li
        b.t_ids = b.t_c = None
        b.next = None
        b.forward = types.MethodType(moe_forward, b)
        gc.collect()
        if W.is_cuda:
            torch.cuda.empty_cache()
    for b, nb in zip(blocks, blocks[1:]):
        b.next = [nb]                   # a list: not registered as a child


def save_experts(model, d):
    import torch
    os.makedirs(d, exist_ok=True)
    for li, b in enumerate(moe_blocks(model)):
        torch.save({"gu": b.experts.gu.data.cpu(),
                    "dn": b.experts.dn.data.cpu()}, f"{d}/L{li:02d}.pt")


def round_experts(model):
    for b in moe_blocks(model):
        ex = b.experts
        E, Pp, _, w, H = ex.gu.shape
        ex.gu.data = fq_layer(ex.gu.data.view(E * Pp, 2 * w, H)).view(
            ex.gu.shape)
        ex.dn.data = fq_layer(ex.dn.data.view(E * Pp, H, w)).view(
            ex.dn.shape)


def restore_experts(model, d):
    import torch
    for li, b in enumerate(moe_blocks(model)):
        z = torch.load(f"{d}/L{li:02d}.pt")
        b.experts.gu.data.copy_(z["gu"])
        b.experts.dn.data.copy_(z["dn"])


# ---------------------------------------------------------------- training

def trainable(model):
    """-> [(name, param, lr key)]; attention, routers, shared experts and
    their gates, mixing factors."""
    out = []
    for li, ly in enumerate(model.model.layers):
        att = getattr(ly, "self_attn", None) or ly.linear_attn
        mods = [("attn", att), ("shared", ly.mlp.shared_expert),
                ("sgate", ly.mlp.shared_expert_gate)]
        for tag, m in mods:
            for n, p in m.named_parameters():
                out.append((f"{li}.{tag}.{n}", p, "base"))
        out.append((f"{li}.router", ly.mlp.gate.weight, "router"))
        out.append((f"{li}.scale", ly.mlp.scale, "scale"))
    return out


class Swap:
    """The teacher's attention and shared experts: frozen copies of the
    released weights. On CUDA the copies live in pinned CPU memory and go
    to the GPU only for the teacher pass (2.9 GB, ~0.1 s), so the student
    pass has that memory; elsewhere they are exchanged by pointer."""

    def __init__(self, params):
        self.params = [p for n, p, k in params if k == "base"]
        self.cuda = self.params[0].is_cuda
        self.orig = [p.data.cpu().pin_memory() if self.cuda
                     else p.data.clone() for p in self.params]
        self.held = None                # the trained weights while swapped

    def __call__(self):
        if not self.cuda:
            for i, p in enumerate(self.params):
                p.data, self.orig[i] = self.orig[i], p.data
            return
        if self.held is None:
            self.held = [p.data for p in self.params]
            for p, o in zip(self.params, self.orig):
                p.data = o.to(p.device, non_blocking=True)
        else:
            for p, h in zip(self.params, self.held):
                p.data = h
            self.held = None


def sr_round(w32, dtype):
    """fp32 -> bf16 with stochastic rounding (an update smaller than the
    bf16 step still moves the weight on average)."""
    import torch
    if dtype == torch.float32:
        return w32
    b = w32.contiguous().view(torch.int32)
    r = torch.randint(0, 1 << 16, b.shape, device=b.device,
                      dtype=torch.int32)
    return ((b + r) & -65536).view(torch.float32).to(dtype)


class Adam:
    """AdamW without weight decay, states in the weights' dtype, weights
    updated in fp32 and stochastically rounded back."""

    def __init__(self, params, betas=(0.9, 0.95), eps=1e-8):
        import torch
        self.params = params
        self.b1, self.b2, self.eps = *betas, eps
        self.m = [torch.zeros_like(p) for _, p, _ in params]
        self.v = [torch.zeros_like(p) for _, p, _ in params]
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
                m32 = m.float().mul_(self.b1).add_(g, alpha=1 - self.b1)
                v32 = v.float().mul_(self.b2).addcmul_(g, g,
                                                       value=1 - self.b2)
                m.copy_(m32)
                v.copy_(v32)
                upd = (m32 / c1) / ((v32 / c2).sqrt() + self.eps)
                w32 = p.data.float().add_(upd, alpha=-LR[key] * lr_mult)
                p.data.copy_(sr_round(w32, p.dtype))
                p.grad = None
        return gn

    def state(self):
        return {"t": self.t,
                "m": {n: m.cpu() for (n, _, _), m in zip(self.params, self.m)},
                "v": {n: v.cpu() for (n, _, _), v in zip(self.params, self.v)}}

    def load(self, st):
        self.t = st["t"]
        for (n, _, _), m, v in zip(self.params, self.m, self.v):
            m.copy_(st["m"][n])
            v.copy_(st["v"][n])


def lr_mult(u, total):
    if u < WARMUP:
        return (u + 1) / WARMUP
    f = min(1.0, (u - WARMUP) / max(1, total - WARMUP))
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * f))


def kl_chunked(tl, sl, chunk=512):
    """mean over tokens of KL(teacher || student), fp32 per chunk."""
    import torch.nn.functional as F
    B, T, _ = tl.shape
    tot = 0
    for c in range(0, T, chunk):
        tp = F.log_softmax(tl[:, c:c + chunk].float(), -1)
        sp = F.log_softmax(sl[:, c:c + chunk].float(), -1)
        tot = tot + (tp.exp() * (tp - sp)).sum()
    return tot / (B * T)


def train_step(model, swap, x, docs, accum, lam):
    """One micro-batch: teacher pass, student pass, backward. -> parts."""
    import torch

    def sync():
        if x.is_cuda:
            torch.cuda.synchronize()
        return time.time()
    t0 = sync()
    model.eval()
    swap()
    S.mode, S.collect = "teacher", True
    try:
        with torch.no_grad():
            tl = model(input_ids=x).logits
    finally:
        swap()
        S.collect = False
    t1 = sync()
    model.train()
    S.mode, S.fq, S.train = "student", True, True
    S.docs = docs.reshape(-1)
    S.losses = {}
    try:
        sl = model(input_ids=x).logits
        kl = kl_chunked(tl, sl)
        del tl
        L = len(S.losses)
        ce = sum(v[0] for v in S.losses.values()) / L
        mi = sum(v[1] for v in S.losses.values()) / L
        loss = kl + ALPHA * ce - lam * mi
        (loss / accum).backward()
        if TIMES is not None:
            t2 = sync()
            TIMES["teacher"] += t1 - t0
            TIMES["student"] += t2 - t1
    finally:
        S.train = S.fq = False
        S.losses = {}
        for b in moe_blocks(model):
            b.t_ids = b.t_c = None
    return float(kl), float(ce), float(mi)


# ---------------------------------------------------------------- data

def source_files(name):
    """-> (fs, kind, field, skip, training files, held-out files)."""
    import data_files as df
    repo, prefix, kind, field, skip = df.SOURCES[name]
    fs, files = df.hf_files(repo, prefix, kind)
    train, held = df.split_files(files)
    return fs, kind, field, skip, train, held


class Mix:
    """Documents from MIX by share, tokenized, end-of-text after each,
    packed into rows of T tokens with a document number per token. Read
    from fixed file positions (data_files.py): `state` = each source's
    position as of the last batch handed out, so a resume continues after
    it and never repeats a document. Documents whose text hash is in
    `exclude` (the held-out set) are skipped. A background thread keeps a
    few batches ready."""

    def __init__(self, tok, seed, B, T, tiny=False, state=None, exclude=()):
        self.tok, self.seed, self.B, self.T, self.tiny = tok, seed, B, T, tiny
        self.state = dict(state or {})
        self.exclude = set(exclude)
        self.skipped = 0
        self.q = queue.Queue(maxsize=8)
        self.rng = random.Random(seed + 7919 * len(self.state))
        self.doc = 0
        self.streams = {}
        threading.Thread(target=self._fill, daemon=True).start()

    def _docs(self):
        if self.tiny:
            while True:
                n = self.rng.randint(5, 3 * self.T)
                yield [self.rng.randrange(10, 1000) for _ in range(n)]
        import data_files as df
        names, shares = [m[0] for m in MIX], [m[1] for m in MIX]
        its = {}
        eos = self.tok.eos_token_id
        while True:
            name = self.rng.choices(names, shares)[0]
            if name not in its:
                fs, kind, field, skip, train, _ = source_files(name)
                self.streams[name] = df.FileStream(
                    fs, train, kind, field, skip, self.seed,
                    self.state.get(name), log=log)
                its[name] = iter(self.streams[name])
            text = next(its[name])
            if self.exclude and df.text_hash(text) in self.exclude:
                self.skipped += 1
                continue
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            yield ids[:8192] + [eos]

    def _fill(self):
        # an error here would otherwise leave next() waiting forever on an
        # empty queue: hand it over, next() raises it
        try:
            self._fill_loop()
        except BaseException as ex:                       # noqa: BLE001
            self.q.put(ex)

    def _fill_loop(self):
        buf, dbuf = [], []
        for ids in self._docs():
            self.doc += 1
            buf += ids
            dbuf += [self.doc] * len(ids)
            n = self.B * self.T
            while len(buf) >= n:
                # every document that starts in this batch was read before
                # this snapshot; the rest of a document cut here is dropped
                # on resume, never repeated
                snap = {k: s.state() for k, s in self.streams.items()}
                self.q.put((buf[:n], dbuf[:n], snap))
                buf, dbuf = buf[n:], dbuf[n:]

    def next(self, dev):
        import torch
        item = self.q.get()
        if isinstance(item, BaseException):
            self.q.put(item)
            raise RuntimeError("data: reader thread failed") from item
        ids, docs, snap = item
        self.state.update(snap)
        x = torch.tensor(ids, device=dev).view(self.B, self.T)
        d = torch.tensor(docs, device=dev).view(self.B, self.T)
        return x, torch.unique(d, return_inverse=True)[1]


def held_out(tok, a):
    """64 documents of >= HELD_T tokens (cut to HELD_T) from the held-out
    file of each source (never trained on). -> ((n, HELD_T) int32, set of
    their text hashes)."""
    import torch
    if a.tiny:
        g = torch.Generator().manual_seed(7)
        return torch.randint(10, 1000, (8, a.held_t), generator=g).int(), set()
    import data_files as df

    def keep(text):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        return ids[:HELD_T] if len(ids) >= HELD_T else None
    rows, hashes = [], set()
    for name, _ in MIX:
        fs, kind, field, skip, _, held = source_files(name)
        for text, ids in df.held_docs(fs, held, kind, field, skip,
                                      HELD[name], keep, log=log):
            rows.append(ids)
            hashes.add(df.text_hash(text))
    return torch.tensor(rows, dtype=torch.int32), hashes


# ---------------------------------------------------------------- eval

def offload(tensors, dev):
    """Move a list of tensors to `dev` in place (by .data)."""
    for t in tensors:
        t.data = t.data.to(dev)


def evaluate_all(model, tok, swap, held, a, dev, tag, exdir, opt=None,
                 prev=None):
    """KL to the teacher on held-out text; then experts rounded in place:
    routing log + benchmarks; experts restored. With `prev` (an eval of
    the same weights whose benchmarks partly failed): only the failed
    benchmarks run, merged into `prev`."""
    import torch
    if prev is not None:
        return redo_tasks(model, tok, swap, a, dev, exdir, opt, prev)
    res = {"tag": tag}
    t = time.time()
    model.eval()
    kls, agree, n = 0.0, 0, 0
    bs = 4
    with torch.no_grad():
        for i in range(0, held.shape[0], bs):
            x = held[i:i + bs].long().to(dev)
            swap()
            S.mode = "teacher"
            try:
                tl = model(input_ids=x).logits
            finally:
                swap()
            S.mode, S.fq = "student", True
            sl = model(input_ids=x).logits
            S.fq = False
            kls += float(kl_chunked(tl, sl)) * x.numel()
            agree += int((tl.argmax(-1) == sl.argmax(-1)).sum())
            n += x.numel()
            del tl, sl
    res["held_kl"] = kls / n
    res["held_top1_agree"] = agree / n
    round_experts(model)
    try:
        res.update(routing_log(model, held, a, dev))
        if a.tasks:
            # the benchmarks' output scores need ~10 GB: park the optimizer
            # states and the teacher's copies in CPU memory meanwhile
            parked = (opt.m + opt.v if opt else []) + (
                [] if swap.cuda else swap.orig)
            offload(parked, "cpu")
            gc.collect()
            if dev == "cuda":
                torch.cuda.empty_cache()
                gb = 2 ** 30
                on = lambda ts: sum(t.numel() * t.element_size()  # noqa: E731
                                    for t in ts if t.is_cuda) / gb
                log(f"memory before benchmarks: allocated "
                    f"{torch.cuda.memory_allocated() / gb:.1f} GB; weights "
                    f"{on(list(model.parameters())):.1f}, buffers "
                    f"{on(list(model.buffers())):.1f}, optimizer "
                    f"{on((opt.m + opt.v) if opt else []):.1f}, teacher "
                    f"copies {on(swap.orig):.1f}")
            try:
                if not a.tiny:
                    qa.TASKS = TASKS
                    res["tasks"] = qa.evaluate(model, tok, a)
            finally:
                offload(parked, dev)
    finally:
        restore_experts(model, exdir)
    res["seconds"] = round(time.time() - t, 1)
    log_eval(res)
    return res


def redo_tasks(model, tok, swap, a, dev, exdir, opt, prev):
    import torch
    failed = [tk for tk in TASKS
              if "error" in prev.get("tasks", {}).get(tk[0], {"error": 1})]
    log(f"redoing failed benchmarks {[tk[0] for tk in failed]} of "
        f"{prev['tag']}")
    model.eval()
    round_experts(model)
    parked = (opt.m + opt.v if opt else []) + (
        [] if swap.cuda else swap.orig)
    offload(parked, "cpu")
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    try:
        if not a.tiny:
            qa.TASKS = failed
            prev.setdefault("tasks", {}).update(qa.evaluate(model, tok, a))
    finally:
        offload(parked, dev)
        restore_experts(model, exdir)
    log_eval(prev)
    return prev


def log_eval(res):
    tag = res["tag"]
    tasks = res.get("tasks", {})
    nan = float("nan")
    log(f"eval {tag}: held KL {res['held_kl']:.4f}, top-1 agree "
        f"{res['held_top1_agree']:.4f}; distinct pieces per doc per layer "
        f"@128 {res['distinct'].get(128, nan):.1f} "
        f"@512 {res['distinct'].get(512, nan):.1f} "
        f"({res['doc_MB'].get(512, nan):.0f} MB per doc @512 tokens, "
        f"4-bit); "
        f"next-layer guess {res['next_layer_hit']:.3f}, next-token guess "
        f"(layer {res['head_layer'] + 1}) {res['head_hit']:.3f}; "
        + ", ".join(f"{k} {qa.summary(k, v)}" for k, v in tasks.items()))


def routing_log(model, held, a, dev):
    """Student routing on the held-out documents (experts already
    rounded). -> stats + picks (docs, T, L, k) and guesses, int16."""
    import torch
    blocks = moe_blocks(model)
    L = len(blocks)
    hl = min(29, L - 2)                 # layer 30 of 40 (0-based 29)
    S.record = {i: [] for i in range(L)}
    S.guess = {i: [] for i in range(L)}
    heads, finals = [], []
    cap = {}

    def hook(mod, args, out):
        cap["h"] = out[0] if isinstance(out, tuple) else out
    hk = model.model.layers[hl].register_forward_hook(hook)
    try:
        with torch.no_grad():
            for i in range(0, held.shape[0], 4):
                x = held[i:i + 4].long().to(dev)
                lg = model(input_ids=x).logits
                finals.append(lg.argmax(-1).int().cpu())
                h = model.model.norm(cap.pop("h"))
                heads.append(model.lm_head(h).argmax(-1).int().cpu())
                del lg
    finally:
        hk.remove()
    nd, T = held.shape
    k = S.k_student
    picks = torch.stack([torch.cat(S.record[i]) for i in range(L)], 1)
    picks = picks.view(nd, T, L, k)
    guess = torch.stack([torch.cat(S.guess[i]) for i in range(L - 1)], 1)
    guess = guess.view(nd, T, L - 1, k)
    S.record = S.guess = None
    out = {"distinct": {}, "doc_MB": {}, "head_layer": hl}
    ex = blocks[0].experts
    _, _, _, w, H = ex.gu.shape
    pmb = piece_bytes(H, w) / 1e6
    for upto in (128, 512):
        if upto > T:
            continue
        c = [[len(set(picks[d, :upto, l].flatten().tolist()))
              for l in range(L)] for d in range(nd)]
        per_layer = sum(map(sum, c)) / (nd * L)
        out["distinct"][upto] = per_layer
        out["doc_MB"][upto] = per_layer * L * pmb
    # next-layer guess: share of layer l+1's picks inside layer l's guess
    nxt = picks[:, :, 1:]                                   # (nd, T, L-1, k)
    hit = (nxt[..., :, None] == guess[..., None, :]).any(-1).float()
    out["next_layer_hit"] = float(hit.mean())
    heads, finals = torch.cat(heads), torch.cat(finals)
    out["head_hit"] = float((heads == finals).float().mean())
    out["log"] = {"picks": picks, "guess": guess, "head_guess": heads,
                  "final": finals}
    return out


# ---------------------------------------------------------------- main

def save_part(path, st):
    import torch
    tmp = path + ".tmp"
    torch.save(st, tmp)
    os.replace(tmp, path)


def strip_logs(x):
    """results without the big routing arrays (for the JSON in the log)."""
    if isinstance(x, dict):
        return {k: strip_logs(v) for k, v in x.items() if k != "log"}
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=float, default=100e6)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--eval-at", default="0,0.5,1")
    ap.add_argument("--calib-rows", type=int, default=64)
    # lm_eval batch: 4 ran out of memory next to the trainer (2026-10-17,
    # MMLU asked for 16 GB of output scores with 81 GB in use)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--no-tasks", dest="tasks", action="store_false")
    ap.add_argument("--experts-dir", default="/content/qp_experts")
    ap.add_argument("--part", default=None)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--held-t", type=int, default=HELD_T)
    # CPU check of the resume path: save the .part and exit at this update
    ap.add_argument("--stop-after", type=int, default=None)
    # file order and shuffle seed of the training text (data_files.py); the
    # position is kept in the .part, so resumes never repeat a document
    ap.add_argument("--data-seed", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.part is None:
        a.part = a.out + ".part"
    if not a.tiny:
        qa.ensure_packages()
    import torch
    dev = "cpu" if a.tiny else "cuda"
    torch.manual_seed(0)
    model, tok = qa.load(a, dev)
    if a.tiny:
        model.config.use_cache = False
    part = torch.load(a.part, weights_only=False) if os.path.exists(
        a.part) else None
    res = part["results"] if part else {"evals": {}}
    res["args"] = vars(a)
    if part:
        held, held_hash = part["held"], part.get("held_hash", set())
    else:
        held, held_hash = held_out(tok, a)
    if part is None:
        calib = Mix(tok, 555, 2, a.seq, a.tiny, exclude=held_hash)
        rows = [calib.next(dev)[0] for _ in range(a.calib_rows // 2)]
        ref = None
        with torch.no_grad():
            ref = model(input_ids=held[:2].long().to(dev)).logits.float()
        perm, sim = cluster(model, rows)
        res["split"] = sim
        del rows, calib
    else:
        perm = part["perm"]
        log(f"resume {part['resume'] + 1}: {part['tokens'] / 1e6:.1f}M "
            f"tokens done, update {part['update']}")
    install(model, perm)
    params = trainable(model)
    for p in model.parameters():
        p.requires_grad_(False)
    for _, p, _ in params:
        p.requires_grad_(True)
    n_train = sum(p.numel() for _, p, _ in params)
    blk0 = moe_blocks(model)[0].experts
    E, Pp, _, w, H = blk0.gu.shape
    log(f"pieces: {E * Pp} per layer, width {w}; {piece_bytes(H, w) / 1e3:.0f}"
        f" KB each at {BITS}-bit; student top-{S.k_student}; trainable "
        f"{n_train / 1e9:.3f}B")
    swap = Swap(params)                 # copies of the RELEASED weights
    opt = Adam(params)
    if part:
        with torch.no_grad():
            for n, p, _ in params:
                p.copy_(part["train"][n])
        opt.load(part["opt"])
    save_experts(model, a.experts_dir)
    if part is None:
        # the split changes nothing; the step-0 student is the top-2 model
        model.eval()
        with torch.no_grad():
            x = held[:2].long().to(dev)
            S.mode = "teacher"
            tl = model(input_ids=x).logits.float()
            d_split = float((tl - ref).abs().max())
            m_split = float((tl - ref).abs().mean())
            a_split = float((tl.argmax(-1) == ref.argmax(-1)).float().mean())
            S.k_teacher, k8 = PARENTS, S.k_teacher
            t2 = model(input_ids=x).logits.float()
            S.k_teacher = k8
            S.mode = "student"
            s0 = model(input_ids=x).logits.float()
            d_step0 = float((s0 - t2).abs().max())
            m_step0 = float((s0 - t2).abs().mean())
            a_step0 = float((s0.argmax(-1) == t2.argmax(-1)).float().mean())
            S.mode, S.collect = "teacher", True
            model(input_ids=x)
            S.collect = False
            share = []
            for b in moe_blocks(model):
                c = b.t_c.sort(-1, descending=True).values
                share.append(float((c[:, :S.k_student].sum(-1)
                                    / c.sum(-1)).mean()))
                b.t_ids = b.t_c = None
        res["checks"] = {"split_max_diff": d_split,
                         "split_mean_diff": m_split,
                         "split_top1_agree": a_split,
                         "step0_vs_top2_max_diff": d_step0,
                         "step0_mean_diff": m_step0,
                         "step0_top1_agree": a_step0,
                         "best8_of_32_length_share": sum(share) / len(share)}
        log(f"checks: split vs released max logit diff {d_split:.4g} "
            f"(mean {m_split:.4f}, top-1 agree {a_split:.4f}); step-0 "
            f"student vs top-2 {d_step0:.4g} (mean {m_step0:.4f}, top-1 "
            f"agree {a_step0:.4f}); best 8 of the 32 "
            f"candidate pieces carry {res['checks']['best8_of_32_length_share']:.3f} "
            f"of their summed output length")
        del ref, tl, t2, s0
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    total = int(a.tokens)
    per_update = a.rows * a.seq * a.accum
    n_updates = math.ceil(total / per_update)
    evals = sorted(int(round(float(f) * n_updates))
                   for f in a.eval_at.split(","))
    u = part["update"] if part else 0
    tokens = part["tokens"] if part else 0
    resume = part["resume"] + 1 if part else 0
    data_state = part.get("data") if part else None
    had_part = part is not None
    del part
    gc.collect()
    if had_part and data_state is None:
        log("resume: this .part has no data positions (written before "
            "2026-10-19); reading starts at the first positions")
    data = Mix(tok, a.data_seed, a.rows, a.seq, a.tiny,
               state=data_state, exclude=held_hash)
    B, accum = a.rows, a.accum

    def state():
        return {"update": u, "tokens": tokens, "resume": resume,
                "perm": perm, "held": held, "held_hash": held_hash,
                "data": dict(data.state), "results": res,
                "train": {n: p.detach().cpu() for n, p, _ in params},
                "opt": opt.state()}

    global TIMES
    TIMES = {"teacher": 0.0, "student": 0.0, "fq_events": []}
    last_save = time.time()
    t_log, tok_log = time.time(), tokens
    acc = [0.0, 0.0, 0.0, 0]
    while True:
        prev = res["evals"].get(str(u))
        failed = prev is not None and any(
            "error" in v for v in prev.get("tasks", {}).values())
        if u in evals and (prev is None or failed):
            res["evals"][str(u)] = evaluate_all(model, tok, swap, held, a,
                                                dev, f"update {u} "
                                                f"({tokens / 1e6:.0f}M tokens)",
                                                a.experts_dir, opt,
                                                prev if failed else None)
            save_part(a.part, state())
            last_save = time.time()
            if dev == "cuda":
                torch.cuda.empty_cache()
        if u >= n_updates:
            break
        lam = LAMBDA * min(1.0, tokens / (MI_RAMP * total))
        try:
            for _ in range(accum):
                x, docs = data.next(dev)
                if x.shape[0] != B:
                    x = x[:B]
                    docs = torch.unique(docs[:B], return_inverse=True)[1]
                kl, ce, mi = train_step(model, swap, x, docs, accum, lam)
                acc[0] += kl
                acc[1] += ce
                acc[2] += mi
                acc[3] += 1
        except torch.OutOfMemoryError:
            for _, p, _ in params:
                p.grad = None
            gc.collect()
            torch.cuda.empty_cache()
            if B == 1:
                raise
            B, accum = B // 2, accum * 2
            log(f"OOM: {B} rows x {accum} micro-batches per update")
            continue
        gn = opt.step(lr_mult(u, n_updates))
        u += 1
        tokens += B * a.seq * accum
        if u % 20 == 0 or u == 1:
            dt = time.time() - t_log
            mem = (torch.cuda.max_memory_allocated() / 2 ** 30
                   if dev == "cuda" else 0)
            scales = [float(b.scale) for b in moe_blocks(model)]
            if dev == "cuda":
                torch.cuda.synchronize()
            fq_s = sum(a_.elapsed_time(b_) for a_, b_ in
                       TIMES["fq_events"]) / 1e3
            phases = (f"; time: teacher {TIMES['teacher']:.0f} s, student "
                      f"{TIMES['student']:.0f} s (of which rounding "
                      f"{fq_s:.0f} s), other "
                      f"{dt - TIMES['teacher'] - TIMES['student']:.0f} s")
            TIMES.update(teacher=0.0, student=0.0, fq_events=[])
            log(f"update {u}/{n_updates} tokens {tokens / 1e6:.2f}M "
                f"kl {acc[0] / acc[3]:.4f} ce {acc[1] / acc[3]:.3f} "
                f"mi {acc[2] / acc[3]:.3f} lam {lam:.4f} gnorm {gn:.3f} "
                f"lr x{lr_mult(u, n_updates):.3f} scale "
                f"{min(scales):.2f}-{max(scales):.2f} "
                f"{(tokens - tok_log) / dt:.0f} tok/s peak {mem:.1f} GB"
                f"{phases}")
            t_log, tok_log = time.time(), tokens
            acc = [0.0, 0.0, 0.0, 0]
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
        if time.time() - last_save > PART_EVERY:
            save_part(a.part, state())
            last_save = time.time()
        if a.stop_after is not None and u == a.stop_after:
            save_part(a.part, state())
            log(f"stop-after {u}: .part saved, exiting")
            sys.exit(3)
    res["train_weights"] = {n: p.detach().to(torch.bfloat16).cpu()
                            for n, p, _ in params}
    res["perm"] = perm
    torch.save(res, a.out)
    print(json.dumps(strip_logs({k: v for k, v in res.items()
                                 if k not in ("train_weights", "perm")}),
                     default=str)[:20000], flush=True)
    log(f"done: {tokens / 1e6:.1f}M tokens, {u} updates")
    print("done: qwen pieces", flush=True)


if __name__ == "__main__":
    main()
