"""Rung 3: ALL the context, by averaging it -- the cheapest unlimited-context model.

The MLP's slots die past ~16 chars (measured, repeatedly). Averaging is the
opposite trade: embed every character seen so far and take the MEAN. One vector
summarises any amount of history with zero extra parameters. The price is also
total: a mean has no order ('dog bit man' == 'man bit dog') and no focus (char
1 weighs the same as char 400; everything dilutes as 1/t).

Two modes make the lesson measurable:
    --mode avg     prediction from [prefix-mean, position] alone: how far does
                   an orderless summary get on its own?
    --mode hybrid  [16 recent chars as before, prefix-mean, position]: the
                   local model keeps its slots, the mean adds long-range gist
                   (topic, domain, vocabulary in play).

Training moves to SEQUENCE layout, the layout attention will also need:
windows of T=256 chars, one prediction at every position, prefix-means for all
positions at once via a cumulative sum divided by 1..T.

    .venv/bin/python build_avg_model.py --data merged_data/char --mode hybrid
    .venv/bin/python build_avg_model.py --data merged_data/char --mode avg
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
import torch.nn.functional as F
from torch import nn

from build_charpos_model import CAP, story_positions
from prep_stories import load_corpus

T = 256          # window length DEFAULT: overridable per run with --win
K = 16           # recent-slot count in hybrid mode, same as the best MLP
S = 256          # scratchpad size DEFAULT: overridable per run with --mem


class FastMemory(nn.Module):
    """Rung 4.6, the speed fix for the scratchpad: gates that look only at the
    CURRENT character, never at the memory itself.

    The GRU's z, r and candidate each need M_{t-1}, so every one of the T serial
    steps contains its own matmul. Drop that dependence:
        z_t = sigmoid(Wz e_t)          how much to write (per slot, 0..1)
        c_t = tanh(Wc e_t)             what to write (per slot, -1..1)
        M_t = (1 - z_t) * M_{t-1} + z_t * c_t
    Now Wz e and Wc e for ALL T positions are two batched matmuls, and the
    remaining recurrence is elementwise. The price: the gate cannot consult
    what is already stored, only react to what it currently sees.

    `stride` implements a two-granularity idea: run the memory once
    per CHUNK of `stride` characters (on the chunk's mean embedding) instead of
    once per character. A chunk's memory is read only by positions in LATER
    chunks, so nothing leaks backwards in time.
    """

    def __init__(self, E, Sz, stride=1, chunk=16, pool="mean",
                 spread=False, gate_ctx=False):
        super().__init__()
        self.stride, self.chunk, self.pool = stride, chunk, pool
        self.gate_ctx = gate_ctx
        # "mean": the chunk is averaged first, so order inside it is lost.
        # "concat": the gates see all `stride` embeddings side by side, so the
        # chunk's ORDER and detail survive and the pooling itself is learned.
        # Gate work is identical to per-character gating (stride x wider input,
        # 1/stride as many rows) while the scan stays stride-times cheaper.
        gin = E * stride if pool == "concat" else E
        if gate_ctx:
            gin *= 2        # gates also see the PREVIOUS chunk, so they can
                            # react to a boundary ("a new sentence starts here")
        self.Wz = nn.Linear(gin, Sz)
        self.Wc = nn.Linear(gin, Sz)
        if spread:
            # One bias per slot instead of one for all, laid out so the slots
            # start at MANY different timescales: write fractions spaced
            # geometrically from 0.5 (forgets in ~1 step) down to 1e-4 (holds
            # for ~10,000 steps). With a single shared bias every slot starts
            # with the same 0.88 keep-rate and they must differentiate from
            # scratch; here the range is handed to them at init.
            z0 = torch.logspace(math.log10(0.5), math.log10(1e-4), Sz)
            with torch.no_grad():
                self.Wz.bias.copy_(torch.log(z0 / (1 - z0)))
        else:
            nn.init.constant_(self.Wz.bias, -2.0)   # every slot starts at
                                                    # keep 0.88: a slow blur

    def gates(self, e):
        z = torch.sigmoid(self.Wz(e))
        return 1 - z, z * torch.tanh(self.Wc(e))   # keep-fraction a, write b

    @staticmethod
    def _round(a, b, d, dim):
        """One doubling round: merge each step with the one 2^k back."""
        pad = [0, 0] * (a.dim() - dim - 1) + [d, 0]
        sl = [slice(None)] * dim + [slice(None, -d)]
        b = b + a * F.pad(b, pad)[tuple(sl)]
        a = a * F.pad(a, pad, value=1.0)[tuple(sl)]
        return a, b

    def scan(self, a, b):
        """M_t = a_t*M_{t-1} + b_t computed in parallel. The step is
        ASSOCIATIVE (two of them compose into another of the same form:
        a = a2*a1, b = b2 + a2*b1), so it parallelises like a running total.

        Two levels, because one level wastes work: doing log2(T) doubling
        rounds over the WHOLE tensor touches T*log2(T) elements. Instead scan
        inside chunks of C (log2(C) rounds), carry the chunk totals across in
        T/C small steps, then fold the carry back in one pass.
        """
        Bn, Tn, Sn = a.shape
        C = self.chunk
        if Tn % C or Tn <= C:                       # ragged (generation): one level
            d = 1
            while d < Tn:
                a, b = self._round(a, b, d, 1)
                d *= 2
            return b
        n = Tn // C
        a_, b_ = a.view(Bn, n, C, Sn), b.view(Bn, n, C, Sn)
        d = 1
        while d < C:                                # level 1: inside each chunk
            a_, b_ = self._round(a_, b_, d, 2)
            d *= 2
        A, Bt = a_[:, :, -1], b_[:, :, -1]          # chunk totals: keep, write
        carry = a.new_zeros(Bn, n, Sn)
        m = a.new_zeros(Bn, Sn)
        for i in range(n):                          # level 2: n small (B,S) steps
            carry[:, i] = m
            m = A[:, i] * m + Bt[:, i]
        return (b_ + a_ * carry.unsqueeze(2)).view(Bn, Tn, Sn)

    def forward(self, e):                           # (B,T,E) -> (B,T,S)
        Bn, Tn, En = e.shape
        if self.stride <= 1:
            return self.scan(*self.gates(e))
        nch = (Tn + self.stride - 1) // self.stride
        pad = nch * self.stride - Tn
        ep = F.pad(e, (0, 0, 0, pad)) if pad else e
        pooled = (ep.view(Bn, nch, self.stride * En) if self.pool == "concat"
                  else ep.view(Bn, nch, self.stride, En).mean(2))   # per chunk
        if self.gate_ctx:      # [previous chunk, this chunk]; still input-only,
                               # so the scan stays associative and parallel
            prev = F.pad(pooled, (0, 0, 1, 0))[:, :nch]
            pooled = torch.cat([prev, pooled], -1)
        M = self.scan(*self.gates(pooled))                    # (B,nch,S)
        M = F.pad(M, (0, 0, 1, 0))[:, :nch]   # chunk i reads chunk i-1's memory:
                                              # never its own, so no future leaks
        return M.repeat_interleave(self.stride, 1)[:, :Tn]

    def forward_loop(self, e):                      # reference: literal recurrence
        a, b = self.gates(e)
        M = e.new_zeros(e.shape[0], b.shape[-1])
        outs = []
        for t in range(e.shape[1]):
            M = a[:, t] * M + b[:, t]
            outs.append(M)
        return torch.stack(outs, 1)


def rope_tables(dq, T, device, base=10000.0):
    """Turn angles for RoPE. Row t, pair i is  t * base^(-2i/dq).

    dq numbers are read as dq/2 (x, y) PAIRS. Pair i turns at its own speed:
    pair 0 does a full circle every ~6 positions, the last pair every ~35,000.
    Fast pairs resolve fine local offsets, slow pairs survive long distances,
    the way a clock's second and hour hands together pin down a time.

    Built on CPU in float64 then cast down, NOT computed in float32 on device.
    At position 299 the fastest pair's angle is 299 radians, and float32 holds
    that to only ~2e-5 radians, which lands directly in every attention score
    (measured: 3.7e-05 score spread across pairs that must be identical). The
    table is built once into a buffer, so the double-precision cost is nothing.
    """
    inv = base ** (-torch.arange(0, dq, 2, dtype=torch.float64) / dq)
    ang = torch.outer(torch.arange(T, dtype=torch.float64), inv)     # (T, dq/2)
    return ang.cos().float().to(device), ang.sin().float().to(device)


def apply_rope(x, cos, sin):
    """Rotate every (x,y) pair of the last dimension by its position's angle.

    x is (B, heads, T, dq). Rotation preserves LENGTH, so no content is lost;
    only the orientation changes. The payoff is in the dot product:
        (rotate q by m*w) . (rotate k by n*w)  =  q . (rotate k by (n-m)*w)
    the two absolute positions cancel and only the DISTANCE survives, with no
    lookup table, no clamp, and no parameters.
    """
    Tn = x.shape[-2]
    c, s = cos[:Tn].view(1, 1, Tn, -1), sin[:Tn].view(1, 1, Tn, -1)
    x1, x2 = x[..., 0::2], x[..., 1::2]              # the (x,y) of each pair
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class Block(nn.Module):
    """Rung 5: the repeatable unit. Same width in and out, so it STACKS.

    Two sub-layers, each wrapped the same way -- normalise, do the work, add
    the result back:
        x = x + attention(norm(x))
        x = x + mlp(norm(x))
    The add is what lets depth work at all: gradient reaches the earlier
    blocks along the identity path without passing through the relu, the same
    mechanism as the CIFAR ResNet. Normalising the INPUT of each sub-layer
    (rather than the output) keeps that identity path completely clean.

    Attention here is keyed on whatever the previous block produced, so block
    2 can search using a fact block 1 fetched: multi-hop, the capability a
    single attention structurally cannot have.
    """

    def __init__(self, H, win, heads=4, dq=32, ff_mult=2,
                 rope=False, no_att_dist=False):
        super().__init__()
        assert H % heads == 0, "width must divide by head count"
        self.h, self.dq, self.T, self.rope = heads, dq, win, rope
        self.n1, self.n2 = nn.LayerNorm(H), nn.LayerNorm(H)
        self.Wq = nn.Linear(H, dq * heads)
        self.Wk = nn.Linear(H, dq * heads)
        self.Wv = nn.Linear(H, H)
        # att_dist: one LEARNED number per distance, ADDED to the score. It is
        # trained (win - d) times per window, so distance 255 sees 1/256th the
        # gradient of distance 0 and its tail is visibly undertrained.
        # RoPE needs no table and no clamp, so the two are alternatives.
        self.att_dist = None if no_att_dist else nn.Parameter(torch.zeros(heads, win))
        if rope:
            c, sn = rope_tables(dq, win, "cpu")
            self.register_buffer("rope_cos", c, persistent=False)
            self.register_buffer("rope_sin", sn, persistent=False)
        self.ff1 = nn.Linear(H, ff_mult * H)
        self.ff2 = nn.Linear(ff_mult * H, H)
        nn.init.zeros_(self.ff2.weight); nn.init.zeros_(self.ff2.bias)
        nn.init.zeros_(self.Wv.weight); nn.init.zeros_(self.Wv.bias)
        # both branches start at EXACTLY zero, so a fresh stack of N blocks is
        # the identity at step 0 no matter how deep, and each block grows in

    def attn(self, x):
        B, Tn, H = x.shape
        dv = H // self.h
        sp = lambda z, w: z.view(B, Tn, self.h, w).transpose(1, 2)
        q, k, v = sp(self.Wq(x), self.dq), sp(self.Wk(x), self.dq), sp(self.Wv(x), dv)
        if self.rope:
            if self.rope_cos.shape[0] < Tn:        # generation can outrun `win`
                c, sn = rope_tables(self.dq, Tn, x.device)
                self.rope_cos, self.rope_sin = c, sn
            q = apply_rope(q, self.rope_cos, self.rope_sin)
            k = apply_rope(k, self.rope_cos, self.rope_sin)
        d = torch.arange(Tn, device=x.device)
        D = d.view(-1, 1) - d.view(1, -1)
        a = q @ k.transpose(-1, -2) / self.dq ** 0.5
        if self.att_dist is not None:
            a = a + self.att_dist[:, D.clamp(0, self.T - 1)]
        a = a.masked_fill((D < 0).view(1, 1, Tn, Tn), float("-inf"))
        return (torch.softmax(a, -1) @ v).transpose(1, 2).flatten(2)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ff2(torch.relu(self.ff1(self.n2(x))))


class AvgModel(nn.Module):
    def __init__(self, V, E, H, n_pos, mode, H2=0, H3=0, multi_mean=False,
                 add_scratch=False, fast_mem=False, no_slots=False,
                 win=T, mem=S, heads=1, dq=32, dv=0, mem_stride=1,
                 mem_pool="mean", norm=False, res=False, spread=False,
                 gate_ctx=False, attn2=False, slots=K, ckpt_mem=False,
                 blocks=0, block_heads=4, no_branch_attn=False,
                 rope=False, no_att_dist=False):
        super().__init__()
        self.multi_mean, self.add_scratch = multi_mean, add_scratch
        self.fast_mem, self.no_slots = fast_mem, no_slots
        self.T, self.S = win, mem
        self.heads, self.dq, self.dv = heads, dq, dv or E
        self.K = slots      # how many recent characters bypass attention
        # The scan's intermediates dominate activation memory at stride 1: four
        # doubling rounds over (B,T,S) plus the pads, all kept for backward.
        # Checkpointing stores only the INPUT and recomputes the scan during
        # backward -- roughly 30% more compute on that branch, most of its
        # memory back.
        self.ckpt_mem = ckpt_mem
        # the branch attention runs on RAW embeddings. Once stacked blocks
        # exist, each with its own attention over processed positions, that
        # first pass may be redundant -- this switch is how we find out.
        self.no_branch_attn = no_branch_attn
        self.mode = mode
        self.emb = nn.Embedding(V, E)
        self.pos_emb = nn.Embedding(n_pos, E)
        if mode == "salient":
            # the summary stays a weighted average, but the
            # weights are LEARNED -- one number per character identity ("how
            # memorable is this char") plus one per distance ("how memorable is
            # something this far back"). Both start at zero, so at init the
            # softmax is uniform and this model IS the hybrid. Training decides
            # how far to move away from a plain mean.
            self.sal_char = nn.Embedding(V, 1)
            self.sal_dist = nn.Parameter(torch.zeros(self.T))
        if mode == "attend":
            # rung 4: the parallel fix. Importance is computed FROM the
            # context at every position independently -- no carried state.
            #   query (dq nums)  = what position t is looking for, from its 16
            #                      recent chars
            #   key   (dq nums)  = what character i offers, from its embedding
            #   value (E nums)   = what i hands over if chosen
            #   score(t,i) = query_t . key_i / sqrt(dq) + distance_bias[t-i]
            # softmax over i <= t -> shares -> summary = weighted avg of values.
            # `heads` independent seeker/offer/payload sets. One head returns
            # ONE weighted average, so wanting two different things at once
            # forces it to blend them; h heads fetch h things side by side.
            h = self.heads
            if not no_branch_attn:      # otherwise these would sit unused,
                                        # collecting no gradient and no updates
                self.Wq = nn.Linear(self.K * E, self.dq * h)
                self.Wk = nn.Linear(E, self.dq * h)
                self.Wv = nn.Linear(E, self.dv * h)
                self.att_dist = nn.Parameter(torch.zeros(h, self.T))
            if add_scratch:
                self.gru = nn.GRU(E, self.S, batch_first=True)
            if fast_mem:
                self.fast = FastMemory(E, self.S, mem_stride, pool=mem_pool,
                                       spread=spread, gate_ctx=gate_ctx)
        if mode == "scratch":
            # the scratchpad: S numbers of persistent memory that ride
            # along the sequence. At every character the model decides, per
            # memory cell, how much to KEEP (a gate in [0,1]) and what new
            # content to write into the rest:
            #     keep = sigmoid(W_keep [memory, char])
            #     new  = tanh(W_new  [memory, char])
            #     memory = keep * memory + (1 - keep) * new
            # Learning to keep the important information is literally what
            # the gradient does: if a later prediction needed something the
            # gate threw away, the loss pushes the gate toward keeping it.
            # implemented with nn.GRU: the same keep/write gating, fused into
            # one kernel. Our explicit python-loop version of this cell trained
            # at 0.44 s/step vs 0.08 here -- the measured price of serial
            # recurrence, and the reason this architecture lost to attention.
            self.gru = nn.GRU(E, self.S, batch_first=True)
        mem_dim = self.S if (add_scratch or fast_mem) else 0
        if mode == "attend":
            in_dim = ((0 if no_slots else self.K * E)
                      + (0 if no_branch_attn else self.dv * self.heads) + E
                      + (2 * E if multi_mean else 0) + mem_dim)
        elif mode == "scratch":
            in_dim = self.K * E + self.S + E
        else:
            in_dim = (self.K * E if mode in ("hybrid", "salient") else 0) + 2 * E
        # The branches arrive on wildly different scales: raw embeddings, an
        # attention average, and a memory that accumulates over hundreds of
        # steps. LayerNorm rescales each position's feature vector to mean 0 /
        # variance 1 and then applies a LEARNED per-feature scale and shift, so
        # no branch can dominate fc1 just by being numerically larger.
        self.lnorm = nn.LayerNorm(in_dim) if norm else None
        self.fc1 = nn.Linear(in_dim, H)
        # A SECOND attention, run on fc1's output instead of on raw embeddings.
        # The first attention can only ask "which CHARACTER do I want", because
        # its keys are single character embeddings. Here every key is a whole
        # processed position -- character, its 16 neighbours, what attention
        # already fetched for it, what memory says. So the question can be
        # "which POSITION MEANS the thing I need", and because the answer feeds
        # further layers, a fact fetched here can be used to decide what to
        # fetch next: two hops instead of one.
        self.attn2 = attn2
        if attn2:
            self.dq2 = 32
            self.Wq2 = nn.Linear(H, self.dq2)
            self.Wk2 = nn.Linear(H, self.dq2)
            self.Wv2 = nn.Linear(H, H)
            self.att_dist2 = nn.Parameter(torch.zeros(self.T))
        # optional funnel: wide -> narrower (fc1b) -> narrower still (fc1c) -> out
        self.blocks = nn.ModuleList(Block(H, self.T, block_heads,
                                          rope=rope, no_att_dist=no_att_dist)
                                    for _ in range(blocks))
        self.fc1b = None if blocks else (nn.Linear(H, H2) if H2 else None)
        self.fc1c = None if blocks else (nn.Linear(H2 or H, H3) if H3 else None)
        # residual: h + fc1c(h) instead of relu(fc1c(h)). Needs equal widths.
        # NOTE the missing relu. h is already non-negative (it came out of one),
        # so h + relu(fc1c(h)) can only ever ADD -- it is not a correction, it
        # is a one-directional inflation, and measured 0.073 WORSE than no third
        # layer at all. Leaving fc1c linear lets the correction be negative.
        self.res = res and bool(H3) and (H3 == (H2 or H))
        self.fc2 = nn.Linear(H if blocks else (H3 or H2 or H), V)

    def attend2(self, h):                       # (B,T,H) -> (B,T,H)
        Tn = h.shape[1]
        q, k, v = self.Wq2(h), self.Wk2(h), self.Wv2(h)
        d = torch.arange(Tn, device=h.device)
        D = d.view(-1, 1) - d.view(1, -1)
        att = q @ k.transpose(1, 2) / self.dq2 ** 0.5 \
            + self.att_dist2[D.clamp(0, self.T - 1)]
        att = att.masked_fill((D < 0).unsqueeze(0), float("-inf"))
        return torch.softmax(att, -1) @ v

    def head(self, cat_in):
        if self.lnorm is not None:
            cat_in = self.lnorm(cat_in)
        h = self.fc1(cat_in) if len(self.blocks) else torch.relu(self.fc1(cat_in))
        for b in self.blocks:            # rung 5: the stack
            h = b(h)
        if self.attn2:
            h = h + self.attend2(h)   # residual, and the branch is SIGNED so it
                                      # can subtract (unlike the relu one that lost)
        if self.fc1b is not None:
            h = torch.relu(self.fc1b(h))
        if self.fc1c is not None:
            h = h + self.fc1c(h) if self.res else torch.relu(self.fc1c(h))
        return self.fc2(h)

    def forward(self, x, pos, use_scratch=True): # x (B,T) ids, pos (B,T) of targets
        e = self.emb(x)                          # (B,T,E)
        Tn = x.shape[1]
        if self.mode == "attend":
            pad = F.pad(e, (0, 0, self.K - 1, 0))
            rec = pad.unfold(1, self.K, 1).permute(0, 1, 3, 2).flatten(2)   # (B,T,K*E)
            summary = None
            Bn, h = x.shape[0], self.heads
            sp = lambda z, w: z.view(Bn, Tn, h, w).transpose(1, 2)   # (B,h,T,w)
            if not self.no_branch_attn:
                q = sp(self.Wq(rec), self.dq)                # seeker, per head
                k = sp(self.Wk(e), self.dq)                  # offer,  per head
                v = sp(self.Wv(e), self.dv)                  # payload, per head
                d = torch.arange(Tn, device=x.device)
                D = d.view(-1, 1) - d.view(1, -1)
                att = q @ k.transpose(-1, -2) / self.dq ** 0.5 \
                    + self.att_dist[:, D.clamp(0, self.T - 1)]   # (B,h,T,T)
                att = att.masked_fill((D < 0).view(1, 1, Tn, Tn), float("-inf"))
                summary = (torch.softmax(att, -1) @ v).transpose(1, 2).flatten(2)
            # --no-slots: recent chars still BUILD the query (attention must
            # know where it stands to search) but no longer bypass it into the
            # head -- the head sees only what attention/memory deliver.
            parts = ([] if self.no_slots else [rec]) \
                + ([] if self.no_branch_attn else [summary]) + [self.pos_emb(pos)]
            if self.multi_mean:
                # means over the last 64 and last 128 chars, from the running
                # sum: (cs[t] - cs[t-w]) / min(t+1, w). Zero parameters.
                cs = e.cumsum(1)
                for w in (64, 128):
                    shifted = F.pad(cs, (0, 0, w, 0))[:, :Tn]
                    cnt = torch.clamp(torch.arange(1, Tn + 1, device=x.device),
                                      max=w).view(1, -1, 1)
                    parts.append((cs - shifted) / cnt)
            if self.add_scratch or self.fast_mem:
                # the schedule: the memory channel only runs (and only
                # trains) on some steps; off-steps feed zeros and cost nothing.
                # Eval and generation always run it (use_scratch defaults True).
                if use_scratch:
                    # the scan chains multiplications, so it keeps float32 even
                    # under autocast: float16 there cost 0.057 loss (measured)
                    with torch.autocast(e.device.type, enabled=False):
                        M = (self.fast(e.float()) if self.fast_mem
                             else self.gru(e.float())[0])
                    M = M.to(e.dtype)
                else:
                    M = torch.zeros(x.shape[0], Tn, self.S, device=x.device)
                parts.append(M)
            return self.head(torch.cat(parts, -1))
        if self.mode == "scratch":
            M, _ = self.gru(e)                   # (B,T,S) memory after each char
            pad = F.pad(e, (0, 0, self.K - 1, 0))
            rec = pad.unfold(1, self.K, 1).permute(0, 1, 3, 2).flatten(2)
            return self.head(torch.cat([rec, M, self.pos_emb(pos)], -1))
        if self.mode == "salient":
            s = self.sal_char(x).squeeze(-1)     # (B,T) identity score per context char
            d = torch.arange(Tn, device=x.device)
            D = d.view(-1, 1) - d.view(1, -1)    # D[t, i] = distance t - i
            att = s.unsqueeze(1) + self.sal_dist[D.clamp(0, self.T - 1)]
            att = att.masked_fill((D < 0).unsqueeze(0), float("-inf"))   # no future
            summary = torch.softmax(att, -1) @ e # weighted average, weights learned
        else:
            summary = e.cumsum(1) / torch.arange(
                1, Tn + 1, device=x.device).view(1, -1, 1)   # uniform prefix mean
        parts = [summary, self.pos_emb(pos)]
        if self.mode in ("hybrid", "salient"):
            pad = F.pad(e, (0, 0, self.K - 1, 0))     # zero-vectors before the window
            rec = pad.unfold(1, self.K, 1).permute(0, 1, 3, 2).flatten(2)  # (B,T,K*E)
            parts.insert(0, rec)
        return self.head(torch.cat(parts, -1))   # (B,T,V)


def windows(ids_t, pos_t, starts, dev):
    """Slice B windows: inputs x[s..s+T-1], targets y = next char, pos of targets.
    ids/pos live on the GPU in their smallest dtype (uint8/int16) and are cast
    to int64 per window -- storing 320M chars as int64 cost 5 GB of GPU memory
    per process and produced a silent MPS out-of-memory corruption."""
    r = torch.arange(T, device=dev)
    ix = starts.view(-1, 1) + r
    return ids_t[ix].long(), ids_t[ix + 1].long(), pos_t[ix + 1].long()


def evaluate(model, ids_t, pos_t, dev, stride=None, skip=64, batch=64):
    """Score every position with at least `skip` chars of real context."""
    stride = stride or T - 64        # global T: set per run by --win
    model.eval()
    tot, n = 0.0, 0
    starts_all = torch.arange(0, len(ids_t) - T - 1, stride, device=dev)
    with torch.no_grad():
        for s in range(0, len(starts_all), batch):
            x, y, p = windows(ids_t, pos_t, starts_all[s:s + batch], dev)
            logits = model(x, p)[:, skip:]
            tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   y[:, skip:].reshape(-1), reduction="sum").item()
            n += y[:, skip:].numel()
    model.train()
    return tot / n


def main():
    global T                         # windows() and evaluate() read this
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="hybrid", choices=["avg", "hybrid", "salient", "scratch", "attend"])
    ap.add_argument("--emb", type=int, default=48)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--hidden2", type=int, default=0,
                    help="optional narrower second hidden layer (0 = off)")
    ap.add_argument("--hidden3", type=int, default=0,
                    help="optional third, even narrower hidden layer (0 = off)")
    ap.add_argument("--multi-mean", action="store_true",
                    help="attend only: add means of last 64 and 128 chars")
    ap.add_argument("--add-scratch", action="store_true",
                    help="attend only: GRU memory alongside the attention summary")
    ap.add_argument("--fast-mem", action="store_true",
                    help="attend only: input-gated memory (parallel matmuls, "
                         "elementwise loop) instead of the GRU")
    ap.add_argument("--no-slots", action="store_true",
                    help="attend only: drop the 16 recent slots from the head; "
                         "they still feed the query")
    ap.add_argument("--heads", type=int, default=1,
                    help="attend only: independent parallel searches (each gets "
                         "its own query/key/value and its own share budget)")
    ap.add_argument("--dq", type=int, default=32,
                    help="attend only: query/key width per head (match sharpness)")
    ap.add_argument("--dv", type=int, default=0,
                    help="attend only: value width per head (0 = same as --emb)")
    ap.add_argument("--rope", action="store_true",
                    help="rotary position embedding in the BLOCK attention: turn "
                         "each (x,y) pair of q and k by an angle proportional to "
                         "position, so the dot product depends only on the "
                         "DISTANCE. Zero parameters, no clamp, and position "
                         "multiplies into the content match instead of being a "
                         "flat additive penalty. Branch attention is untouched.")
    ap.add_argument("--no-att-dist", action="store_true",
                    help="drop the learned per-distance bias in the blocks. Only "
                         "sensible with --rope, which supplies position instead. "
                         "Removes heads*win params per block (4096 at 4 blocks).")
    ap.add_argument("--clip", type=float, default=0.0,
                    help="clip the GLOBAL gradient norm to this value (0 = off). "
                         "Measured on the champion config: post-warmup norms sit "
                         "at median 0.29 / max 0.80, so 1.0 fires on 0%% of steps "
                         "and is a no-op. Anything at or below ~0.5 actually "
                         "bites. --mode scratch keeps its inherited 1.0.")
    ap.add_argument("--log-gnorm", action="store_true",
                    help="report gradient-norm stats in each eval line without "
                         "clipping. Costs ~7%% per step (one extra pass over all "
                         "gradients), so it is opt-in")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="evaluate every N steps instead of 4 times per run. "
                         "Needed to see the EARLY part of the loss curve, which "
                         "is where a schedule change shows up; the default "
                         "4-points-per-run is blind there")
    ap.add_argument("--eval-chars", type=int, default=500_000,
                    help="how much of the val split the in-training eval uses. "
                         "Shrink it when evaluating often so the eval does not "
                         "cost more than the training")
    ap.add_argument("--warmup", type=int, default=0,
                    help="linear learning-rate warmup over this many steps "
                         "before the cosine starts. Adam's FIRST step is "
                         "lr*sign(g) for every parameter regardless of gradient "
                         "size, which is 41%% of the average weight at lr 0.01; "
                         "warmup lets the m/v estimates fill in first. Counted "
                         "on the GLOBAL step so chunked resume does not restart "
                         "it, unless the optimiser state was not resumed")
    ap.add_argument("--start-step", type=int, default=0,
                    help="resume: global step this chunk begins at, so the "
                         "cosine schedule continues instead of restarting")
    ap.add_argument("--total-steps", type=int, default=0,
                    help="resume: denominator for the cosine (default --steps). "
                         "Training in chunks is how we get past the Metal "
                         "resource leak, which resets when the process exits")
    ap.add_argument("--no-branch-attn", action="store_true",
                    help="drop the attention over raw embeddings; the stacked "
                         "blocks keep their own attention over processed ones")
    ap.add_argument("--blocks", type=int, default=0,
                    help="rung 5: stack N same-width transformer blocks after "
                         "fc1 instead of the fc1b/fc1c funnel")
    ap.add_argument("--block-heads", type=int, default=4,
                    help="attention heads inside each stacked block")
    ap.add_argument("--ckpt-mem", action="store_true",
                    help="recompute the memory scan during backward instead of "
                         "storing its intermediates (trades compute for memory)")
    ap.add_argument("--slots", type=int, default=K,
                    help="how many recent characters go straight to the head "
                         "and build the attention query (default 16, inherited "
                         "from the best pre-attention MLP and never re-swept)")
    ap.add_argument("--init-from", default="",
                    help="warm-start from a checkpoint trained WITHOUT memory. "
                         "Tensors matching by name and shape are copied. fc1 "
                         "grew wider (memory is last in the concat), so its old "
                         "columns are copied and the NEW ones start at exactly "
                         "ZERO -- so step 0 of phase 2 computes bit-for-bit what "
                         "phase 1 ended on, and the memory grows in from nothing "
                         "instead of shoving the trained model aside")
    ap.add_argument("--freeze-trunk", action="store_true",
                    help="phase 2: train only the memory and the fc1 columns "
                         "that read it; everything else is held fixed")
    ap.add_argument("--attn2", action="store_true",
                    help="a second attention between fc1 and fc1b, keyed on "
                         "PROCESSED positions instead of raw characters")
    ap.add_argument("--norm", action="store_true",
                    help="LayerNorm the concatenated branch vector before fc1")
    ap.add_argument("--res", action="store_true",
                    help="residual around the third hidden layer (needs "
                         "--hidden3 == --hidden2)")
    ap.add_argument("--spread", action="store_true",
                    help="fast-mem only: initialise each memory slot at a "
                         "different timescale instead of all at keep 0.88")
    ap.add_argument("--gate-ctx", action="store_true",
                    help="fast-mem only: gates also see the previous chunk")
    ap.add_argument("--mem-pool", default="mean", choices=["mean", "concat"],
                    help="fast-mem only: how a chunk is handed to the gates. "
                         "mean loses order inside the chunk; concat keeps it")
    ap.add_argument("--mem-stride", type=int, default=1,
                    help="fast-mem only: update memory once per N chars instead "
                         "of every char (N = 1 keeps per-character updates)")
    ap.add_argument("--scratch-every", type=int, default=1,
                    help="run the memory on every Nth step only (1 = always)")
    ap.add_argument("--win", type=int, default=T,
                    help="window length: chars per training sequence")
    ap.add_argument("--mem", type=int, default=S,
                    help="memory size: slots in the scratchpad / fast memory")
    ap.add_argument("--pos-cap", type=int, default=CAP,
                    help="positions beyond this share one bucket (old cap: 67)")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch-windows", type=int, default=32,
                    help="windows per step; x T = 8192 predictions, same as before")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--data", default="merged_data/char")
    ap.add_argument("--compile", action="store_true",
                    help="fuse the MEMORY with torch.compile: 22% off a step, "
                         "gradients match eager to 1.4e-06 (the eager-vs-eager "
                         "control is 1.9e-06). Do NOT compile the whole model: "
                         "inductor's Metal scatter-add makes the att_dist "
                         "gradient 32x too large (measured), which silently "
                         "trains the distance bias at a 32x learning rate")
    ap.add_argument("--amp", action="store_true",
                    help="train matmuls in float16 with a gradient scaler "
                         "(weights and eval stay float32)")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    E, H = args.emb, args.hidden
    if args.add_scratch and args.fast_mem:
        raise SystemExit("pick one memory: --add-scratch (GRU) or --fast-mem")
    T = args.win

    dev = ("mps" if torch.backends.mps.is_available() else "cpu") \
        if args.device == "auto" else args.device
    torch.manual_seed(args.seed)
    train, val, itos = load_corpus(args.data)
    V, n_pos = len(itos), args.pos_cap + 1
    pos_np = story_positions(train, args.pos_cap).astype(np.int16)
    pos_va = story_positions(val, args.pos_cap).astype(np.int16)

    model = AvgModel(V, E, H, n_pos, args.mode, args.hidden2, args.hidden3,
                     args.multi_mean, args.add_scratch, args.fast_mem,
                     args.no_slots, args.win, args.mem, args.heads, args.dq,
                     args.dv, args.mem_stride, args.mem_pool, args.norm,
                     args.res, args.spread, args.gate_ctx, args.attn2,
                     args.slots, args.ckpt_mem, args.blocks,
                     args.block_heads, args.no_branch_attn,
                     args.rope, args.no_att_dist).to(dev)
    # compile the memory's forward only. Patching .forward (not the module)
    # keeps state_dict keys unprefixed, so checkpoints stay loadable.
    if args.compile:
        if not args.fast_mem:
            raise SystemExit("--compile only covers --fast-mem's memory")
        model.fast.forward = torch.compile(model.fast.forward)
    _optstate = None
    if args.init_from:
        old_ck = torch.load(args.init_from, weights_only=True, map_location="cpu")
        old = old_ck["model"]
        sd, same, grown, skipped = model.state_dict(), 0, [], []
        for k, v in sd.items():
            if k not in old:
                skipped.append(k); continue
            ov = old[k].to(v.dtype)
            if ov.shape == v.shape:
                sd[k] = ov; same += 1
            elif v.dim() == ov.dim() and all(a >= b for a, b in zip(v.shape, ov.shape)):
                new = torch.zeros_like(v)         # the grown part starts at ZERO
                new[tuple(slice(0, d) for d in ov.shape)] = ov
                sd[k] = new; grown.append(f"{k} {tuple(ov.shape)}->{tuple(v.shape)}")
            else:
                skipped.append(k)
        model.load_state_dict(sd)
        _optstate = old_ck.get("opt") if not grown else None
        print(f"warm start from {args.init_from}: {same} tensors copied, "
              f"{len(grown)} grown ({', '.join(grown) or 'none'}), "
              f"{len(skipped)} fresh ({', '.join(skipped) or 'none'})")
    if args.freeze_trunk:
        for n, q in model.named_parameters():
            q.requires_grad_(n.startswith("fast.") or n.startswith("gru.")
                             or n == "fc1.weight")
        print("frozen: " + ", ".join(n for n, q in model.named_parameters()
                                     if not q.requires_grad))
    if args.blocks and not args.warmup and not args.start_step:
        print("WARNING: --blocks with --warmup 0. Measured on merged5/4 blocks, "
              "warmup 500 was worth 0.0424 (0.6837 -> 0.6413) at 40k steps, "
              "10-20x the noise floor, for zero params and zero wall clock. "
              "Pass --warmup 500 unless you are deliberately reproducing an "
              "old no-warmup baseline.")
    n_par = sum(p.numel() for p in model.parameters())
    print(f"corpus {args.data}: {len(train):,} chars   mode {args.mode}, "
          f"E {E}, H {H}, win {T}, mem {args.mem}/stride {args.mem_stride}, "
          f"heads {args.heads}: {n_par:,} parameters")

    to = lambda a: torch.from_numpy(a).to(dev)      # keep smallest dtype on GPU
    ids_t, pos_t = to(train), to(pos_np)
    idv_t, posv_t = to(val), to(pos_va)

    # fused=True runs the identical Adam update in one kernel instead of many
    opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad],
                           lr=args.lr,
                           fused=(dev != "cpu"))
    # float16 halves the traffic on this bandwidth-bound model. Master weights
    # stay float32; the scaler multiplies the loss up so small gradients do not
    # underflow to zero in float16, then divides it back out before the step.
    amp = args.amp and dev != "cpu"
    if args.init_from and _optstate is not None:
        try:                       # carry Adam's momentum across a chunk break
            opt.load_state_dict(_optstate)
            print("optimiser state resumed")
        except Exception as ex:
            print(f"optimiser state NOT resumed ({type(ex).__name__}); momentum restarts")
    scaler = torch.amp.GradScaler(dev, enabled=amp)
    gnorms = []
    t0 = time.time()
    # A chunk that RESUMED Adam's momentum is mid-training, so warmup must not
    # fire again: count from global step 0 and the ramp is long since over.
    # A chunk that could NOT resume it (grown tensors) has m=v=0 exactly like a
    # fresh run, so count from this chunk's own start and let the ramp happen.
    warm_from = args.start_step if (args.init_from and _optstate is None) else 0
    for step in range(args.steps + 1):
        gstep, gtotal = args.start_step + step, args.total_steps or args.steps
        wstep, warm = gstep - warm_from, args.warmup
        if warm and wstep < warm:                  # linear ramp 0 -> args.lr
            lr = args.lr * (wstep + 1) / warm
        else:                                      # cosine over what is left,
            # kept as pi*x/y, NOT pi*(x/y): with --warmup 0 that reassociation
            # shifts the result by one ULP and old runs stop reproducing exactly
            done = min(gstep - warm, gtotal - warm)           # still ending at 0
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * max(0, done)
                                               / max(1, gtotal - warm)))
        for g in opt.param_groups:
            g["lr"] = lr
        starts = torch.randint(0, len(ids_t) - T - 1, (args.batch_windows,), device=dev)
        x, y, p = windows(ids_t, pos_t, starts, dev)
        use_sc = args.scratch_every <= 1 or step % args.scratch_every == 0
        with torch.autocast(dev, dtype=torch.float16, enabled=amp):
            logits = model(x, p, use_sc)
            loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        # --mode scratch keeps its inherited 1.0: gradients chained through 256
        # recurrent steps are a genuinely different regime from the block models.
        clip = args.clip or (1.0 if args.mode == "scratch" else 0.0)
        if clip or args.log_gnorm:
            if amp:                     # norms must be measured on TRUE gradients,
                scaler.unscale_(opt)    # not on the loss-scaled ones
            # returns the norm BEFORE clipping; kept as a tensor so we do not
            # sync the GPU every step just to read one float
            gnorms.append(nn.utils.clip_grad_norm_(
                model.parameters(), clip if clip else float("inf")))
        scaler.step(opt)
        scaler.update()
        every = args.eval_every or max(1, args.steps // 4)
        if step % every == 0 or step == args.steps:
            # training-time eval on a val slice; the full val run lives in the
            # test script (matters on cpu, where a full eval costs ~a minute)
            # eval batches are bigger than training ones, and per-character
            # memory (stride 1) saves 8x more scan state, so the pair OOM'd
            # Metal at the first eval -- twice, silently, caught by the guard
            # below. Free the cache first and shrink the eval batch to match.
            if dev == "mps":
                torch.mps.empty_cache()
            nv = args.eval_chars
            va = evaluate(model, idv_t[:nv], posv_t[:nv], dev,
                          batch=16 if args.mem_stride == 1 else 64)
            gpu = (f"  gpu {torch.mps.current_allocated_memory()/2**30:.2f}/"
                   f"{torch.mps.driver_allocated_memory()/2**30:.2f} GiB"
                   if dev == "mps" else "")
            gtag = ""
            if gnorms:
                g_ = torch.stack(gnorms).float()
                fired = (g_ > clip).float().mean().item() * 100 if clip else 0.0
                gtag = (f"  |g| med {g_.median().item():.3f} max {g_.max().item():.3f}"
                        + (f" clipped {fired:.0f}%" if clip else ""))
                gnorms.clear()
            print(f"step {step:>6}  lr {lr:8.5f}  train {loss.item():.4f}  "
                  f"val {va:.4f}  ppl {math.exp(va):.2f}{gtag}{gpu}")
            if not (math.isfinite(va) and loss.item() > 1e-6):
                raise SystemExit("loss collapsed to 0/nan: GPU compute failure "
                                 "(MPS OOM corrupts silently) -- run aborted, "
                                 "nothing saved")
    print(f"{args.steps} steps in {time.time() - t0:.1f}s")

    h2tag = f"_h2{args.hidden2}" if args.hidden2 else ""
    h3tag = f"_h3{args.hidden3}" if args.hidden3 else ""
    dtag = "" if args.data == "merged_data/char" \
        else "_" + Path(args.data).parts[0].replace("_data", "")
    every = str(args.scratch_every) if args.scratch_every > 1 else ""
    xtag = (("_mm" if args.multi_mean else "")
            + (f"_sc{every}" if args.add_scratch else "")
            + (f"_fm{every}" if args.fast_mem else "")
            + ("_ns" if args.no_slots else "")
            + (f"_w{T}" if T != 256 else "")
            + (f"_m{args.mem}" if args.mem != 256 else "")
            + (f"_p{args.pos_cap}" if args.pos_cap != CAP else "")
            + (f"_hd{args.heads}" if args.heads != 1 else "")
            + (f"_dq{args.dq}" if args.dq != 32 else "")
            + (f"_dv{args.dv}" if args.dv else "")
            + (f"_ms{args.mem_stride}" if args.mem_stride > 1 else "")
            + ("_cat" if args.mem_pool == "concat" else "")
            + ("_ln" if args.norm else "") + ("_res" if args.res else "")
            + ("_sp" if args.spread else "") + ("_gc" if args.gate_ctx else "")
            + ("_a2" if args.attn2 else "")
            + (f"_k{args.slots}" if args.slots != K else "")
            + (f"_b{args.blocks}x{args.block_heads}" if args.blocks else ""))
    out = Path(args.out or f"models/avg{dtag}_{args.mode}_e{E}_h{H}{h2tag}{h3tag}{xtag}.pt")
    out.parent.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "V": V, "E": E, "H": H, "n_pos": n_pos,
                "H2": args.hidden2, "H3": args.hidden3, "mm": args.multi_mean,
                "sc": args.add_scratch, "fm": args.fast_mem, "ns": args.no_slots,
                "win": T, "mem": args.mem, "pos_cap": args.pos_cap,
                "heads": args.heads, "dq": args.dq, "dv": args.dv,
                "mem_stride": args.mem_stride, "mem_pool": args.mem_pool,
                "norm": args.norm, "res": args.res, "spread": args.spread,
                "gate_ctx": args.gate_ctx, "attn2": args.attn2,
                "slots": args.slots, "blocks": args.blocks,
                "block_heads": args.block_heads,
                "no_branch_attn": args.no_branch_attn,
                "sc_every": args.scratch_every, "warmup": args.warmup,
                "clip": args.clip, "rope": args.rope,
                "no_att_dist": args.no_att_dist,
                "mode": args.mode, "data": args.data, "steps": args.steps}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
