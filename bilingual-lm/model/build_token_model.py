"""Rung 6: the champion architecture on BPE tokens instead of characters.

Derived from build_block_model.py with the rung-6 reset bundle applied. Every
change here was individually measured at char level and parked because it
broke checkpoint compatibility; a rung boundary is a checkpoint reset, so
they ship together and the new baseline is re-measured from scratch:

  - tokens: data comes from build_tokenizer.py output (--data prefix
    merged5_data/tok2048). V ~ 2048, ids stored int16 on the GPU.
  - pos_emb DELETED (measured free at 40k/2 seeds; RoPE covers position),
    which also deletes the story_positions preprocessing entirely.
  - fused QKV: one input matrix instead of Wq/Wk/Wv (~6%/step measured).
  - RoPE half-layout: rotation pairs are (i, i+dq/2) instead of (2i, 2i+1),
    so apply_rope is two contiguous halves and one cat instead of strided
    slices and an interleaving stack (~10%/step measured). A fresh model is
    indifferent to which columns form a pair: Wq/Wk simply learn the new
    layout. NOT loadable into char-model checkpoints, by design.

SCOREBOARD: nats per CHARACTER, computed exactly: evaluate() sums nats over
scored positions and divides by the total character length of the target
tokens. Comparable with the char-level bank (champion 0.5711). Raw per-token
loss is printed too but never lands on the scoreboard.

Defaults are STARTING POINTS inherited from the char-level depth-8 champion
(8 blocks, lr 0.005, warmup 500, win 256 tokens, batch 32); by the
no-transfer rule each axis gets re-screened on this architecture.
"""
import argparse
import contextlib
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from prep_stories import load_corpus


def rope_tables(dq, T, device, base=10000.0):
    """Turn angles for RoPE. Row t, pair i is  t * base^(-2i/dq).

    dq numbers are read as dq/2 (x, y) PAIRS. Pair i turns at its own speed:
    fast pairs resolve fine local offsets, slow pairs survive long distances.
    Built on CPU in float64 then cast down (float32 angle error at position
    299 is ~2e-5 and lands directly in every attention score).
    """
    inv = base ** (-torch.arange(0, dq, 2, dtype=torch.float64) / dq)
    ang = torch.outer(torch.arange(T, dtype=torch.float64), inv)     # (T, dq/2)
    return ang.cos().float().to(device), ang.sin().float().to(device)


def apply_rope(x, cos, sin):
    """Rotate every (x, y) pair by its position's angle, half-layout: pair i
    is (x[..., i], x[..., i + dq/2]), so both halves are contiguous reads and
    the result is one cat. Same math as the char model's interleaved layout,
    cheaper memory traffic."""
    Tn = x.shape[-2]
    c, s = cos[:Tn].view(1, 1, Tn, -1), sin[:Tn].view(1, 1, Tn, -1)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


SEP_ID = 0     # the "\x00" document separator is token 0 in every tokenizer
# --doc-mask attention backend. "flex": FlexAttention block mask (skips
# masked tiles). "dense": SDPA with a (B,1,T,T) boolean mask. Flex's default
# tiles overflow this GPU's shared memory (107,776 > 101,376 bytes, DIAG2K
# 2026-10-07: content width 112 pads to 128), hence FLEX_OPTS.
ATTN_IMPL = "flex"
FLEX_OPTS = {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1}


def doc_ids(x, sep=SEP_ID):
    """Document number of every position: how many separators occur at or
    before it. A separator opens the NEXT document, so it starts that
    document's attention span (it plays the role of a BOS token)."""
    return torch.cumsum((x == sep).int(), 1)


def same_doc_lags(doc, k):
    """(B, T, k) bool: entry [b, t, j] says position t-(k-1-j) exists and is
    in the same document as t. Column order matches F.pad(..., (k-1, 0)) +
    unfold, i.e. oldest lag first, so it lines up with the slot layout and
    with the canon conv taps."""
    dpad = F.pad(doc, (k - 1, 0), value=-1)
    return dpad.unfold(1, k, 1) == doc.unsqueeze(-1)


class DocMask:
    """Attention mask for --doc-mask: causal AND same document. Built once
    per forward and shared by every block. On CUDA a FlexAttention block
    mask, so fully masked tiles are skipped; elsewhere (MPS/CPU, tests) a
    dense boolean mask for SDPA with the same math."""

    def __init__(self, doc):
        self.dense = self.block = None
        B, T = doc.shape
        if doc.is_cuda and _flex is not None and ATTN_IMPL == "flex":
            def mask_mod(b, h, q, kv):
                return (q >= kv) & (doc[b, q] == doc[b, kv])
            # _compile=True: the uncompiled builder evaluates mask_mod on all
            # B x T x T pairs in Python every step (106 ms/step vs 71 at
            # 2048, PROBE2K 2026-10-07)
            self.block = _flex[1](mask_mod, B, None, T, T, device=doc.device,
                                  _compile=True)
        else:
            causal = torch.ones(T, T, dtype=torch.bool, device=doc.device).tril()
            self.dense = (causal & (doc[:, :, None] == doc[:, None, :])
                          ).unsqueeze(1)                         # (B,1,T,T)


try:
    from torch.nn.attention.flex_attention import (create_block_mask,
                                                   flex_attention)
    # compiled on its own: evaluate() runs the UNcompiled model, and an
    # uncompiled flex_attention silently materialises the full T x T score
    # matrix per head (Colab warning, 2026-10-07). Inside the compiled
    # training forward this nests and inlines.
    _flex = (torch.compile(flex_attention, dynamic=False), create_block_mask)
except ImportError:                       # old torch: dense fallback only
    _flex = None


# --canon-taps (2026-10-09 speed profile): the canon conv as 3 shifted
# multiply-adds the compiler fuses, instead of torch's generic depthwise conv
# kernels (3.3 ms/step plus two transposes at 512 x 2048 x 16). Same math.
CANON_TAPS = False
# --attn-backend cudnn: the SDPA call runs inside sdpa_kernel([CUDNN]). The
# global enable_*_sdp switches did NOT reach the compiled graph (the cuDNN
# arm of SP5_SPEED1 still ran the memory-efficient kernel, 2026-10-09)
ATTN_CUDNN = False
# --moe-upcycle expert dispatch. True: torch._grouped_mm, one kernel for all
# experts over the expert-sorted rows, fixed shapes (no host sync, no graph
# break under --compile); set by main() only after moe_grouped_probe passes
# on this GPU. False: per-expert matmuls on torch.split chunks, whose sizes
# are read back to the host once per block (a sync, and a graph break).
MOE_GROUPED = False
# --char-emb: characters per token spelling, incl. the begin/end markers
# (22 characters; 31 of the 32,000 corpus5 tokens are longer and are cut)
CHAR_LEN = 24


def causal_taps(z, w, lags=None):
    """Depthwise causal conv as k shifted multiply-adds (the --canon-taps
    form, which the compiler fuses): out[t] = sum_j w[:, j] * z[t-(k-1)+j].
    z (B, T, C), w (C, k), oldest tap first. lags (B, T, >= k): --doc-mask,
    a tap is zeroed where it would reach into the previous document. The
    weights are cast to the stream's dtype (fp32 promotion, see Block)."""
    k, T = w.shape[-1], z.shape[1]
    zs = F.pad(z, (0, 0, k - 1, 0))
    w = w.to(z.dtype)
    lg = lags[..., -k:].to(z.dtype) if lags is not None else None
    y = 0
    for j in range(k):
        t = zs[:, j:j + T] * w[:, j]
        y = y + (t * lg[..., j:j + 1] if lg is not None else t)
    return y


@torch.compiler.disable
def _experts_split(block, xs, counts):
    """--moe-upcycle fallback dispatch: each expert's MLP on its chunk of
    the expert-sorted rows xs, chunk sizes read back to the host. Kept out
    of --compile: inside the graph the sizes forced a recompile every step
    (dynamic=False) until the recompile limit; here the compiled frames on
    both sides see fixed shapes (one graph break per MoE block)."""
    return torch.cat([block.ffn(m, c) for m, c in
                      zip(block.experts, xs.split(counts.tolist()))])


class Expert(nn.Module):
    """One --moe-upcycle expert: a SwiGLU MLP (ff1 up, ffg gate, ff2 down),
    same names and shapes as a dense block's, so upcycling is a copy."""

    def __init__(self, H, ff):
        super().__init__()
        self.ff1, self.ffg = nn.Linear(H, ff), nn.Linear(H, ff)
        self.ff2 = nn.Linear(ff, H)
        nn.init.zeros_(self.ff2.weight); nn.init.zeros_(self.ff2.bias)


def moe_grouped_probe(dev, H, ff, E):
    """Can torch._grouped_mm run the expert shapes on this GPU in bf16,
    forward and backward, uneven and EMPTY groups included, and does it
    match per-expert matmuls? Returns (ok, message)."""
    if not hasattr(torch, "_grouped_mm"):
        return False, "torch._grouped_mm missing"
    try:
        g = torch.Generator(device=dev).manual_seed(0)
        sizes = [517, 0, 1203, 328][:E] + [64] * max(0, E - 4)
        N = sum(sizes)
        x = torch.randn(N, H, device=dev, generator=g).bfloat16()
        w = (torch.randn(E, ff, H, device=dev, generator=g) * 0.05).bfloat16()
        x.requires_grad_(); w.requires_grad_()
        offs = torch.tensor(sizes, device=dev).cumsum(0).to(torch.int32)
        y = torch._grouped_mm(x, w.transpose(1, 2), offs=offs)
        y.float().square().sum().backward()
        xr, wr = x.detach().clone().requires_grad_(), w.detach().clone(
            ).requires_grad_()
        yr = torch.cat([a @ wr[e].T for e, a in enumerate(xr.split(sizes))])
        yr.float().square().sum().backward()
        d = [(a.float() - b.float()).abs().max().item()
             / max(b.float().abs().max().item(), 1e-9)
             for a, b in ((y, yr), (x.grad, xr.grad), (w.grad, wr.grad))]
        ok = max(d) < 2e-2
        return ok, ("grouped_mm max rel diff vs per-expert: out %.1e, "
                    "grad x %.1e, grad w %.1e" % tuple(d))
    except Exception as ex:
        return False, f"grouped_mm failed: {str(ex).splitlines()[0][:100]}"


def spelling_table(itos, L=CHAR_LEN):
    """--char-emb: every token's spelling as character ids, (V, L) int64.
    0 = padding, 1 = begin, 2 = end of token, 3.. = the characters in
    sorted order of every character the tokenizer's strings contain.
    Returns (number of character ids, table)."""
    chars = sorted(set("".join(itos)))
    cid = {c: i + 3 for i, c in enumerate(chars)}
    out = torch.zeros(len(itos), L, dtype=torch.long)
    for t, s in enumerate(itos):
        ids = [1] + [cid[c] for c in s[:L - 2]] + [2]
        out[t, :len(ids)] = torch.tensor(ids)
    return len(chars) + 3, out


class CharCNN(nn.Module):
    """--char-emb (Kim et al. 2016, character-aware LM): a token's spelling
    -> character vectors (32 numbers each) -> four convolutions over the
    spelling, widths 2..5 (64 filters each, 256 in total), relu, the MAX of each
    filter over the positions -> one Linear to the embedding width. Tokens
    that share pieces of spelling ("evler", "evlerin") get related vectors
    even when one of them is rare."""

    def __init__(self, n_chars, E, dc=32, widths=(2, 3, 4, 5), per=64):
        super().__init__()
        self.cemb = nn.Embedding(n_chars, dc, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(dc, per, w) for w in widths)
        self.proj = nn.Linear(per * len(widths), E)

    def forward(self, spell):                    # (V, L) -> (V, E)
        # each conv as ONE matmul over all (token, position) windows, not
        # nn.Conv1d: same numbers, 22x faster fwd+bwd on the CPU at these
        # shapes (8.4 s -> 0.39 s; 32 channels in, batch 32000), and a
        # plain GEMM wherever it runs
        c = self.cemb(spell)                     # (V, L, dc)
        f = []
        for cv in self.convs:
            win = c.unfold(1, cv.kernel_size[0], 1)          # (V, P, dc, w)
            y = torch.einsum("vpcw,ocw->vpo", win, cv.weight) + cv.bias
            f.append(torch.relu(y).amax(1))
        return self.proj(torch.cat(f, -1))


class Block(nn.Module):
    """The repeatable unit: same width in and out, so it stacks.

        x = x + attention(norm(x))
        x = x + mlp(norm(x))

    Pre-norm keeps the identity path clean; the V slice of Wqkv and ff2 start
    at exactly zero, so a fresh stack of any depth is the identity at step 0
    and each block grows in.

    The MLP is relu by default; --swiglu swaps in the gated form (see
    build_block_model.py Block docstring for the full explanation).
    """

    def __init__(self, H, win, heads=4, dq=32, ff_mult=2, swiglu=False,
                 nope_heads=0, canon=False, rmsnorm=False, qk_norm=False,
                 vres=False, vres_learn=False, sandwich=False,
                 init_scale=0.0, relu2=False, no_attn=False, no_mlp=False,
                 fuse_ff=False, canon_k=3, parallel=False, attn_gate=False,
                 mlp_cap=0.0, gate_heads=False, rezero=False, moe=0,
                 conv_abc=False):
        super().__init__()
        # --mlp-cap: hidden values h -> c * tanh(h / c) before ff2 (see mlp)
        self.mlp_cap = mlp_cap
        self.relu2, self.no_attn, self.no_mlp = relu2, no_attn, no_mlp
        # --parallel-block (GPT-J / PaLM layout): attention and MLP both read
        # the SAME normalized input and their outputs are summed into the
        # residual; one LayerNorm per block, so n2 is not created
        self.parallel = parallel and not (no_attn or no_mlp)
        assert H % heads == 0, "width must divide by head count"
        assert 0 <= nope_heads < heads
        self.h, self.dq, self.T, self.swiglu = heads, dq, win, swiglu
        self.nope = nope_heads
        # --rmsnorm: x / rms(x) * g, no mean subtraction, no bias (the
        # Llama-family norm; one fewer reduction per norm, H fewer params)
        Norm = nn.RMSNorm if rmsnorm else nn.LayerNorm
        # a dropped sublayer creates NO modules: the point of --drop-attn /
        # --drop-mlp is to free parameters under the size cap, so leaving
        # the tensors allocated-but-unused would defeat the experiment
        if not no_attn:
            self.n1 = Norm(H)
        if not no_mlp and not self.parallel:
            self.n2 = Norm(H)
        self.qk_norm, self.vres = qk_norm, vres
        if vres_learn:
            # --vres-learn: the 0.5/0.5 value-shortcut mix becomes a learned
            # per-block scalar (ResFormer's lambda). sigmoid(0) = 0.5, so
            # init reproduces the fixed mix exactly. 1 param per block.
            self.vmix = nn.Parameter(torch.zeros(()))
        if sandwich:
            # --sandwich: Gemma-2 style, a second norm AFTER each sublayer
            # (sublayers are zero-init, and Norm(0) = 0, so the stack is
            # still the identity at step 0)
            if not no_attn:
                self.n3 = Norm(H)
            if not no_mlp:
                self.n4 = Norm(H)
        if qk_norm and not no_attn:
            # RMS-normalise q and k per head before RoPE (learned gain over
            # dq, shared across heads): bounds the attention logits, the
            # standard stability lever; 2*dq params per block
            self.qn, self.kn = nn.RMSNorm(dq), nn.RMSNorm(dq)
        self.qk = 2 * dq * heads
        if not no_attn:
            self.Wqkv = nn.Linear(H, self.qk + H)
            c, sn = rope_tables(dq, win, "cpu")
            self.register_buffer("rope_cos", c, persistent=False)
            self.register_buffer("rope_sin", sn, persistent=False)
        ff = int(ff_mult * H)
        if moe and not no_mlp:
            # --moe-upcycle E: the MLP becomes E experts (each a copy of the
            # trained MLP on load) and a router picks ONE per token (Switch
            # top-1). Small random router: identical experts make the choice
            # irrelevant at step 0, and a spread choice gives each expert
            # different tokens, so they diverge from the first step.
            assert swiglu and not fuse_ff, "--moe-upcycle: SwiGLU, unfused"
            self.experts = nn.ModuleList(Expert(H, ff) for _ in range(moe))
            self.router = nn.Linear(H, moe)
            nn.init.normal_(self.router.weight, std=0.02)
            nn.init.zeros_(self.router.bias)
        elif not no_mlp:
            if swiglu and fuse_ff:
                # --fuse-ff: the Wqkv trick applied to the MLP. Up rows
                # [0:ff] and gate rows [ff:2ff] live in ONE matrix; one
                # matmul, sliced apart at use. Math-identical, speed probe.
                self.ff12 = nn.Linear(H, 2 * ff)
            else:
                self.ff1 = nn.Linear(H, ff)
                if swiglu:
                    self.ffg = nn.Linear(H, ff)
            self.ff2 = nn.Linear(ff, H)
        # --init-scale: our default is zero-init on the value rows and on
        # ff2, which makes a fresh block the exact identity at step 0 and
        # lets depth "grow in". modded-nanogpt record 64 found a tuned
        # NONZERO init better, so this is the knob that tests that claim.
        if not no_mlp and not moe:
            if init_scale > 0:
                nn.init.normal_(self.ff2.weight, std=init_scale)
            else:
                nn.init.zeros_(self.ff2.weight)
            nn.init.zeros_(self.ff2.bias)
        if not no_attn:
            with torch.no_grad():                # weight is (out, in)
                if init_scale > 0:
                    self.Wqkv.weight[self.qk:].normal_(0, init_scale)
                else:
                    self.Wqkv.weight[self.qk:].zero_()
                self.Wqkv.bias[self.qk:].zero_()
        if canon:
            # depthwise causal conv on the residual stream (the "canon
            # layer" / Mamba-short-conv pattern); zero-init = identity.
            # --canon-k widens the taps (default 3, the measured winner)
            self.cv = nn.Conv1d(H, H, canon_k, groups=H)
            nn.init.zeros_(self.cv.weight); nn.init.zeros_(self.cv.bias)
        if attn_gate and not no_attn:
            # --attn-gate (Qiu et al. 2025, gated attention): the attention
            # output is multiplied elementwise by sigmoid(x . G), x being the
            # block's normalized input. One number per output channel per
            # token, so each head's contribution can be scaled down to ~0
            # where it is not useful. Zero init: sigmoid(0) = 0.5 everywhere.
            # --attn-gate-heads: ONE number per head per token (the paper's
            # head-wise form), H x heads weights instead of H x H.
            self.gate = nn.Linear(H, heads if gate_heads else H)
            nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.gate.bias)
        if conv_abc and not no_attn:
            # --conv-abc (Primer's depthwise conv after the A/B/C projection,
            # So et al. 2021; the "Canon-B" place of Allen-Zhu's canon
            # layers): every A, B and C number gets a 3-tap causal mix of its
            # own channel at t-2, t-1, t, ADDED to the row (residual), zero
            # init = identity. Applied to the Wqkv output BEFORE qk-norm and
            # RoPE: after the norm it could inflate A/B again and undo the
            # score bound; after RoPE it would add rows turned by different
            # position angles, so scores would stop depending on the offset
            # alone. 3 x (2 x heads x dq + H) params, no bias.
            self.cvabc = nn.Conv1d(self.qk + H, self.qk + H, 3,
                                   groups=self.qk + H, bias=False)
            nn.init.zeros_(self.cvabc.weight)
        if rezero:
            # --grow-blocks: the INSERTED block's whole contribution (canon,
            # attention, MLP) is multiplied by this scalar, init 0 (ReZero /
            # adaLN-Zero). Zeroing its weights would not do: the value
            # residual feeds block 0's C into its attention, so a zero-weight
            # block still writes. With rz = 0 it is exactly the identity, and
            # its own weights keep a normal init.
            self.rz = nn.Parameter(torch.zeros(()))

    def _res(self, y):
        """A residual contribution, times rz in an inserted block."""
        return y * self.rz.to(y.dtype) if hasattr(self, "rz") else y

    def attn(self, x, v1=None, mask=None, ve=None, qke=None, lags=None):
        """Returns (attention output, this block's own V). With --vres the
        caller passes block 0's V in as v1 and later blocks average it into
        their own (value residual, ResFormer 2024): a zero-parameter
        shortcut that keeps raw token identity reachable at every depth."""
        B, Tn, H = x.shape
        sp = lambda z, w: z.view(B, Tn, self.h, w).transpose(1, 2)
        qkv = self.Wqkv(x)
        if qke is not None:
            # --qk-embed: a token-only term added to the A and B rows
            # (exploratory arm; see TokenModel)
            qkv = torch.cat([qkv[..., :self.qk] + qke, qkv[..., self.qk:]], -1)
        if hasattr(self, "cvabc"):
            qkv = qkv + causal_taps(qkv, self.cvabc.weight[:, 0], lags)
        q = sp(qkv[..., :self.qk // 2], self.dq)
        k = sp(qkv[..., self.qk // 2:self.qk], self.dq)
        v = sp(qkv[..., self.qk:], H // self.h)
        v_own = v
        if self.qk_norm:
            q, k = self.qn(q), self.kn(k)
        if self.vres and v1 is not None:
            if hasattr(self, "vmix"):
                m = torch.sigmoid(self.vmix)
                v = m * v + (1 - m) * v1
            else:
                v = 0.5 * (v + v1)
        if ve is not None:
            # --value-embed: the token's own table row, projected per block,
            # added to the C rows (after the value residual mix)
            v = v + sp(ve, H // self.h)
        if self.rope_cos.shape[0] < Tn:            # generation can outrun win
            c, sn = rope_tables(self.dq, Tn, x.device)
            self.rope_cos, self.rope_sin = c, sn
        if self.nope:
            # the first `nope` heads skip RoPE: their scores depend on content
            # only, a distance-blind retrieval lane (position bias lives in
            # the other heads and the recent-token slots)
            n = self.nope
            q = torch.cat([q[:, :n], apply_rope(q[:, n:], self.rope_cos,
                                                self.rope_sin)], 1)
            k = torch.cat([k[:, :n], apply_rope(k[:, n:], self.rope_cos,
                                                self.rope_sin)], 1)
        else:
            q = apply_rope(q, self.rope_cos, self.rope_sin)
            k = apply_rope(k, self.rope_cos, self.rope_sin)
        # qk-norm's RMSNorm returns fp32 under autocast while v stays in the
        # autocast dtype. On CUDA the SDPA kernel reconciles that itself, so
        # these casts are no-ops there; on XLA it raises instead ("Expected
        # query, key, and value to have the same dtype"), which is what
        # stopped the TPU probe. Align DOWN to v so the attention still runs
        # in the autocast dtype rather than being silently promoted to fp32.
        if q.dtype != v.dtype:
            q, k = q.to(v.dtype), k.to(v.dtype)
        # cuDNN takes 16-bit inputs only; evaluate() runs without autocast
        # (fp32), so it keeps the default dispatch (SP5_SPEED2 crash)
        if mask is None and ATTN_CUDNN and q.dtype in (torch.bfloat16,
                                                       torch.float16):
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif (mask is None and q.device.type == "mps"
              and q.dtype in (torch.bfloat16, torch.float16)
              and q.shape[-1] != v.shape[-1]):
            # PyTorch 2.13 MPS bug: 16-bit inputs with A/B rows narrower
            # than C rows (32 vs 128 here) and is_causal=True let positions
            # see LATER tokens (outputs moved by up to 0.39 when only later
            # tokens changed; fp32, equal widths and CPU are exact). Bit-
            # model runs on the Mac at widths 184/192/256 (C rows 46/48/64)
            # trained and scored with the leak; width 128 (C rows 32) was
            # clean (2026-10-09). An explicit lower-triangle mask is exact.
            T_ = q.shape[-2]
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=torch.ones(T_, T_, dtype=torch.bool,
                                              device=q.device).tril())
        elif mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif mask.block is not None:
            out = _flex[0](q, k, v, block_mask=mask.block,
                           kernel_options=FLEX_OPTS)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.dense)
        out = out.transpose(1, 2).flatten(2)
        if hasattr(self, "gate"):
            # gate_mult 2 (--attn-gate-x2): 2*sigmoid, exactly 1 at the zero
            # init, so a gate added to a TRAINED model changes nothing at
            # step 0 (plain sigmoid starts at 0.5 = every output halved)
            g = getattr(self, "gate_mult", 1.0) * torch.sigmoid(self.gate(x))
            if g.shape[-1] == out.shape[-1]:
                out = out * g
            else:                       # per head: scale each head's slice
                out = (out.unflatten(-1, (g.shape[-1], -1))
                       * g.unsqueeze(-1)).flatten(-2)
        return out, v_own

    def mlp(self, x, aux=None):
        if hasattr(self, "router"):
            return self.moe_mlp(x, aux)
        return self.ffn(self, x)

    def ffn(self, m, x):
        """The MLP whose matrices live in m: the block itself, or one
        --moe-upcycle expert."""
        if self.swiglu:
            if hasattr(m, "ff12"):
                z = m.ff12(x)
                ff = z.shape[-1] // 2
                h = F.silu(z[..., ff:]) * z[..., :ff]
            else:
                h = F.silu(m.ffg(x)) * m.ff1(x)
        elif self.relu2:
            # ReLU squared: relu(z)^2. Two matrices instead of SwiGLU's
            # three, so at a fixed parameter budget the saving can be spent
            # on width elsewhere (modded-nanogpt record 5)
            h = torch.relu(m.ff1(x)) ** 2
        else:
            h = torch.relu(m.ff1(x))
        if self.mlp_cap:
            # SwiGLU's hidden value is a PRODUCT of two learned projections,
            # so one unit can grow quadratically: block 7 unit 1970 of the
            # 512x8 long run went 0 (174k) -> 15 (326k) -> 183 (360k) and
            # carried 99.7% of the gradient (2026-10-07). Soft cap: ~identity
            # well below c, never above it.
            h = self.mlp_cap * torch.tanh(h / self.mlp_cap)
        return m.ff2(h)

    def moe_mlp(self, x, aux=None):
        """--moe-upcycle: top-1 routing (Switch Transformer). p = softmax of
        the router's E scores; each token goes to its highest-p expert, whose
        output is multiplied by p_top / p_top.detach(): exactly 1 in value,
        so upcycled identical experts reproduce the dense MLP bit for bit,
        while the gradient of p_top still reaches the router. Tokens are
        sorted by expert so each expert runs ONE matmul on its rows.
        aux (a list) receives (balance loss, token share per expert)."""
        sh = x.shape
        xf = x.reshape(-1, sh[-1])
        E = len(self.experts)
        p = torch.softmax(self.router(xf).float(), -1)           # (N, E)
        pt, e = p.max(-1)
        oh = F.one_hot(e, E)
        counts = oh.sum(0)                                       # (E,)
        if aux is not None:
            # Switch balance loss: E * sum_e (share of tokens sent to e) x
            # (mean p of e). 1.0 when both are uniform, E when one expert
            # takes everything; only the mean-p factor carries gradient
            f = oh.float().mean(0)
            aux.append((E * (f * p.mean(0)).sum(), f))
        order = torch.argsort(e)
        xs = xf[order]
        if (MOE_GROUPED and torch.is_autocast_enabled(x.device.type)
                and torch.get_autocast_dtype(x.device.type) == torch.bfloat16):
            ys = self._experts_grouped(xs, e[order], counts)
        else:
            ys = _experts_split(self, xs, counts)
        y = torch.empty_like(ys).index_copy(0, order, ys)        # unsort
        return (y * (pt / pt.detach()).to(y.dtype)[:, None]).view(
            *sh[:-1], -1)

    def _experts_grouped(self, xs, es, counts):
        """Every expert's SwiGLU on its rows of the expert-sorted xs with
        torch._grouped_mm (bf16): one kernel per matrix for all experts, row
        group boundaries read on the GPU. Same math as ffn() per expert."""
        dt = torch.bfloat16
        offs = counts.cumsum(0).to(torch.int32)

        def mm(a, name):
            w = torch.stack([getattr(m, name).weight for m in self.experts])
            b = torch.stack([getattr(m, name).bias for m in self.experts])
            return (torch._grouped_mm(a, w.to(dt).transpose(1, 2), offs=offs)
                    + b.to(dt)[es])
        xs = xs.to(dt)
        h = F.silu(mm(xs, "ffg")) * mm(xs, "ff1")
        if self.mlp_cap:
            h = self.mlp_cap * torch.tanh(h / self.mlp_cap)
        return mm(h, "ff2")

    def forward(self, x, v1=None, mask=None, lags=None, ve=None, qke=None,
                aux=None, rv=None):
        """rv: LoopModel's round vector, added to the normalized attention
        input (None everywhere else)."""
        if hasattr(self, "cv"):
            k = self.cv.kernel_size[0]
            if lags is None and CANON_TAPS:
                # weights cast to the stream's dtype: the fp32 parameters
                # otherwise promote the residual stream to fp32 under
                # autocast, and every later matmul (the 4 output layers
                # too) ran in fp32 sgemm: 323 vs 125 ms/step (2026-10-09)
                T = x.shape[1]
                xs = F.pad(x, (0, 0, k - 1, 0))
                w = self.cv.weight[:, 0, :].to(x.dtype)         # (H, k)
                y = self.cv.bias.to(x.dtype)
                for j in range(k):
                    y = y + xs[:, j:j + T] * w[:, j]
                x = x + self._res(y)
            elif lags is None:
                x = x + self._res(self.cv(F.pad(x.transpose(1, 2), (k - 1, 0))
                                          ).transpose(1, 2))
            else:
                # --doc-mask: the same depthwise causal conv written out tap
                # by tap, each tap zeroed where it would reach into the
                # previous document (lags[..., j] is False there)
                # cast to the stream's dtype (same fp32-promotion bug as
                # --canon-taps; it made --doc-mask runs' streams fp32).
                # lags may be wider than k (--conv-abc needs 3): the last k
                # columns are this conv's taps
                T = x.shape[1]
                xs = F.pad(x, (0, 0, k - 1, 0))
                w = self.cv.weight[:, 0, :].to(x.dtype)         # (H, k)
                y = self.cv.bias.to(x.dtype)
                lg = lags[..., -k:].to(x.dtype)
                for j in range(k):
                    y = y + xs[:, j:j + T] * w[:, j] * lg[..., j:j + 1]
                x = x + self._res(y)
        v = None
        if self.parallel:
            hn = self.n1(x)
            a, v = self.attn(hn, v1, mask, ve, qke, lags)
            if hasattr(self, "rz"):
                return x + self._res(a + self.mlp(hn, aux)), v
            return x + a + self.mlp(hn, aux), v
        if not self.no_attn:
            xn = self.n1(x)
            if rv is not None:
                assert not self.parallel
                xn = xn + rv.to(xn.dtype)
            a, v = self.attn(xn, v1, mask, ve, qke, lags)
            x = x + self._res(self.n3(a) if hasattr(self, "n3") else a)
        if not self.no_mlp:
            m = self.mlp(self.n2(x), aux)
            x = x + self._res(self.n4(m) if hasattr(self, "n4") else m)
        return x, v


HASH_P = 2_147_483_647          # prime modulus: every intermediate < 2^52


def parse_hash_tables(spec):
    """"0,1@65536x128;0,2@65536x64" -> [((0, 1), 65536, 128), ((0, 2), ...)].
    Each table hashes the tokens at the listed offsets back from the current
    position (0 = the current token, 1 = the one before, ...) into `rows`
    rows of `rank` numbers."""
    out = []
    for part in filter(None, spec.split(";")):
        offs, shape = part.split("@")
        rows, rank = shape.split("x")
        out.append((tuple(int(o) for o in offs.split(",")), int(rows),
                    int(rank)))
    return out


def hash_rows(x, offsets, rows):
    """Row index per position for one hashed n-gram table. x (B,T) int64.
    Tokens before the window start are read as -1. Combine the ids with a
    polynomial mod a prime (distinct short tuples -> distinct values before
    the final fold), then scramble with a multiplier so the low bits that
    pick the row depend on every id."""
    h = torch.zeros_like(x)
    for j in offsets:
        xs = F.pad(x, (j, 0), value=-1)[:, :x.shape[1]] if j else x
        h = (h * 1_000_003 + xs + 2) % HASH_P
    return (h * 2_654_435_761 % HASH_P) % rows


class HashTable(nn.Module):
    """Hashed n-gram table: row = hash(tokens at `offsets`) mod rows, the
    row (rank numbers) times P (rank x H) is added to the residual stream.
    P starts at zero, so the table contributes nothing at step 0."""

    def __init__(self, offsets, rows, rank, H):
        super().__init__()
        self.offsets, self.rows = tuple(offsets), rows
        self.g = nn.Embedding(rows, rank)
        nn.init.normal_(self.g.weight, std=1.0)
        self.p = nn.Linear(rank, H, bias=False)
        nn.init.zeros_(self.p.weight)

    def forward(self, x):
        return self.p(self.g(hash_rows(x, self.offsets, self.rows)))


class TokenModel(nn.Module):
    """8 recent slots -> LayerNorm -> fc1 -> N blocks -> fc2. fc1 has NO relu:
    it is a linear adapter into the residual stream, the nonlinearity lives in
    the block MLPs. The slots survive from the char model unchallenged so far;
    whether verbatim recent-token slots still pay when a token already carries
    a word is one of the first A/Bs on this architecture (--slots 1 arm)."""

    def __init__(self, V, E, H, win, slots=8, blocks=8, block_heads=4,
                 dq=32, ff_mult=2, swiglu=False, nope_heads=0, canon=False,
                 loop_gate=False, tie=False, rmsnorm=False, qk_norm=False,
                 vres=False, softcap=0.0, ff_profile=None, vres_learn=False,
                 sandwich=False, half_gate=False, init_scale=0.0, relu2=False,
                 drop_attn=-1, drop_mlp=-1, embed_skip=False, fuse_ff=False,
                 canon_k=3, doc_mask=False, parallel=False, attn_gate=False,
                 hash_tables="", value_embed=0, qk_embed=0, mlp_cap=0.0,
                 mlp_cap_blocks=None, final_norm=False, mtp=0, mtp_ff=1.5,
                 attn_gate_x2=False, attn_gate_heads=False, grow_at=0,
                 moe=0, conv_abc=False, char_emb=0, char_len=CHAR_LEN):
        super().__init__()
        assert not (loop_gate and (value_embed or qk_embed)), \
            "--loop-gate's second pass does not feed the token tables"
        self.softcap = softcap
        self.doc_mask = doc_mask
        self.canon_k = canon_k
        self.moe, self.conv_abc = moe, conv_abc
        assert not tie or E == H, "tied embeddings require --emb == --hidden"
        self.K, self.T = slots, win
        self.emb = nn.Embedding(V, E)
        if tie:
            # one V x H matrix serves both ends: row t is token t's input
            # vector AND the head scores are h . row_t. The input side is
            # scale-insensitive (lnorm right after), so init at head scale;
            # N(0,1) rows would blow up the starting logits.
            nn.init.normal_(self.emb.weight, std=0.02)
        self.lnorm = nn.LayerNorm(slots * E)
        self.fc1 = nn.Linear(slots * E, H)
        # --grow-blocks AT: `blocks` counts the inserted block, which sits at
        # index AT (1 <= AT, so block 0, the value-residual source, stays
        # block 0). old[i] = the index block i had before the insertion
        # (None for the new one): every per-block option given by index
        # (--mlp-cap-blocks, --drop-attn/-mlp, --ff-profile, --half-gate's
        # midpoint) keeps meaning the SAME trained block after the shift.
        assert grow_at == 0 or 1 <= grow_at < blocks, "1 <= --grow-blocks AT <= blocks"
        old = [i if not grow_at or i < grow_at else
               (None if i == grow_at else i - 1) for i in range(blocks)]
        n_old = blocks - (1 if grow_at else 0)
        # --ff-profile: per-block MLP multiplier (OpenELM-style layer-wise
        # scaling; the 448-wide stream is untouched, only each block's
        # private MLP workspace varies)
        ffm = ff_profile or [ff_mult] * n_old
        assert len(ffm) == n_old, "--ff-profile needs one entry per block"
        self.blocks = nn.ModuleList(
            Block(H, win, block_heads, dq,
                  ffm[old[i]] if old[i] is not None else ff_mult, swiglu,
                  nope_heads, canon,
                  rmsnorm, qk_norm, vres, vres_learn, sandwich,
                  # the inserted block: normal init on its C rows and ff2
                  # too (rz keeps it silent), std 0.02
                  init_scale if old[i] is not None else (init_scale or 0.02),
                  relu2, old[i] == drop_attn, old[i] == drop_mlp,
                  fuse_ff=fuse_ff,
                  canon_k=canon_k, parallel=parallel, attn_gate=attn_gate,
                  gate_heads=attn_gate_heads, rezero=old[i] is None,
                  moe=moe, conv_abc=conv_abc,
                  # early blocks carry large STABLE outliers (block 2: 551,
                  # block 0: 363 at 326k), so the cap can be limited to the
                  # late blocks where the runaway happened
                  mlp_cap=(mlp_cap if mlp_cap_blocks is None
                           or old[i] in mlp_cap_blocks else 0.0))
            for i in range(blocks))
        # --half-gate's midpoint: after (old) block n_old // 2 - 1
        self.half_after = old.index(n_old // 2 - 1) if n_old > 1 else -1
        if embed_skip:
            # one zero-init gate per block, feeding the ORIGINAL embedded
            # input back into every block's output. Zero params of effect at
            # step 0, and gives deep blocks a direct view of the raw token
            # (modded-nanogpt records 9/11; same family as our value residual)
            self.eskip = nn.Parameter(torch.zeros(blocks))
        if loop_gate:
            # weight reuse: run the SAME blocks a second time,
            # a per-token zero-init gate decides how much of the second pass
            # applies (Universal Transformer / Mixture-of-Depths family)
            self.lgate = nn.Linear(H, 1)
            nn.init.zeros_(self.lgate.weight); nn.init.zeros_(self.lgate.bias)
        self.fc2 = nn.Linear(H, V, bias=not tie)
        if tie:
            self.fc2.weight = self.emb.weight
        if half_gate:
            # 2026-08-25 idea: the stack's two halves joined swiglu-
            # style. hA = after the first half, hB = after the second;
            # output = hA + silu(G hA) * (hB - hA). G is zero-init, so the
            # second half fades in, gated per-channel by the first half's
            # state. Created LAST so the shared init draws (emb, blocks,
            # fc2) stay bit-identical to the baseline at the same seed.
            self.hgate = nn.Linear(H, H)
            nn.init.zeros_(self.hgate.weight); nn.init.zeros_(self.hgate.bias)
        # ---- lookup tables (2026-10-08). Created LAST, after every other
        # init draw, and every projection starts at zero: at the same seed
        # the model is bit-identical to the one without tables at step 0.
        if hash_tables:
            # --hash-tables: hashed n-gram rows added to the stream input
            self.hash = nn.ModuleList(HashTable(o, r, k, H) for o, r, k
                                      in parse_hash_tables(hash_tables))
        if value_embed:
            # --value-embed R: one shared V x R token table; block i adds
            # row[token] . VP_i (R x H) to its C rows. Token identity
            # delivered straight into what attention copies, at every depth.
            self.vemb = nn.Embedding(V, value_embed)
            nn.init.normal_(self.vemb.weight, std=1.0)
            self.vproj = nn.ModuleList(nn.Linear(value_embed, H, bias=False)
                                       for _ in range(blocks))
            for m in self.vproj:
                nn.init.zeros_(m.weight)
        if final_norm:
            # --final-norm: LayerNorm on the last residual vector before the
            # tied head. Without it the vector's SIZE sets every logit's
            # scale, and the 512x8 long run learned to inflate it: final |h|
            # 1.8 (162k) -> 62 (346k), with one late MLP unit writing along
            # exactly that direction (|cos| 1.00) and logit spread 3.9 -> 138
            # (2026-10-07). Created after every other module, so the shared
            # init draws stay identical.
            self.fnorm = nn.LayerNorm(H)
        if qk_embed:
            # --qk-embed R: the same idea on the A and B side (exploratory)
            self.qkemb = nn.Embedding(V, qk_embed)
            nn.init.normal_(self.qkemb.weight, std=1.0)
            self.qkproj = nn.ModuleList(
                nn.Linear(qk_embed, 2 * dq * block_heads, bias=False)
                for _ in range(blocks))
            for m in self.qkproj:
                nn.init.zeros_(m.weight)
        if attn_gate_x2:
            for b in self.blocks:
                if hasattr(b, "gate"):
                    b.gate_mult = 2.0
        if mtp:
            # --mtp K: K chained extra heads (DeepSeek-V3 MTP style; the bit
            # model's branch heads, 2026-10-08). Branch k reads the previous
            # branch's stream (the trunk's for k = 1) PLUS P_k . emb(token
            # t+k), runs one narrow block, and the shared tied head predicts
            # token t+k+1 from it. P_k starts at zero and the block's output
            # rows start at zero, so every branch starts as a copy of the
            # head before it. Each branch has its own final norm (copied
            # from the trunk's on load). Created LAST: init draws unchanged.
            self.mtp = nn.ModuleList()
            for _ in range(mtp):
                b = Block(H, win, block_heads, dq, mtp_ff, swiglu, nope_heads,
                          canon, rmsnorm, qk_norm, vres, canon_k=canon_k)
                b.nxt = nn.Linear(H, H, bias=False)
                nn.init.zeros_(b.nxt.weight)
                if final_norm:
                    b.fnorm = nn.LayerNorm(H)
                self.mtp.append(b)
        if char_emb:
            # --char-emb: E_eff = E + gate * CharCNN(spelling), on BOTH ends
            # of the tied matrix (input rows and head). gate starts at 0, so
            # a loaded model is unchanged. The spelling table is a saved
            # buffer: a checkpoint rebuilds without the tokenizer meta.
            # Created LAST: the shared init draws stay identical.
            assert tie, "--char-emb is built for the tied matrix"
            self.charcnn = CharCNN(char_emb, E)
            self.char_gate = nn.Parameter(torch.zeros(()))
            self.register_buffer("spell", torch.zeros(V, char_len,
                                                      dtype=torch.long))
        self._w_cache = None

    def train(self, mode=True):
        # the eval-time E_eff cache (emb_weight) lives for one eval/train
        # switch: evaluate() starts with model.eval(), so every eval pass
        # (and every EMA swap in between) recomputes it once
        self._w_cache = None
        return super().train(mode)

    def emb_weight(self):
        """The vocabulary matrix as the model uses it: emb.weight, or under
        --char-emb E + gate * CharCNN(all V spellings), computed for all
        tokens at once. Training passes it into forward() once per step;
        in eval without gradients it is cached (see train())."""
        if not hasattr(self, "charcnn"):
            return self.emb.weight
        if self._w_cache is not None and not torch.is_grad_enabled():
            return self._w_cache
        w = self.emb.weight + self.char_gate * self.charcnn(self.spell)
        if not self.training and not torch.is_grad_enabled():
            self._w_cache = w
        return w

    def forward(self, x, feeds=None, w=None):    # x (B,T) ids
        """w: the vocabulary matrix for this step (--char-emb; computed
        from the module when None). With self.with_aux set (the trainer,
        around the training forward only) the result is (out, (moe balance
        loss, token share per block and expert)) under --moe-upcycle."""
        if w is None and hasattr(self, "charcnn"):
            w = self.emb_weight()
        e = self.emb(x) if w is None else F.embedding(x, w)
        pad = F.pad(e, (0, 0, self.K - 1, 0))
        rec = pad.unfold(1, self.K, 1).permute(0, 1, 3, 2)          # (B,T,K,E)
        mask = lags = None
        if self.doc_mask:
            # --doc-mask: no information crosses a document boundary. The
            # recent-token slots and the canon conv reach back 3 tokens and
            # attention reaches the whole window; all three are cut at the
            # separator (2026-10-07, for the 2048-token window). --conv-abc
            # reaches back 2 more inside attention: the same lags, >= 3 wide
            doc = doc_ids(x)
            rec = rec * same_doc_lags(doc, self.K).unsqueeze(-1)
            lags = same_doc_lags(doc, max(self.canon_k, 3 if self.conv_abc
                                          else 1)).to(e.dtype)
            mask = DocMask(doc)
        rec = rec.flatten(2)                                         # (B,T,K*E)
        h = self.fc1(self.lnorm(rec))
        if hasattr(self, "hash"):
            for t in self.hash:
                h = h + t(x)
        vt = self.vemb(x) if hasattr(self, "vemb") else None
        qt = self.qkemb(x) if hasattr(self, "qkemb") else None
        aux = [] if self.moe else None           # --moe-upcycle statistics
        h, v1 = self.trunk(h, mask, lags, vt, qt, aux)

        def ret(out):
            if not (aux and getattr(self, "with_aux", False)):
                return out
            return out, (torch.stack([a for a, _ in aux]).mean(),
                         torch.stack([f for _, f in aux]))
        if feeds is not None:
            # --mtp training/eval: feeds[k] (B,T) = token t+k+1 for branch k.
            # Returns the normed stream of every head: [A, B, C, ...]
            outs, g = [self.fnorm(h).to(h.dtype) if hasattr(self, "fnorm")
                       else h], h
            for b, fd in zip(self.mtp, feeds):
                ef = self.emb(fd) if w is None else F.embedding(fd, w)
                g, _ = b(g + b.nxt(ef), v1, mask, lags)
                outs.append(b.fnorm(g).to(g.dtype) if hasattr(b, "fnorm")
                            else g)
            return ret(outs)
        if hasattr(self, "fnorm"):
            # autocast runs LayerNorm in fp32 and RETURNS fp32; cast back to
            # the stream's dtype, or the fused head + loss (Liger casts the
            # head weight to match its input) runs the 32k-way matmul in
            # fp32: the final-norm long run took 107.7 ms/step vs ~57 before
            # (2026-10-08)
            h = self.fnorm(h).to(h.dtype)
        if getattr(self, "return_h", False):
            # --chunk-ce: the caller computes the loss slice by slice, so the
            # full (B,T,32000) logits tensor is never materialised
            return ret(h)
        return ret(self.head(h, w))

    def trunk(self, h, mask, lags, vt, qt, aux):
        """The block stack: stream in, stream out, plus block 0's V (the
        value-residual source the --mtp branches read too). LoopModel
        (loop_model.py) overrides this; everything around it is shared."""
        v1 = None                                # block 0's V (for --vres)
        hA = None
        h0 = h if hasattr(self, "eskip") else None    # the embedded input
        for i, b in enumerate(self.blocks):
            h, v = b(h, v1, mask, lags,
                     self.vproj[i](vt) if vt is not None else None,
                     self.qkproj[i](qt) if qt is not None else None, aux)
            if v1 is None and v is not None:
                v1 = v
            if h0 is not None:
                h = h + self.eskip[i] * h0
            if hasattr(self, "hgate") and i == self.half_after:
                hA = h
        if hA is not None:
            h = hA + F.silu(self.hgate(hA)) * (h - hA)
        if hasattr(self, "lgate"):
            h2 = h
            for b in self.blocks:
                h2, _ = b(h2, v1, mask, lags)
            h = h + self.lgate(h) * (h2 - h)
        return h, v1

    def head(self, h, w=None):
        """Logits. w: the step's vocabulary matrix under --char-emb (the
        tied head scores against E_eff too); computed when None."""
        if w is None and hasattr(self, "charcnn"):
            w = self.emb_weight()
        if getattr(self, "fp32_head", False):
            # refined bf16: blocks ran under ambient autocast, but the 32k-way
            # head + downstream loss stay fp32 (whole-forward bf16 measured a
            # +0.38 nats/char degradation at 10k)
            with torch.autocast(h.device.type, enabled=False):
                logits = (self.fc2(h.float()) if w is None
                          else F.linear(h.float(), w.float()))
        else:
            logits = self.fc2(h) if w is None else F.linear(h, w)  # (B,T,V)
        if self.softcap:
            # Gemma-2 style: squash every logit into (-cap, cap) with a tanh,
            # zero params; caps how confident the head can be
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits

    def liger_loss(self, h, y, w=None):
        """Fused linear cross-entropy (Liger). One kernel does the head
        matmul, the softmax and the loss, deriving the gradients inside the
        chunk loop, so the (tokens x 32000) logits never exist in memory AND
        nothing is recomputed in the backward pass (which is what --chunk-ce
        pays for). Reported 15-20% faster + 40-60% less memory on large
        vocabularies."""
        # the fused kernel needs weight and activations in one dtype; under
        # autocast h is bf16 while the master weight stays fp32, so cast the
        # weight the way autocast would (differentiable, grads land on fp32)
        # (--char-emb: w = this step's E_eff, the tied matrix has no bias)
        if w is None:
            w = self.emb_weight() if hasattr(self, "charcnn") else self.fc2.weight
        b = self.fc2.bias
        if w.dtype != h.dtype:
            w = w.to(h.dtype)
        if b is not None and b.dtype != h.dtype:
            b = b.to(h.dtype)
        return self._liger(w, h.reshape(-1, h.shape[-1]), y.reshape(-1), b)

    def chunked_loss(self, h, y, chunks, w=None):
        """Cross-entropy without ever holding all the logits.

        The logits tensor is by far the biggest object in the step
        (batch x win x 32000 x 4 bytes = 1 GB at batch 32, 8.4 GB at 256,
        which is what OOMs a 40 GB A100). Here the token rows are cut into
        `chunks` slices; each slice's logits are built, scored and freed,
        and recomputed in the backward pass by activation checkpointing.
        Cost: one extra head matmul. Saving: peak memory / chunks, and far
        less traffic through the memory bus.

        Returns the same number as cross_entropy(head(h), y) to float
        precision (sum-reduce per slice, divided by the token count once).
        """
        N = h.shape[0] * h.shape[1]
        hf, yf = h.reshape(N, -1), y.reshape(N)

        def slice_loss(hc, yc):
            return F.cross_entropy(self.head(hc, w).float(), yc,
                                   reduction="sum")

        total = 0.0
        for hc, yc in zip(hf.chunk(chunks), yf.chunk(chunks)):
            total = total + checkpoint(slice_loss, hc, yc, use_reentrant=False)
        return total / N


class ShuffledPasses:
    """--sampler shuffle: every window of the train stream exactly once per
    pass. The random sampler draws B starts per step WITH replacement, so a
    nominal epoch (steps x B x T = corpus tokens) sees ~63% of positions,
    some twice, ~37% never (found 2026-10-12).

    Pass p cuts the stream into n non-overlapping windows starting at
    offset o_p in [0, T): window i reads tokens o_p + i*T .. o_p + (i+1)*T
    + K (inputs, then targets one token on; neighbours share that one
    target token, so every position is an input once and a target once).
    The pass visits them in the order of a permutation of 0..n-1; o_p and
    the permutation come from a CPU generator seeded by (seed, p) alone.
    The passes are laid end to end as one sequence of units, and plain step
    s takes units [first(s), first(s) + count(s)), so any step's windows
    are computed directly: a resume or --start-step jumps there in O(1).

    n is the SAME for every pass (sized for the largest offset), so the
    unit -> (pass, index) map is a divmod. A pass leaves o_p < T tokens
    unread at the head and fewer than 2T + K at the tail.

    --mix2: from plain step mix2_from on, k2 of the B windows come from the
    second stream (still the global-RNG draw, unchanged), and this stream
    takes B - k2 per step; first(s) counts that, so the passes stay gapless.
    """
    def __init__(self, n_tok, T, K, B, seed, first_pass=0, k2=0,
                 mix2_from=0):
        self.T, self.B, self.seed = T, B, seed
        self.n = (n_tok - T - K) // T
        assert self.n >= B, "--sampler shuffle: fewer windows than a batch"
        self.base = first_pass * self.n
        self.k2, self.mix2_from = k2, (mix2_from if k2 else None)
        self._cache = {}

    def layout(self, p):
        """(offset, permutation) of pass p. The permutation is int32 (~14 MB
        at corpus6's ~3.6M windows); at most two passes are cached (a step
        can straddle a pass boundary)."""
        if p not in self._cache:
            g = torch.Generator().manual_seed(5_000_011 * self.seed + p)
            off = int(torch.randint(0, self.T, (1,), generator=g))
            perm = torch.randperm(self.n, generator=g, dtype=torch.int32)
            if len(self._cache) >= 2:
                self._cache.pop(min(self._cache))
            self._cache[p] = (off, perm)
        return self._cache[p]

    def count(self, s):
        return self.B - (self.k2 if self.mix2_from is not None
                         and s >= self.mix2_from else 0)

    def first(self, s):
        """unit index of plain step s's first window"""
        if self.mix2_from is None or s <= self.mix2_from:
            return self.base + self.B * s
        return (self.base + self.B * self.mix2_from
                + (self.B - self.k2) * (s - self.mix2_from))

    def unit_starts(self, u0, b):
        """start token of units u0 .. u0 + b - 1 (CPU int64)"""
        out, u = [], u0
        while u < u0 + b:
            p, i = divmod(u, self.n)
            j = min(self.n, i + u0 + b - u)
            off, perm = self.layout(p)
            out.append(off + self.T * perm[i:j].long())
            u += j - i
        return torch.cat(out)

    def starts(self, s, dev):
        return self.unit_starts(self.first(s), self.count(s)).to(dev)

    def fingerprint(self, p):
        """a resumed run must rebuild the SAME pass: a torch version whose
        randperm differs would otherwise change the data silently"""
        off, perm = self.layout(p)
        w = torch.arange(1, min(self.n, 4096) + 1, dtype=torch.int64)
        return off, int((perm[:len(w)].long() * w).sum())


def draw_starts(n1, n2, T, B, dev, gstep, mix2_from, mix2_frac, group=1,
                shuffle=None, replay=False):
    """Window starts for one training step: (stream-1 starts, stream-2
    starts or None). The ONLY place training draws from the RNG, so the
    resume fast-forward replays exactly the same calls (2026-08-29 bug).
    From global step mix2_from on, round(B * mix2_frac) of the B windows
    come from the second stream (corpus4's final-phase data).
    shuffle: a ShuffledPasses; stream 1 then comes from it (no RNG draw)
    and only stream 2 draws, so replay=True (the resume fast-forward)
    skips stream 1 entirely."""
    k2 = round(B * mix2_frac) if n2 and gstep >= mix2_from else 0
    if shuffle is not None:
        s1 = None if replay else shuffle.starts(gstep, dev)
        assert s1 is None or len(s1) == B - k2
    elif group > 1:
        base = torch.randint(0, n1 - group * T - 1, ((B - k2) // group,),
                             device=dev)
        s1 = (base.view(-1, 1) + T * torch.arange(group, device=dev)).flatten()
    else:
        s1 = torch.randint(0, n1 - T - 1, (B - k2,), device=dev)
    s2 = torch.randint(0, n2 - T - 1, (k2,), device=dev) if k2 else None
    return s1, s2


def extras_before(g, total, n_extra):
    """--stochastok-extra: how many of the n_extra split-input steps come
    before global step g in a run of `total` global steps. They sit at the
    midpoints of n_extra equal slices of the run, so step g is an extra step
    exactly when extras_before(g + 1) > extras_before(g), the spacing is
    total / n_extra (+-1 step), and the answer depends on g alone: a resumed
    run makes the same split/plain decision at every step."""
    return (g * n_extra + total // 2) // total if n_extra else 0


def ce_z(lg, yy, z=0.0):
    """Mean cross-entropy over the scored rows (target -100 = no loss) plus
    the PaLM z-loss z * logsumexp(logits)^2, averaged over the SAME rows:
    that is how Liger's lse_square_scale counts them (ignored rows add
    nothing), so --stochastok-input steps get one z-loss on both paths.
    lg (N, V) fp32, yy (N,)."""
    ce = F.cross_entropy(lg, yy)
    if z:
        # pulls log Z (the softmax normaliser) toward 0. A masked mean, not
        # lse[keep]: boolean indexing would sync with the host every step
        keep = (yy != -100).to(lg.dtype)
        ce = ce + z * ((torch.logsumexp(lg, -1).pow(2) * keep).sum()
                       / keep.sum().clamp(min=1))
    return ce


# tests only: called once per training step with the step's real batch
# (gstep, lr, x, lab, extra, model), after the batch is built and before
# the forward pass; None in every real run
STEP_HOOK = None


def stochastok(full, left, right, p, gen=None):
    """StochasTok (Sims et al. 2025), training only. full (B, L) token ids;
    left/right[t] = the two tokens t was merged from (-1 for alphabet
    tokens, which cannot split). Each splittable token is replaced by its
    two parents with probability p; the row is then re-packed and cut back
    to L tokens. The split pieces concatenate to exactly the same text, so
    this changes the TOKENIZATION the model sees, never the content."""
    B, L = full.shape
    split = (left[full] >= 0) & (torch.rand(full.shape, device=full.device,
                                            generator=gen) < p)
    width = 1 + split.long()
    pos = width.cumsum(1) - width                 # start of each token's slot
    out = torch.full((B, 2 * L), -1, dtype=full.dtype, device=full.device)
    first = torch.where(split, left[full], full)
    out.scatter_(1, pos, first)
    pos2 = torch.where(split, pos + 1, torch.full_like(pos, 2 * L - 1))
    out.scatter_(1, pos2, torch.where(split, right[full],
                                      out.gather(1, pos2)))
    return out[:, :L]


def stochastok_map(full, left, right, p, gen=None):
    """--stochastok-input: the SAME split draw as stochastok() (same
    generator calls), plus, for every output slot, the index of the
    original token it came from and whether it is that token's last piece.
    Returns (pieces, src, last), each (B, L)."""
    B, L = full.shape
    split = (left[full] >= 0) & (torch.rand(full.shape, device=full.device,
                                            generator=gen) < p)
    width = 1 + split.long()
    pos = width.cumsum(1) - width
    out = torch.full((B, 2 * L), -1, dtype=full.dtype, device=full.device)
    src = torch.zeros((B, 2 * L), dtype=torch.long, device=full.device)
    last = torch.zeros((B, 2 * L), dtype=torch.bool, device=full.device)
    idx = torch.arange(L, device=full.device).expand(B, L)
    out.scatter_(1, pos, torch.where(split, left[full], full))
    src.scatter_(1, pos, idx)
    last.scatter_(1, pos, ~split)
    # the second piece of a split token; unsplit tokens write a dummy slot
    # past the kept range (2L - 1), which is cut off below
    pos2 = torch.where(split, pos + 1, torch.full_like(pos, 2 * L - 1))
    out.scatter_(1, pos2, torch.where(split, right[full], out.gather(1, pos2)))
    src.scatter_(1, pos2, torch.where(split, idx, src.gather(1, pos2)))
    last.scatter_(1, pos2, split | last.gather(1, pos2))
    return out[:, :L], src[:, :L], last[:, :L]


def split_input_targets(full, left, right, p, gen, T, K):
    """--stochastok-input training rows. full (B, >= T + K + 1) ORIGINAL
    tokens. Input = the split pieces; head j's target at a slot = the
    original token j+1 after the token that slot came from. Slots holding a
    non-final piece get target -100 (no loss): their true next item is the
    piece that follows, which the head is never trained to output. Feeds
    (fed to the chained branches) keep the real token ids everywhere."""
    pieces, src, last = stochastok_map(full, left, right, p, gen)
    x, src, last = pieces[:, :T], src[:, :T], last[:, :T]
    tg = [full.gather(1, src + 1 + j) for j in range(K + 1)]
    lab = [torch.where(last, t, torch.full_like(t, -100)) for t in tg]
    return x, tg, lab


def evaluate_split_input(model, ids_t, lens_t, dev, T, left, right, p,
                         skip=64, n_tok=None):
    """Plain-text loss of head A when the INPUT is split (fixed seed): only
    last-piece slots are scored, each against the original next token, and
    divided by those tokens' characters, so it is in the same units as
    val/char and equals it when nothing splits."""
    g_ = torch.Generator(device=dev).manual_seed(12345)
    full = ids_t[:n_tok].long().unsqueeze(0)
    pieces, src, last = stochastok_map(full, left, right, p, g_)
    pieces, src, last = pieces[0], src[0], last[0]
    ok = last & (src + 1 < full.shape[1])
    tgt = full[0].gather(0, (src + 1).clamp(max=full.shape[1] - 1))
    model.eval()
    was_h, model.return_h = getattr(model, "return_h", False), False
    tot = nch = 0.0
    with torch.no_grad():
        for s in range(0, len(pieces) - T, T - skip):
            lg = model(pieces[s:s + T][None])[0, skip:]
            m = ok[s + skip:s + T]
            yy = tgt[s + skip:s + T]
            ce = F.cross_entropy(lg.float(), yy, reduction="none")
            tot += ce[m].sum().item()
            nch += lens_t[yy[m]].sum().item()
    model.train()
    model.return_h = was_h
    return tot / nch


def evaluate_heads(model, ids_t, lens_t, dev, T, K, skip=64, windows_max=64):
    """--mtp: nats/char of head A and of each chained head on the same val
    windows (first windows_max), every branch fed the TRUE earlier tokens,
    as in training. Head j predicts token t+j+1."""
    batch = max(1, 64 * 256 // T)
    model.eval()
    tot, nch = [0.0] * (K + 1), [0] * (K + 1)
    starts = torch.arange(0, len(ids_t) - T - K - 1, T - skip,
                          device=dev)[:windows_max]
    with torch.no_grad():
        for s in range(0, len(starts), batch):
            x, y = windows(ids_t, starts[s:s + batch], dev, T + K)
            hs = model(x[:, :T], [y[:, k:k + T] for k in range(K)])
            for j, h in enumerate(hs):
                yy = y[:, j:j + T][:, skip:]
                lg = model.head(h[:, skip:])
                tot[j] += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]),
                                          yy.reshape(-1), reduction="sum").item()
                nch[j] += lens_t[yy].sum().item()
    model.train()
    return [t / n for t, n in zip(tot, nch)]


# --profile: every kernel lands in one bucket (first match wins), so the
# step time splits into the parts the speed ideas target (2026-10-09)
PROF_GROUPS = [
    ("attention", ("fmha", "flash", "attention", "attn", "cudnn", "sdpa")),
    ("loss (Liger)", ("liger", "cross_entropy", "_ce_")),
    ("matmul", ("gemm", "cutlass", "sm80_", "sm90_", "sm100_", "sm120_",
                "ampere_", "cublas", "matmul", "_mm", "addmm", "nvjet")),
    ("optimizer/EMA/clip", ("adam", "foreach", "lerp", "norm_kernel_",
                            "multi_tensor")),
    ("fused element-wise (compiled)", ("triton_",)),
    ("copies/casts", ("copy", "cast", "fill", "memset", "memcpy")),
]


def profile_report(prof, n_steps):
    """Print the kernel time per training step, grouped (PROF_GROUPS), and
    the 25 most expensive kernels."""
    totals, names = {}, []
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", None)
        if t is None:
            t = getattr(e, "self_cuda_time_total", 0)
        if not t or e.device_type is None or "CUDA" not in str(e.device_type):
            continue
        k = e.key.lower()
        g = next((name for name, pats in PROF_GROUPS
                  if any(p in k for p in pats)), "other")
        totals[g] = totals.get(g, 0.0) + t
        names.append((t, g, e.key))
    tot = sum(totals.values())
    print(f"PROFILE: GPU kernel time per step {tot / n_steps / 1000:.2f} ms "
          f"(over {n_steps} steps)", flush=True)
    for g, t in sorted(totals.items(), key=lambda kv: -kv[1]):
        print(f"  {g:<32} {t / n_steps / 1000:8.2f} ms  {t / tot:6.1%}")
    print("PROFILE top kernels (ms/step, group, name):")
    for t, g, k in sorted(names, reverse=True)[:25]:
        print(f"  {t / n_steps / 1000:8.3f}  {g:<20} {k[:110]}")


def attention_backends(dev, dq, dv, T):
    """Which SDPA backends accept OUR attention shape (A/B rows dq wide, C
    rows dv wide, causal, bf16)?"""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    q = torch.randn(2, 4, T, dq, device=dev, dtype=torch.bfloat16)
    v = torch.randn(2, 4, T, dv, device=dev, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    g = torch.randn(2, 4, T, dv, device=dev, dtype=torch.bfloat16)
    out, ref = [], None
    for b in ("EFFICIENT_ATTENTION", "FLASH_ATTENTION", "CUDNN_ATTENTION",
              "MATH"):
        if not hasattr(SDPBackend, b):
            continue
        try:
            qq, kk, vv = (t.detach().requires_grad_() for t in (q, k, v))
            with sdpa_kernel([getattr(SDPBackend, b)]):
                o = F.scaled_dot_product_attention(qq, kk, vv, is_causal=True)
            o.backward(g)
            res = [o.float(), qq.grad.float(), kk.grad.float(), vv.grad.float()]
            if ref is None:
                ref, tag = res, "reference"
            else:
                d = [(a - r).abs().max().item() / max(r.abs().max().item(), 1e-9)
                     for a, r in zip(res, ref)]
                tag = ("max rel diff vs efficient: out %.1e, grads A %.1e "
                       "B %.1e C %.1e" % tuple(d))
            out.append(f"{b}: ok ({tag})")
        except Exception as ex:
            out.append(f"{b}: NO ({str(ex).splitlines()[0][:60]})")
    return out


def upgrade_state_dict(sd, model, grow_at=0):
    """2026-10-12 screens: rewrite a checkpoint's state dict into this
    model's layout where the model ADDS something the checkpoint lacks, so
    the loaded model computes exactly what the checkpoint did:

      --grow-blocks AT  blocks AT.. move to AT+1.. (also --embed-skip's
                        scalars and the --value/--qk-embed projections);
                        the new block AT loads nothing, its rz = 0 mutes it
      --moe-upcycle E   each block's ff1/ffg/ff2 is copied into all E
                        experts (the router keeps its fresh init)
      --grow-ff N       ff1/ffg rows past the trained ones keep the fresh
                        init, ff2's new COLUMNS are zero: the new hidden
                        units are computed but nothing reads them yet
      --conv-abc, --char-emb: not in sd, they keep their identity init
                        (zero taps; zero gate)

    Returns (sd, notes); notes is empty when the checkpoint already has
    the model's layout (a resume of such a run)."""
    msd = model.state_dict()
    sd, notes = dict(sd), []
    if grow_at and f"blocks.{grow_at}.rz" not in sd:
        pat = re.compile(r"^(blocks|vproj|qkproj)\.(\d+)\.(.*)$")
        out = {}
        for k, v in sd.items():
            m = pat.match(k)
            if m and int(m[2]) >= grow_at:
                k = f"{m[1]}.{int(m[2]) + 1}.{m[3]}"
            out[k] = v
        if "eskip" in out:
            e = out["eskip"]
            out["eskip"] = torch.cat([e[:grow_at], e.new_zeros(1),
                                      e[grow_at:]])
        sd = out
        notes.append(f"block inserted at index {grow_at} (old blocks "
                     f"{grow_at}.. now {grow_at + 1}.., rz = 0)")
    up = [k for k in sd
          if re.match(r"^blocks\.\d+\.(ff1|ffg|ff2)\.(weight|bias)$", k)
          and k not in msd and k.replace(".ff", ".experts.0.ff", 1) in msd]
    for k in up:
        v = sd.pop(k)
        for j in range(model.moe):
            sd[k.replace(".ff", f".experts.{j}.ff", 1)] = v.clone()
    if up:
        notes.append(f"every MLP upcycled into {model.moe} identical experts")
    widened = set()
    for k in list(sd):
        if k not in msd or sd[k].shape == msd[k].shape:
            continue
        v, t = sd[k], msd[k].detach().to("cpu", copy=True)
        if (re.search(r"\.ff[1g]\.(weight|bias)$", k)
                and v.shape[1:] == t.shape[1:] and v.shape[0] < t.shape[0]):
            t[:v.shape[0]] = v                   # new rows: fresh init
        elif (k.endswith(".ff2.weight") and v.shape[0] == t.shape[0]
              and v.shape[1] < t.shape[1]):
            t.zero_()
            t[:, :v.shape[1]] = v                # new columns: zero
        else:
            continue                             # load_state_dict raises
        sd[k] = t.to(v.dtype)
        widened.add((v.shape[0] if ".ff2." not in k else v.shape[1],
                     t.shape[0] if ".ff2." not in k else t.shape[1]))
    for a, b in sorted(widened):
        notes.append(f"MLP hidden widened {a} -> {b} (new ff2 columns 0)")
    return sd, notes


def added_on_load(k, grow_at=0):
    """Keys a checkpoint upgraded by upgrade_state_dict may lack: they keep
    the model's own init (identity by construction)."""
    return ((grow_at and k.startswith((f"blocks.{grow_at}.",
                                       f"vproj.{grow_at}.",
                                       f"qkproj.{grow_at}.")))
            or ".router." in k or ".cvabc." in k
            or k.startswith(("charcnn.", "char_gate", "spell")))


def to_cpu(obj):
    """Deep copy of a checkpoint dict with every tensor on the CPU."""
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


def load_tokens(path, dev, chunk=1 << 28):
    """uint16 token file -> int16 tensor on dev, copied in chunks from a
    memory map: corpus4 is ~9.6 GB, and np.load + astype would hold two full
    copies in host RAM at once."""
    a = np.load(path, mmap_mode="r")
    out = torch.empty(len(a), dtype=torch.int16, device=dev)
    for i in range(0, len(a), chunk):
        out[i:i + chunk] = torch.from_numpy(
            np.ascontiguousarray(a[i:i + chunk]).astype(np.int16)).to(dev)
    return out


def windows(ids_t, starts, dev, T):
    """Slice B windows: inputs x[s..s+T-1], targets y = next token. ids live
    on the GPU as int16 and are cast to int64 per window."""
    r = torch.arange(T, device=dev)
    ix = starts.view(-1, 1) + r
    return ids_t[ix].long(), ids_t[ix + 1].long()


def evaluate(model, ids_t, lens_t, dev, T, skip=64, batch=None):
    """Score every position with at least `skip` TOKENS of real context.
    Returns (nats/char, nats/token): total nats over scored positions divided
    by the total character length of the target tokens (exact conversion, the
    scoreboard number) and by the position count (the optimizer's view)."""
    # a fixed token budget per forward, not a fixed window count: 64 windows
    # of 2048 tokens would put ~131k x 32000 logits in memory at once
    batch = batch or max(1, 64 * 256 // T)
    if dev == "mps":
        # Mac unified memory: one 64 x 256 batch is ~2 GB of fp32 logits plus
        # the softmax, and the MPS cache kept such blocks across the 19
        # ruler cards: a 1-step smoke run reached a 53 GB footprint and
        # filled swap (2026-10-08). Smaller batches + a cache flush per call.
        batch = max(1, batch // 8)
    model.eval()
    # --chunk-ce makes forward() return h; eval wants logits, and its own
    # no_grad batches are small enough to materialise them
    was_h, model.return_h = getattr(model, "return_h", False), False
    tot, n_tok, n_char = 0.0, 0, 0
    # windows advance by T - skip (the first skip positions of each window
    # are context only); a window no longer than skip scores nothing
    assert T > skip, f"eval window {T} must be longer than its {skip}-token skip"
    starts_all = torch.arange(0, len(ids_t) - T - 1, T - skip, device=dev)
    with torch.no_grad():
        for s in range(0, len(starts_all), batch):
            x, y = windows(ids_t, starts_all[s:s + batch], dev, T)
            logits = model(x)[:, skip:]
            yy = y[:, skip:]
            tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   yy.reshape(-1), reduction="sum").item()
            n_tok += yy.numel()
            n_char += lens_t[yy].sum().item()
    model.train()
    model.return_h = was_h
    if dev == "mps":
        torch.mps.empty_cache()
    return tot / n_char, tot / n_tok


def load_ruler10(path, dev):
    """ruler10.npz (build_ruler10.py) -> {domain: int16 token tensor}."""
    z = np.load(path)
    return {d: torch.from_numpy(z[d].astype(np.int16)).to(dev) for d in z.files}


def ruler10(model, doms, lens_t, dev, T):
    """THE SCOREBOARD from 2026-10-05: equal-weight mean of nats/char over
    the ten domain cards, each scored exactly like evaluate(). Returns
    (mean, {domain: nats/char})."""
    per = {d: evaluate(model, ids, lens_t, dev, T)[0] for d, ids in doms.items()}
    return sum(per.values()) / len(per), per


# The MLP layers --fp8-mlp converts, by attribute name. ff12 is the fused
# up+gate matrix (--fuse-ff), ff1/ffg the unfused pair, ff2 the down
# projection. Deliberately NOT here: fc2 (the head, tied to the embedding
# table), fc1 (the slot adapter), and Wqkv: attention's matmuls are narrow
# (matching width 32) and their product feeds a softmax, where the format's
# ~6% rounding gap perturbs the attention pattern directly.
FP8_MLP_LAYERS = ("ff1", "ffg", "ff12", "ff2")


def adamw_param_groups(model, wd=0.0, wd_embed=0.0, betas=(0.9, 0.999),
                       betas_embed=None, betas_scalar=None):
    """Four-way partition for AdamW, so weight decay and betas can differ
    by parameter role:

      embed   the vocab matrix (tied: one V x H tensor serving both ends;
              untied: emb.weight and fc2.weight). A lookup, not a
              transformation -- and when tied, decaying it also shrinks
              every logit, so it gets its own knobs.
      matrix  the block matrices, exactly the Muon-era partition from
              muon.split_parameters (2-D, inside blocks, canon conv
              excluded). --wd lands here and ONLY here.
      adapter fc1, the input adapter. A matrix, but an input layer by the
              same reasoning that kept it off Muon: no decay, global betas.
      scalar  norm gains, biases, learned scalars, conv taps. Never decayed
              (decaying a norm gain toward zero fights the norm's job).

    Lookup tables (--hash-tables, --value-embed, --qk-embed): the tables go
    with "embed" and their projections with "adapter". A table row only
    gets a gradient when its token/n-gram occurs; decoupled decay would
    shrink every rare row on every step in between. --char-emb follows the
    same rule: its character table is "embed", its convs and projection
    "adapter", its gate "scalar". --moe-upcycle's experts and routers are
    block matrices; --conv-abc's taps (3-D, like the canon conv) scalars.

    betas_embed / betas_scalar of None fall back to the global pair. With
    every default this is update-identical to Adam on model.parameters().
    """
    betas = tuple(betas)
    roles = {"embed": [], "matrix": [], "adapter": [], "scalar": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if (name in ("emb.weight", "fc2.weight", "vemb.weight", "qkemb.weight",
                     "charcnn.cemb.weight")
                or (name.startswith("hash.") and ".g." in name)):
            roles["embed"].append(p)
        elif name.startswith(("hash.", "vproj.", "qkproj.", "charcnn.")):
            roles["adapter"].append(p)
        elif (name.startswith(("blocks.", "mtp.", "cores.")) and p.ndim == 2
              and ".cv." not in name):
            roles["matrix"].append(p)
        elif name.startswith("banks.") and (
                name.endswith(("w1", "wg", "w2", "router.weight"))):
            # LoopModel's bank: the experts' stacked (n, out, in) matrices
            # and the router are block matrices like a dense block's MLP
            roles["matrix"].append(p)
        elif name == "fc1.weight":
            roles["adapter"].append(p)
        else:
            roles["scalar"].append(p)
    hyper = {
        "embed": (wd_embed, tuple(betas_embed) if betas_embed else betas),
        "matrix": (wd, betas),
        "adapter": (0.0, betas),
        "scalar": (0.0, tuple(betas_scalar) if betas_scalar else betas),
    }
    return [{"name": r, "params": ps, "weight_decay": hyper[r][0],
             "betas": hyper[r][1]}
            for r, ps in roles.items() if ps]


def mean_row_norm(w):
    """Average L2 norm of a vocabulary matrix's rows, in fp32 regardless of
    the tensor's storage dtype (bf16 would round the answer visibly)."""
    return w.detach().float().norm(dim=1).mean().item()


def emb_seed_scale(src_norm, fresh_norm, mode):
    """Multiplier applied to a seeded embedding table.

    'native' keeps the converged magnitude, which under --tie is the
    confound that voided the first run of this experiment. 'match' brings
    the seed to the fresh init's magnitude so only DIRECTION is inherited.
    Anything else is read as an explicit float, for bracketing between them.
    """
    if mode == "native":
        return 1.0
    if mode == "match":
        if src_norm == 0.0:
            raise SystemExit("--init-emb-scale match: seed table has zero "
                             "row norm, nothing to match against")
        return fresh_norm / src_norm
    return float(mode)


class EMA:
    """Exponential moving average of the weights (--ema DECAY).

    After every optimizer step: avg = avg + (1 - d) * (w - avg), in fp32,
    with d ramped as min(DECAY, (1 + n) / (10 + n)) so the average is not
    dominated by the random init early on. Training never reads it; evals
    score it next to the live weights by swapping it in and back out."""

    def __init__(self, model, decay):
        self.decay, self.n = decay, 0
        self.named = [(k, p) for k, p in model.named_parameters()]
        self.avg = [p.detach().float().clone() for _, p in self.named]

    @torch.no_grad()
    def update(self):
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        torch._foreach_lerp_(self.avg, [p.detach().float()
                                        for _, p in self.named], 1 - d)
        self.n += 1

    @contextlib.contextmanager
    def swapped(self):
        with torch.no_grad():
            live = [p.detach().clone() for _, p in self.named]
            for (_, p), a in zip(self.named, self.avg):
                p.copy_(a)
        try:
            yield
        finally:
            with torch.no_grad():
                for (_, p), w in zip(self.named, live):
                    p.copy_(w)

    def state_dict(self):
        return {"n": self.n, "avg": {k: a for (k, _), a
                                     in zip(self.named, self.avg)}}

    def load_state_dict(self, sd):
        """Params missing from sd (added since, e.g. --final-norm on a
        resume) keep their current value as the average."""
        self.n = sd["n"]
        for (k, _), a in zip(self.named, self.avg):
            if k in sd["avg"]:
                a.copy_(sd["avg"][k])


def clamp_qk_gains(model, cap):
    """--qk-gain-max. After qk-norm, the scores are set by the learned gains
    alone: score = (norm(x.A) * gA) . (norm(x.B) * gB) / sqrt(dq). The
    gains sit in the no-decay group, and in the 512x8 long run block 7's
    ran away between steps 174k and 184k (largest gain 3.5 -> 25 -> ~100 at
    250k; score scale 22 -> 136 -> 2102), softmax went one-hot and the
    gradient spiked to 2,764 (2026-10-07). Healthy blocks top out at 7.3,
    so a cap of 10 touches only a runaway."""
    with torch.no_grad():
        for b in model.blocks:
            if hasattr(b, "qn"):
                b.qn.weight.clamp_(-cap, cap)
                b.kn.weight.clamp_(-cap, cap)


EC_FROM, EC_TO = 100, 400       # --equal-clock timing window (warmup is 500)


def equal_clock_steps(ref_steps, ref_ms, ms):
    """Steps that take the same wall clock as ref_steps at ref_ms each."""
    return max(EC_TO + 1, round(ref_steps * ref_ms / ms))


def cautious_decay(opt, lr):
    """Cautious weight decay (Chen et al. 2025). Plain decoupled decay
    shrinks every entry: p -= lr * wd * p. Here an entry is shrunk only if
    the Adam step just taken ALSO moved it toward zero, i.e. the step
    direction (sign of the first moment, the denominator is positive) has
    the same sign as the entry. Entries the gradient is pushing outward are
    left alone instead of being pulled two ways."""
    with torch.no_grad():
        for g in opt.param_groups:
            wd = g.get("cwd", 0.0)
            if not wd:
                continue
            for p in g["params"]:
                st = opt.state.get(p)
                if not st or "exp_avg" not in st:
                    continue
                keep = (st["exp_avg"] * p > 0).to(p.dtype)
                p.addcmul_(p, keep, value=-lr * wd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=int, default=48)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--block-heads", type=int, default=4)
    ap.add_argument("--dq", type=int, default=32,
                    help="query/key width per head inside the blocks")
    ap.add_argument("--ff-mult", type=float, default=2,
                    help="block MLP expansion: ff1 maps H -> ff_mult*H")
    ap.add_argument("--swiglu", action="store_true",
                    help="gated MLP in the blocks instead of relu; 3 matrices "
                         "per MLP instead of 2, so drop --ff-mult by a third "
                         "for a matched-parameter A/B")
    ap.add_argument("--canon-conv", action="store_true",
                    help="kernel-3 depthwise causal conv before each block "
                         "(canon-layer / Mamba-short-conv pattern), zero-init")
    ap.add_argument("--loop-gate", action="store_true",
                    help="run the block stack a SECOND time with the same "
                         "weights; a zero-init per-token gate blends the "
                         "second pass in (~2x block compute, "
                         "zero extra block params)")
    ap.add_argument("--tie", action="store_true",
                    help="tie the embedding and the lm-head into one V x H "
                         "matrix (forces E = H; Press & Wolf 2016). Drops "
                         "the separate head, doubles the gradient signal "
                         "per vocab row; fc1 grows (slots*H input)")
    ap.add_argument("--nope-heads", type=int, default=0,
                    help="per block, this many heads skip RoPE and attend on "
                         "content alone (distance-blind retrieval lane); "
                         "an A/B idea, untested")
    ap.add_argument("--slots", type=int, default=8,
                    help="recent tokens concatenated into the head input. "
                         "Verdict inherited from chars, NOT re-verified on "
                         "tokens yet")
    ap.add_argument("--clip", type=float, default=0.0,
                    help="clip the global gradient norm to this (0 = off)")
    ap.add_argument("--seq-warmup", type=int, default=0,
                    help="first N global steps use --seq-warmup-win windows "
                         "(same tokens per step), then the full --win")
    ap.add_argument("--seq-warmup-win", type=int, default=256)
    ap.add_argument("--eval-wins", default="",
                    help="comma list of window sizes to score the ruler at "
                         "(default: just --win)")
    ap.add_argument("--seq-schedule", default="",
                    help="window:fraction list, e.g. 256:0,512:0.75,1024:0.77,"
                         "2048:0.8 (tokens per step stay constant)")
    ap.add_argument("--mix2", default="",
                    help="second token stream (.npy) mixed in late in training")
    ap.add_argument("--mix2-frac", type=float, default=0.1,
                    help="share of each batch drawn from --mix2 once active")
    ap.add_argument("--mix2-start", type=float, default=0.75,
                    help="fraction of total steps after which --mix2 is used")
    ap.add_argument("--sampler", choices=["random", "shuffle"],
                    default="random",
                    help="training windows: 'random' = B uniform starts per "
                         "step with replacement (old runs; an epoch covers "
                         "~63%% of positions); 'shuffle' = every "
                         "non-overlapping window once per pass, new order "
                         "and offset each pass (see ShuffledPasses)")
    ap.add_argument("--sampler-pass", type=int, default=0,
                    help="--sampler shuffle: the plain stream starts at "
                         "this pass (a later epoch's run from the main line "
                         "gives its epoch number, so it does not repeat "
                         "pass 0's order)")
    ap.add_argument("--win-group", type=int, default=1,
                    help="diagnostic: draw windows in groups of G consecutive "
                         "windows from one random span (same data variety "
                         "per step as a G-times-longer window)")
    ap.add_argument("--attn-impl", choices=["flex", "dense"], default="flex",
                    help="--doc-mask backend on CUDA (see ATTN_IMPL)")
    ap.add_argument("--parallel-block", action="store_true",
                    help="attention and MLP read the same normalized input, "
                         "outputs summed (GPT-J/PaLM layout)")
    ap.add_argument("--attn-gate", action="store_true",
                    help="sigmoid gate on each block's attention output "
                         "(Qiu et al. 2025)")
    ap.add_argument("--attn-gate-x2", action="store_true",
                    help="--attn-gate as 2*sigmoid (exactly 1 at the zero "
                         "init); with --init-from on a checkpoint without "
                         "gates, the gates are added and the model is "
                         "unchanged at step 0 (2026-10-11 screen)")
    ap.add_argument("--attn-gate-heads", action="store_true",
                    help="--attn-gate with ONE value per head per token "
                         "(Qiu et al.'s head-wise form: H x heads weights "
                         "per block instead of H x H); implies --attn-gate")
    # ---- 2026-10-12 screens (20k-step continuations of the
    # 4-epoch model). All but --doc-mask are function-preserving when added
    # on --init-from: head-A logits unchanged at step 0 (upgrade_state_dict)
    ap.add_argument("--grow-blocks", type=int, default=0, metavar="AT",
                    help="one NEW block inserted at index AT (after block "
                         "AT-1; 1 <= AT <= --blocks, --blocks stays the old "
                         "count). Its contribution is times a zero-init "
                         "scalar, so the loaded model is unchanged")
    ap.add_argument("--grow-ff", type=int, default=0, metavar="N",
                    help="MLP hidden width N in every block (sets --ff-mult "
                         "N/--hidden); on load, the new units' ff2 columns "
                         "start at 0")
    ap.add_argument("--moe-upcycle", type=int, default=0, metavar="E",
                    help="every block's MLP becomes E experts (copies of the "
                         "trained MLP on load) with top-1 routing")
    ap.add_argument("--moe-aux", type=float, default=0.01,
                    help="weight of the Switch load-balancing loss (mean "
                         "over blocks; 1.0 = balanced)")
    # ---- Phase D (2026-10-15): looped core + shared expert bank
    # (loop_model.py). The balance loss reuses --moe-aux.
    ap.add_argument("--arch", choices=("dense", "loop"), default="dense",
                    help="loop: prelude block, --rounds core rounds that "
                         "each pick --bank-k of --bank experts, coda block")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--bank", type=int, default=128,
                    help="experts PER BANK (--no-share: per round)")
    ap.add_argument("--bank-k", type=int, default=2)
    ap.add_argument("--bank-ff", type=int, default=1280,
                    help="each expert's MLP hidden width")
    ap.add_argument("--no-share", action="store_true",
                    help="each round its own core and bank: a standard MoE")
    ap.add_argument("--bank-cast-per-round", action="store_true",
                    help="old way, for the speed A/B only: cast the bank's "
                         "bf16 weights inside every round instead of once "
                         "per forward")
    ap.add_argument("--bank-fused-wgrad", action="store_true",
                    help="shared bank: the weight gradient of every round in "
                         "ONE grouped multiply per matrix (loop_model._Defer)"
                         " instead of one per round plus adds")
    ap.add_argument("--conv-abc", action="store_true",
                    help="residual 3-tap causal depthwise conv on every "
                         "block's A, B and C rows (Primer), zero init")
    ap.add_argument("--char-emb", action="store_true",
                    help="character-aware embeddings: E + gate * CharCNN("
                         "spelling) on both ends of the tied matrix, gate 0 "
                         "at start; spellings from the --data meta")
    ap.add_argument("--untie", action="store_true",
                    help="with --init-from on a TIED checkpoint: the output "
                         "matrix becomes a separate copy of the embedding "
                         "(unchanged at step 0, then free to drift apart)")
    ap.add_argument("--wd-fnorm", type=float, default=0.0,
                    help="decoupled weight decay on the trunk's final norm "
                         "(gain and bias; default 0 = its own no-decay group)")
    ap.add_argument("--z-loss", type=float, default=0.0,
                    help="PaLM z-loss: add z * logsumexp(logits)^2 per token "
                         "(Liger lse_square_scale on the fused path). "
                         "train/tok then INCLUDES it; val/char never does")
    ap.add_argument("--fresh-opt", action="store_true",
                    help="with --init-from: load the weights only; Adam "
                         "moments and EMA start fresh (screens that change "
                         "the parameter set compare like for like)")
    ap.add_argument("--hash-tables", default="",
                    help="hashed n-gram tables, e.g. '0,1@65536x128;0,2@"
                         "65536x64' (offsets back from the current token "
                         "@ rows x rank)")
    ap.add_argument("--value-embed", type=int, default=0,
                    help="rank of a shared token table added to every "
                         "block's C rows (0 = off)")
    ap.add_argument("--qk-embed", type=int, default=0,
                    help="rank of a shared token table added to every "
                         "block's A and B rows (0 = off)")
    ap.add_argument("--no-vres", action="store_true",
                    help="turn --vres back off (queue strings carry --vres)")
    ap.add_argument("--cautious-wd", action="store_true",
                    help="decay a matrix entry only where the Adam step "
                         "moves it toward zero too (Chen et al. 2025)")
    ap.add_argument("--stochastok", type=float, default=0.0,
                    help="training only: split each token into its two "
                         "BPE parents with this probability (StochasTok)")
    ap.add_argument("--stochastok-from", type=float, default=0.0,
                    help="turn --stochastok on only from this fraction of "
                         "the run (0.97 = the last 3%%). The split-text val "
                         "score is logged at every eval either way, so the "
                         "log has it before and after")
    ap.add_argument("--stochastok-input", action="store_true",
                    help="split only the INPUT: every target stays an "
                         "original token, and slots holding a non-final "
                         "piece get no loss, so the head is never trained "
                         "to output pieces (2026-10-09). Adds "
                         "a split-input val/char line at every eval")
    ap.add_argument("--stochastok-extra", type=float, default=0.0,
                    help="ADD round(FRAC * --steps) split-input steps "
                         "(--stochastok-input rule, implied), spread evenly "
                         "through the whole run. Plain steps see exactly the "
                         "windows of a run without this flag, in the same "
                         "order; the extra steps draw their own windows "
                         "from a sampler seeded by the global step. lr, "
                         "warmup, evals and .part resume count plain + "
                         "extra steps (2026-10-12, corpus6 run)")
    ap.add_argument("--mtp", type=int, default=0,
                    help="K chained extra heads predicting tokens t+2..t+K+1 "
                         "(DeepSeek-V3 MTP style, each fed the true earlier "
                         "token)")
    ap.add_argument("--mtp-ff", type=float, default=1.5,
                    help="MLP multiplier of the branch blocks (1.5 at 512 "
                         "wide = 52%% of a full ff-4 block, incl. P_k)")
    ap.add_argument("--mtp-weight", type=float, default=0.1,
                    help="loss weight of EACH extra head (head A has 1). "
                         "Only shared weights feel it: a branch's own "
                         "params see only its loss, and Adam is scale-free")
    ap.add_argument("--mlp-cap", type=float, default=0.0,
                    help="soft cap c on MLP hidden values: c*tanh(h/c) "
                         "(0 = off)")
    ap.add_argument("--final-norm", action="store_true",
                    help="LayerNorm on the last residual vector before the "
                         "head")
    ap.add_argument("--final-norm-gain", type=float, default=1.0,
                    help="initial gain of --final-norm when the checkpoint "
                         "being resumed has none: match the size the head "
                         "was trained on (mean |h| / sqrt(H))")
    ap.add_argument("--mlp-cap-blocks", default="",
                    help="comma list of block indices the cap applies to "
                         "(default: all blocks)")
    ap.add_argument("--qk-gain-max", type=float, default=0.0,
                    help="clamp every qk-norm gain entry to [-x, x] after "
                         "each step (0 = off)")
    ap.add_argument("--ema", type=float, default=0.0,
                    help="keep an EMA of the weights with this decay and "
                         "score it at every eval (0 = off)")
    ap.add_argument("--equal-clock", default="",
                    help="REF_STEPS@REF_MS: time steps 100-400 and set the "
                         "run length to REF_STEPS * REF_MS / measured ms, "
                         "decided before warmup ends")
    ap.add_argument("--doc-mask", action="store_true",
                    help="no attention, slot or canon-conv information "
                         "crosses a document separator (token 0)")
    ap.add_argument("--win", type=int, default=256,
                    help="window length in TOKENS (~760 chars at vocab 2048)")
    ap.add_argument("--qk-norm", action="store_true",
                    help="RMSNorm on q and k per head before RoPE (2*dq "
                         "params per block)")
    ap.add_argument("--vres", action="store_true",
                    help="value residual: blocks 1.. use 0.5*(own V + block-0 "
                         "V) (ResFormer; zero params)")
    ap.add_argument("--muon", action="store_true",
                    help="Muon for the block matrices (orthogonalised "
                         "update), Adam for embeddings/norms/scalars")
    ap.add_argument("--muon-lr", type=float, default=0.02,
                    help="Muon's step size. NOT comparable to --lr: after "
                         "orthogonalisation every direction has magnitude "
                         "~1, so the step no longer scales with gradient "
                         "size. Their 124M model uses 0.023")
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--init-emb", default="",
                    help="copy emb.weight from another checkpoint and then "
                         "train normally. Unlike --init-from this loads ONLY "
                         "the vocabulary matrix, so the architecture may "
                         "differ. Under --tie the head follows automatically. "
                         "Tests whether a converged concept table speeds "
                         "training up; NOT an equal-compute comparison, since "
                         "that table cost an earlier run to produce")
    ap.add_argument("--init-emb-scale", default="native",
                    help="how to scale the seeded table. 'native' copies it "
                         "as it is; 'match' rescales it so its mean row norm "
                         "equals the fresh init's; a float is an explicit "
                         "multiplier. 'native' is CONFOUNDED under --tie: a "
                         "converged table has ~25x the fresh row norm, so the "
                         "tied head starts producing large, confidently wrong "
                         "logits (step-0 loss 5.41 vs 2.23) and the run lands "
                         "in the early-instability band. Direction, not "
                         "magnitude, is what carries the concept structure")
    ap.add_argument("--muon-wd", type=float, default=None,
                    help="decoupled weight decay on the Muon-owned block "
                         "matrices. Defaults to --wd, so the Muon path "
                         "carries the adopted decay instead of silently "
                         "dropping it. Theirs is 1.2, ours is 0.1")
    ap.add_argument("--muon-fc1", action="store_true",
                    help="also give the input adapter fc1 to Muon "
                         "(their prescription puts input layers on Adam)")
    # ---- phase 2, per-group optimizer knobs (BACKLOG A3/A4, studied
    # 2026-08-28). Groups are built by adamw_param_groups; with every
    # default the update is identical to the old plain Adam, so old rulers
    # stay comparable without a re-run.
    ap.add_argument("--wd", type=float, default=0.0,
                    help="decoupled weight decay (AdamW) on the BLOCK "
                         "matrices only (the Muon-era partition). For "
                         "weights renormalised downstream (q,k under "
                         "--qk-norm) this is an effective-lr knob rather "
                         "than a regulariser")
    ap.add_argument("--wd-embed", type=float, default=0.0,
                    help="weight decay on the vocab matrix. CAUTION under "
                         "--tie: the same matrix is the head, so decay "
                         "shrinks every logit (a confidence knob); that is "
                         "why it is separate from --wd")
    ap.add_argument("--betas", type=float, nargs=2, default=(0.9, 0.999),
                    metavar=("B1", "B2"),
                    help="Adam betas for every group without its own pair; "
                         "1/(1-b) is roughly the steps of memory")
    ap.add_argument("--betas-embed", type=float, nargs=2, default=None,
                    metavar=("B1", "B2"),
                    help="betas for the vocab matrix (their lm_head runs "
                         "0.5 0.95; ours is TIED, so this also drives the "
                         "input embedding)")
    ap.add_argument("--betas-scalar", type=float, nargs=2, default=None,
                    metavar=("B1", "B2"),
                    help="betas for norms/gains/biases/scalars "
                         "(theirs: 0.9 0.99)")
    # ---- phase 1, ideas from modded-nanogpt (see BACKLOG_NANOGPT.md) ----
    ap.add_argument("--init-scale", type=float, default=0.0,
                    help="std for the value rows and ff2 instead of the "
                         "zero-init identity block (their record 64)")
    ap.add_argument("--relu2", action="store_true",
                    help="relu(z)^2 MLP instead of relu; 2 matrices, so "
                         "--ff-mult 4.5 is parameter-matched to swiglu 3")
    ap.add_argument("--drop-attn", type=int, default=-1,
                    help="block index whose ATTENTION is removed (their "
                         "records 17/35 dropped the first one)")
    ap.add_argument("--drop-mlp", type=int, default=-1,
                    help="block index whose MLP is removed (their record 30)")
    ap.add_argument("--embed-skip", action="store_true",
                    help="gated skip from the embedded input into every "
                         "block's output, one zero-init scalar per block")
    ap.add_argument("--canon-k", type=int, default=3,
                    help="canon conv kernel size (taps per channel); 3 is "
                         "the measured winner from the corpus2 era")
    ap.add_argument("--fuse-ff", action="store_true",
                    help="store SwiGLU's up and gate matrices as ONE Linear "
                         "(rows [0:ff]=up, [ff:2ff]=gate), the Wqkv trick "
                         "applied to the MLP. Math-identical; speed probe. "
                         "Renames checkpoint tensors (ff1/ffg -> ff12)")
    ap.add_argument("--liger-ce", action="store_true",
                    help="Liger fused linear cross-entropy: the head matmul "
                         "and the loss run as one kernel, gradients derived "
                         "analytically per chunk (no recompute, unlike "
                         "--chunk-ce). Needs the liger-kernel package")
    ap.add_argument("--fp8-head", action="store_true",
                    help="run the output head in fp8 via torchao "
                         "(tensorwise scaling). Blackwell/Hopper only")
    ap.add_argument("--fp8-mlp", action="store_true",
                    help="run the SwiGLU MLP matmuls in fp8 via torchao "
                         "(BACKLOG C1). Blackwell/Hopper only; pairs with "
                         "--fuse-ff, whose one wide matrix is the better "
                         "fp8 shape. Master weights stay fp32, the products "
                         "accumulate in fp32; only the factors are 8-bit")
    ap.add_argument("--fp8-recipe", default="rowwise",
                    help="fp8 scaling recipe: rowwise (one scale factor per "
                         "output channel, robust to a single loud channel) "
                         "or tensorwise (one scale for the whole tensor, "
                         "cheaper but blunter)")
    ap.add_argument("--pad-vocab", type=int, default=0,
                    help="pad the vocabulary up to a multiple of N so the "
                         "head matmul tiles evenly (speed probe; the padded "
                         "rows are never targets)")
    ap.add_argument("--compile-mode", default="",
                    help="torch.compile mode: max-autotune (tile search) or "
                         "reduce-overhead (CUDA graphs). Empty = default")
    ap.add_argument("--no-prologue-fusion", action="store_true",
                    help="inductor: do not fuse producers (the bank's bf16 "
                         "cast + transpose) into matmul templates' loads; "
                         "on sm_120 the fused grouped-matmul template fails "
                         "with 'Tensor descriptor last dim must be 1' "
                         "(2026-10-16)")
    ap.add_argument("--bank-cast-eager", action="store_true",
                    help="loop arch: make the bank's bf16 weight copies "
                         "outside torch.compile (loop_model.CAST_EAGER), so "
                         "the grouped-matmul template gets fixed layouts")
    ap.add_argument("--chunk-ce", type=int, default=0,
                    help="split the output head + loss into N slices so the "
                         "full logits tensor is never materialised "
                         "(0 = off). Same loss, less memory and traffic")
    ap.add_argument("--ff-profile", default="",
                    help="per-block MLP multipliers, e.g. 2,3,4,5,5,4,3,2 "
                         "(overrides --ff-mult; stream width unchanged)")
    ap.add_argument("--vres-learn", action="store_true",
                    help="learned per-block value-shortcut mix "
                         "(sigmoid-scalar, init = the fixed 0.5)")
    ap.add_argument("--sandwich", action="store_true",
                    help="extra norm after each sublayer (Gemma-2 style)")
    ap.add_argument("--half-gate", action="store_true",
                    help="join the stack's two halves swiglu-style: "
                         "hA + silu(G hA) * (hB - hA), G zero-init")
    ap.add_argument("--softcap", type=float, default=0.0,
                    help="tanh soft-cap on the output logits (Gemma-2 uses "
                         "30); 0 = off")
    ap.add_argument("--rmsnorm", action="store_true",
                    help="RMSNorm instead of LayerNorm inside the blocks "
                         "(param-neutral era screen)")
    ap.add_argument("--sched", choices=["cosine", "wsd"], default="cosine",
                    help="lr schedule after warmup: cosine to 0, or wsd = "
                         "flat at --lr then linear decay to 0 over the last "
                         "--decay-frac of the run (warmup-stable-decay)")
    ap.add_argument("--decay-frac", type=float, default=0.2,
                    help="wsd only: fraction of total steps spent decaying")
    ap.add_argument("--warmup", type=int, default=500,
                    help="linear lr ramp before the cosine, on the GLOBAL "
                         "step (chunked resume does not restart it unless "
                         "optimiser state was lost)")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--start-step", type=int, default=0,
                    help="resume: global step this chunk begins at")
    ap.add_argument("--total-steps", type=int, default=0,
                    help="resume: cosine denominator (default --steps)")
    ap.add_argument("--init-from", default="",
                    help="resume from the previous chunk's checkpoint; copies "
                         "matching tensors and Adam's m/v state")
    ap.add_argument("--batch-windows", type=int, default=32,
                    help="windows per step; x win = 8192 predictions")
    ap.add_argument("--lr", type=float, default=0.005,
                    help="starting point from the char depth-8 result; "
                         "re-screen on this architecture")
    ap.add_argument("--ruler10", default="auto",
                    help="ruler10.npz for the ten-domain scoreboard: 'auto' "
                         "looks next to --data, then next to this script; "
                         "'off' disables")
    ap.add_argument("--eval-every", type=int, default=0,
                    help="evaluate every N steps (0 = 4 times per run)")
    ap.add_argument("--eval-chars", type=int, default=500_000,
                    help="evaluate on the val prefix covering this many "
                         "CHARACTERS (converted to tokens via the meta), so "
                         "the scored text matches the char-level instrument")
    ap.add_argument("--log-gnorm", action="store_true")
    ap.add_argument("--save-every", type=int, default=0,
                    help="write a resumable checkpoint to <out>.part every N "
                         "steps (atomic tmp+rename). Insurance for "
                         "interruptible/spot machines: an interruption costs "
                         "at most N steps")
    ap.add_argument("--auto-resume", action="store_true",
                    help="if <out>.part exists, continue from it: same "
                         "command line resumes after an interruption, on "
                         "the same window stream as an uninterrupted run "
                         "(the random sampler's RNG is fast-forwarded, "
                         "--sampler shuffle jumps straight there). The "
                         ".part file is deleted on successful completion")
    ap.add_argument("--amp", action="store_true",
                    help="train matmuls in float16 with a gradient scaler")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the training forward (CUDA; fp32 "
                         "verified grad-identical on A100, ~1.2x; combine "
                         "with --bf16 for ~1.7x once quality-verified)")
    ap.add_argument("--bf16", action="store_true",
                    help="bfloat16 for the BLOCKS only; the lm-head and the "
                         "loss stay fp32 (whole-forward bf16 REJECTED "
                         "2026-08-24: +0.38 nats/char at 10k). No gradient "
                         "scaler needed; only pays under --compile")
    ap.add_argument("--data", default="merged5_data/tok2048")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "mps", "cuda", "cpu", "xla"],
                    help="xla = TPU via torch_xla (Kaggle TPU VM). No "
                         "--liger-ce (Triton) and no --compile (the XLA "
                         "compiler does that job) on this path")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--attn-backend", choices=["auto", "cudnn"],
                    default="auto",
                    help="cudnn: turn off the memory-efficient SDPA kernel so "
                         "PyTorch picks cuDNN (flash cannot run our 32/128 "
                         "row widths; the efficient kernel's backward took "
                         "24 ms of a 125 ms step, 2026-10-09)")
    ap.add_argument("--canon-taps", action="store_true",
                    help="canon conv as fused shifted multiply-adds (same "
                         "math, no generic depthwise conv kernels)")
    ap.add_argument("--liger-accum-fp32", action="store_true",
                    help="Liger sums the output matrix's gradient over its "
                         "chunks in fp32 (default: in the weight's dtype, "
                         "bf16 here, ~3 significant digits)")
    ap.add_argument("--mtp-one-call", action="store_true",
                    help="heads B..D go through ONE fused-loss call (rows "
                         "concatenated, x K weight): the same loss, and "
                         "Liger's chunks grow with the row count, so the "
                         "32k x 512 output matrix is re-read fewer times")
    ap.add_argument("--mtp-pos-frac", type=float, default=1.0,
                    help="heads B..D are scored on this random fraction of "
                         "their positions each step (fresh draw per step "
                         "and head; head A keeps all). The branch blocks "
                         "still run on every position; only the output "
                         "matmul + loss rows shrink")
    ap.add_argument("--async-save", action="store_true",
                    help="mid-run .part checkpoints: copy to CPU, write from "
                         "a background thread (training does not wait on "
                         "the disk)")
    ap.add_argument("--profile", type=int, default=0,
                    help="profile 10 training steps starting at this step "
                         "(after compile and warm-up) and print the kernel "
                         "time grouped by kind, plus environment checks")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    # --relu2 REPLACES the gated MLP, so it also drops the gate matrix;
    # queues inherit --swiglu from the shared base command
    args.swiglu = args.swiglu and not args.relu2
    if args.attn_gate_x2 or args.attn_gate_heads:
        args.attn_gate = True
    if args.untie:
        # build TIED (the checkpoint's shape), untie right after loading
        assert args.tie and args.init_from, "--untie needs --tie --init-from"
    assert not (args.z_loss and args.chunk_ce), \
        "--z-loss is wired into the plain and Liger losses, not --chunk-ce"
    if args.stochastok_extra:
        args.stochastok_input = True
        # the extra steps are the ONLY split steps, and the step layout is
        # fixed by the run length at launch
        assert (args.stochastok and not args.stochastok_from
                and not args.equal_clock and 0 < args.stochastok_extra <= 1), \
            "--stochastok-extra needs --stochastok P, no --stochastok-from, " \
            "no --equal-clock, and a fraction in (0, 1]"
    # the passes are cut at ONE window length and B windows per step; the
    # --seq-* schedules change both mid-run, --win-group is a diagnostic
    assert args.sampler == "random" or not (
        args.seq_schedule or args.seq_warmup or args.win_group > 1), \
        "--sampler shuffle needs a fixed window: no --seq-*, no --win-group"
    assert args.sampler == "shuffle" or not args.sampler_pass, \
        "--sampler-pass needs --sampler shuffle"
    global CANON_TAPS, ATTN_CUDNN, MOE_GROUPED
    CANON_TAPS = args.canon_taps
    ATTN_CUDNN = args.attn_backend == "cudnn" and torch.cuda.is_available()
    if args.tie:
        args.emb = args.hidden
    E, H, T = args.emb, args.hidden, args.win
    if args.grow_ff:
        # the widened MLP is just a wider --ff-mult; the checkpoint stores
        # the new multiplier, so test_token_model rebuilds it as is
        args.ff_mult = args.grow_ff / H
        assert int(args.ff_mult * H) == args.grow_ff and not (
            args.ff_profile or args.fuse_ff), \
            "--grow-ff: N must survive N/H*H, no --ff-profile / --fuse-ff"
    # --grow-blocks: --blocks stays the OLD count (the queue's base string),
    # the model has one more
    n_blocks = args.blocks + (1 if args.grow_blocks else 0)
    assert not (args.moe_upcycle and (args.muon or args.fp8_mlp)), \
        "--moe-upcycle: AdamW and no fp8 MLP (expert matrices)"
    loop_arch = args.arch == "loop"
    moe_on = bool(args.moe_upcycle) or loop_arch
    assert not (loop_arch and (args.muon or args.fp8_mlp or args.moe_upcycle
                               or args.mtp or args.init_from
                               or args.grow_blocks or args.grow_ff)), \
        "--arch loop: from scratch, AdamW, no fp8 MLP / MoE / --mtp / growth"
    assert not (args.char_emb and (args.fp8_head or args.untie
                                   or not args.tie)), \
        "--char-emb needs the tied matrix, no --fp8-head / --untie"

    if args.device == "auto":
        dev = ("cuda" if torch.cuda.is_available()
               else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = args.device
    xm = None
    if dev == "xla":
        # importing torch_xla registers the "xla" device string with torch,
        # so every .to(dev) / device=dev below works unchanged. Each step's
        # lazily-built graph is executed by an explicit mark_step; XLA
        # compiles the first step (slow once) and replays it after, which
        # is why the steady timer starting at step 100 stays honest here.
        assert not args.liger_ce, "--liger-ce is Triton/CUDA, not TPU"
        assert not args.compile, "--compile is inductor; XLA compiles anyway"
        import torch_xla.core.xla_model as xm
    # xm.save moves xla tensors to host before writing; torch.save elsewhere
    save_fn = xm.save if xm is not None else torch.save
    torch.manual_seed(args.seed)
    if args.no_vres:
        args.vres = False
    global ATTN_IMPL
    ATTN_IMPL = args.attn_impl
    meta = json.load(open(f"{args.data}_meta.json"))
    itos = meta["itos"]
    train = np.load(f"{args.data}_train.npy", mmap_mode="r")
    val = np.load(f"{args.data}_val.npy")
    V = len(itos)
    if args.pad_vocab:
        # extra rows are never targets and never appear in the data; they only
        # change the head matmul's shape, which is the point of the probe
        V = -(-V // args.pad_vocab) * args.pad_vocab
        itos = list(itos) + [""] * (V - len(itos))
    assert V <= 32767, "int16 id storage caps the vocab"
    tok_lens = np.array([len(s) for s in itos], dtype=np.int32)
    n_chars, spell = (spelling_table(itos) if args.char_emb else (0, None))
    st_left = st_right = None
    if args.stochastok:
        assert "merges" in meta, "--stochastok needs the tokenizer's merges"
        # --chunk-ce divides by every row, so -100 rows would dilute it
        assert not (args.stochastok_input and args.chunk_ce), \
            "--stochastok-input needs a loss path that skips -100 targets"
        lt = torch.full((V,), -1, dtype=torch.long)
        rt = torch.full((V,), -1, dtype=torch.long)
        for (a, b), nid in meta["merges"]:
            lt[nid], rt[nid] = a, b
        st_left, st_right = lt.to(dev), rt.to(dev)

    xtag = (("_amp" if args.amp else "")
            + ("_tie" if args.tie else "")
            + ("_cc" if args.canon_conv else "")
            + ("_lg" if args.loop_gate else "")
            + ("_rms" if args.rmsnorm else "")
            + ("_qkn" if args.qk_norm else "")
            + ("_vres" if args.vres else "")
            + (f"_sc{args.softcap:g}" if args.softcap else "")
            + (f"_ffp{args.ff_profile.replace(',', '')}" if args.ff_profile
               else "")
            + ("_vl" if args.vres_learn else "")
            + ("_sw" if args.sandwich else "")
            + ("_hg" if args.half_gate else "")
            + ("_wsd" if args.sched == "wsd" else "")
            + (f"_nh{args.nope_heads}" if args.nope_heads else "")
            + ("_sg" if args.swiglu else "")
            + (f"_ff{args.ff_mult}" if args.ff_mult != 2 else "")
            + (f"_k{args.slots}" if args.slots != 8 else "")
            + (f"_w{T}" if T != 256 else ""))
    out = Path(args.out or f"models/tok{V}_e{E}_h{H}_b{args.blocks}"
                           f"x{args.block_heads}{xtag}.pt")
    out.parent.mkdir(exist_ok=True)
    part = Path(str(out) + ".part")
    plain_total, resumed, sampler_fp = 0, False, None
    if args.auto_resume and part.exists():
        pck = torch.load(part, weights_only=True, map_location="cpu")
        gdone = pck["gstep"]
        # an --equal-clock run decided its length mid-run; keep that length
        total = pck.get("run_total") or args.total_steps or args.steps
        # --stochastok-extra: run_total counts plain + extra steps; the
        # plain count fixes the step layout, so it comes from the run too
        assert pck.get("stochastok_extra", 0.0) == args.stochastok_extra, \
            "--stochastok-extra must match the run being resumed"
        assert (pck.get("sampler", "random"), pck.get("sampler_pass", 0)) \
            == (args.sampler, args.sampler_pass), \
            "--sampler / --sampler-pass must match the run being resumed"
        sampler_fp = pck.get("sampler_fp")
        plain_total, resumed = pck.get("plain_total", 0), True
        args.equal_clock = ""
        # a resume continues the arm's OWN state: its Adam moments and EMA,
        # and (an --untie arm) its already-untied output matrix
        args.fresh_opt = False
        if args.untie and pck.get("tie") is False:
            args.tie = args.untie = False
        del pck
        args.init_from = str(part)
        args.start_step, args.total_steps = gdone, total
        args.steps = max(0, total - gdone)
        print(f"auto-resume from {part}: global step {gdone}, "
              f"{args.steps} steps remain")
    # --stochastok-extra FRAC: the run is P plain steps (--steps) plus
    # E = round(FRAC * P) split-input steps spread through it (see
    # extras_before). From here on every step count (--steps, the lr
    # schedule and warmup, eval cadence, .part gstep / run_total) is in
    # GLOBAL steps, P + E; only the plain window draw counts plain steps.
    n_extra = 0
    if args.stochastok_extra:
        if not resumed:
            assert not (args.start_step or args.total_steps), \
                "--stochastok-extra chunks via --auto-resume, not --start-step"
            plain_total = args.steps
            args.steps = plain_total + round(args.stochastok_extra
                                             * plain_total)
        n_extra = (args.total_steps or args.steps) - plain_total
        assert n_extra == round(args.stochastok_extra * plain_total)
        print(f"stochastok-extra: {plain_total:,} plain + {n_extra:,} "
              f"split-input steps = {plain_total + n_extra:,} global steps "
              f"(one every ~{(plain_total + n_extra) / max(1, n_extra):.1f})",
              flush=True)

    ffp = ([int(x) for x in args.ff_profile.split(",")]
           if args.ff_profile else None)
    MODEL = TokenModel
    if loop_arch:
        from loop_model import builder
        # the trainer runs as __main__, so loop_model's "from
        # build_token_model import ..." loaded a SECOND copy of this file,
        # and every LoopModel block reads THAT copy's flags, which main()
        # never set. 2026-10-15 profile: every loop run so far used the
        # memory-efficient attention instead of cuDNN (22.4 vs 8.0 ms/step
        # for the same 8 attention layers) and the generic depthwise conv
        # instead of --canon-taps. Same math, so their numbers stand; only
        # their speed was wrong.
        import build_token_model as _copy
        if _copy is not sys.modules[__name__]:
            for k in ("CANON_TAPS", "ATTN_CUDNN", "ATTN_IMPL"):
                setattr(_copy, k, globals()[k])
            print(f"loop flags copied to the imported trainer module: "
                  f"cudnn attention {_copy.ATTN_CUDNN}, canon taps "
                  f"{_copy.CANON_TAPS}, attention impl {_copy.ATTN_IMPL}",
                  flush=True)
        MODEL = builder(args.rounds, args.bank, args.bank_k, args.bank_ff,
                        not args.no_share)
    model = MODEL(V, E, H, T, args.slots, n_blocks, args.block_heads,
                       args.dq, args.ff_mult, args.swiglu, args.nope_heads,
                       args.canon_conv, args.loop_gate, args.tie,
                       args.rmsnorm, args.qk_norm, args.vres,
                       args.softcap, ffp, args.vres_learn, args.sandwich,
                       args.half_gate, args.init_scale, args.relu2,
                       args.drop_attn, args.drop_mlp, args.embed_skip,
                       fuse_ff=args.fuse_ff, canon_k=args.canon_k,
                       doc_mask=args.doc_mask,
                       parallel=args.parallel_block, attn_gate=args.attn_gate,
                       hash_tables=args.hash_tables,
                       value_embed=args.value_embed,
                       qk_embed=args.qk_embed, mlp_cap=args.mlp_cap,
                       mlp_cap_blocks=([int(i) for i in
                                        args.mlp_cap_blocks.split(",")]
                                       if args.mlp_cap_blocks else None),
                       final_norm=args.final_norm, mtp=args.mtp,
                       mtp_ff=args.mtp_ff,
                       attn_gate_x2=args.attn_gate_x2,
                       attn_gate_heads=args.attn_gate_heads,
                       grow_at=args.grow_blocks, moe=args.moe_upcycle,
                       conv_abc=args.conv_abc, char_emb=n_chars).to(dev)
    if args.char_emb:
        # the spellings come from THIS run's tokenizer; a resumed or
        # upgraded checkpoint carries the same table (asserted on load)
        model.spell.copy_(spell)
    if args.tie and model.fc2.weight is not model.emb.weight:
        # .to(xla_device) can copy each parameter separately and so BREAK
        # the tie, which the TPU probe caught: the model built at
        # 51,336,640 parameters instead of 37,000,640, a silently different
        # (and over-cap) experiment. No-op on cuda/mps/cpu, where the tie
        # survives the move.
        model.fc2.weight = model.emb.weight
        print("re-tied fc2 to emb after device move", flush=True)
    if args.init_emb:
        # copy_ AFTER construction on purpose: building the model is what
        # consumes the CPU RNG, so overwriting a tensor afterwards leaves
        # the window-draw stream untouched. This arm therefore sees the
        # EXACT same data order as a normal run at the same seed, and the
        # embedding is the only difference.
        src = torch.load(args.init_emb, weights_only=True,
                         map_location="cpu")["model"]["emb.weight"]
        if src.shape != model.emb.weight.shape:
            raise SystemExit(f"--init-emb shape {tuple(src.shape)} != "
                             f"{tuple(model.emb.weight.shape)}")
        # Scale is measured against THIS run's fresh init rather than
        # hardcoded, so it stays correct if width or the init scheme moves.
        fresh_rn = mean_row_norm(model.emb.weight)
        src_rn = mean_row_norm(src)
        scale = emb_seed_scale(src_rn, fresh_rn, args.init_emb_scale)
        with torch.no_grad():
            model.emb.weight.copy_(
                (src.float() * scale).to(model.emb.weight.dtype))
        tied = model.fc2.weight is model.emb.weight
        print(f"emb initialised from {args.init_emb} "
              f"({src.shape[0]:,} x {src.shape[1]}), head tied: {tied}, "
              f"row norm {src_rn:.4f} x {scale:.4f} = {src_rn * scale:.4f} "
              f"(fresh init {fresh_rn:.4f})", flush=True)
    model.fp32_head = args.bf16 and not args.fp8_head
    # both fused-loss paths take h out of forward() and do the head themselves
    model.return_h = bool(args.chunk_ce or args.liger_ce)
    if args.liger_ce:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        # softcap: model.head() applies --softcap, but the fused path never
        # calls head(), so before 2026-10-11 the cap was silently skipped in
        # training under --liger-ce. z-loss rides the same kernel.
        model._liger = LigerFusedLinearCrossEntropyLoss(
            **({"accum_dtype": torch.float32} if args.liger_accum_fp32
               else {}),
            **({"softcap": args.softcap} if args.softcap else {}),
            **({"lse_square_scale": args.z_loss} if args.z_loss else {}))
    if args.fp8_head:
        # tensorwise-scaled fp8 on the output projection only: it is 57% of
        # the forward FLOPs at this size. Blackwell/Hopper tensor cores run
        # fp8 matmuls several times faster than bf16.
        from torchao.float8 import convert_to_float8_training
        convert_to_float8_training(
            model, module_filter_fn=lambda m, name: name == "fc2")
        print("fp8 head enabled:", type(model.fc2).__name__)
    if args.fp8_mlp:
        # BACKLOG C1. The MLP holds 59% of the parameters and about half the
        # matmul work, and every one of its dimensions is a multiple of 16,
        # which is what the fp8 tensor cores require. Only the two factors
        # of each matmul are cast to 8 bits; the products are summed in fp32
        # and the master weights stay fp32, so the optimizer's small updates
        # are never rounded away. The head is deliberately NOT included: it
        # is tied to the embedding table, whose rows differ in norm by
        # orders of magnitude between frequent and rare tokens.
        from torchao.float8 import convert_to_float8_training
        cfg = None
        try:
            from torchao.float8 import Float8LinearConfig
            cfg = Float8LinearConfig.from_recipe_name(args.fp8_recipe)
        except Exception as e:          # older torchao: tensorwise default
            print(f"fp8 recipe {args.fp8_recipe!r} unavailable ({e}); "
                  "falling back to the torchao default", flush=True)
        kw = {"config": cfg} if cfg is not None else {}
        convert_to_float8_training(
            model, **kw,
            module_filter_fn=lambda m, n: n.split(".")[-1] in FP8_MLP_LAYERS)
        conv = [n for n, m in model.named_modules()
                if type(m).__name__ == "Float8Linear"]
        print(f"fp8 mlp enabled ({args.fp8_recipe}): {len(conv)} layers, "
              f"e.g. {conv[:2]}", flush=True)
    _optstate = None
    ema = EMA(model, args.ema) if args.ema else None
    if args.init_from:
        ck = torch.load(args.init_from, weights_only=True, map_location="cpu")
        drop_mtp = ([k for k in ck["model"] if k.startswith("mtp.")]
                    if not args.mtp else [])
        if drop_mtp:
            # --mtp 0 on a checkpoint WITH branches (the corpus6 run from the
            # 4-epoch model, head A only): the branches stay behind and the
            # rest loads below exactly as it would without them. A new
            # training phase, like add_mtp: fresh Adam moments (the matrix
            # and scalar groups shrink) and a fresh EMA, both started below.
            n_drop = sum(ck["model"][k].numel() for k in drop_mtp)
            ck["model"] = {k: v for k, v in ck["model"].items()
                           if not k.startswith("mtp.")}
            print(f"chained heads dropped on load (--mtp 0): {len(drop_mtp)} "
                  f"branch tensors, {n_drop:,} params; optimizer state and "
                  "EMA start fresh", flush=True)
        add_fnorm = args.final_norm and "fnorm.weight" not in ck["model"]
        add_mtp = args.mtp and not any(k.startswith("mtp.")
                                       for k in ck["model"])
        add_gate = args.attn_gate and not any(".gate." in k
                                              for k in ck["model"])
        # 2026-10-12 screens: --grow-blocks / --grow-ff / --moe-upcycle
        # rewrite the trained tensors into the new layout; --conv-abc /
        # --char-emb tensors are simply absent (see upgrade_state_dict)
        ck["model"], grew = upgrade_state_dict(ck["model"], model,
                                               args.grow_blocks)
        if add_mtp:
            # --mtp on a checkpoint without branches (the corpus5
            # continuation of the long model): trunk loads, the branches
            # start as described in TokenModel, each branch norm a copy of
            # the trunk's. A NEW training phase: fresh Adam moments (the
            # group sizes changed) and a fresh EMA, both started below.
            assert not add_fnorm, "add --final-norm and --mtp in two steps"
            missing, unexpected = model.load_state_dict(ck["model"],
                                                        strict=False)
            assert all(k.startswith("mtp.") for k in missing) \
                and not unexpected, (missing, unexpected)
            if hasattr(model, "fnorm"):
                with torch.no_grad():
                    for b in model.mtp:
                        b.fnorm.load_state_dict(model.fnorm.state_dict())
            print(f"{args.mtp} chained heads added on load "
                  f"({sum(p.numel() for p in model.mtp.parameters()):,} "
                  "params); optimizer state and EMA start fresh", flush=True)
        elif add_fnorm:
            # resuming a run that had no final norm: load everything else,
            # start the norm at the gain that keeps the head's input size
            missing, unexpected = model.load_state_dict(ck["model"],
                                                        strict=False)
            assert set(missing) == {"fnorm.weight", "fnorm.bias"} \
                and not unexpected, (missing, unexpected)
            with torch.no_grad():
                model.fnorm.weight.fill_(args.final_norm_gain)
            print(f"final norm added on resume, gain "
                  f"{args.final_norm_gain}", flush=True)
        elif add_gate:
            # --attn-gate on a checkpoint without gates: zero-init gates;
            # with --attn-gate-x2 they are exactly 1, the model unchanged
            missing, unexpected = model.load_state_dict(ck["model"],
                                                        strict=False)
            assert all(".gate." in k for k in missing) and missing \
                and not unexpected, (missing, unexpected)
            print(f"attention gates added on load ({len(missing)} tensors, "
                  f"{'2*sigmoid = 1 at start' if args.attn_gate_x2 else 'sigmoid = 0.5 at start: outputs HALVED'})",
                  flush=True)
        elif grew or any(added_on_load(k, args.grow_blocks)
                         for k in model.state_dict()
                         if k not in ck["model"]):
            missing, unexpected = model.load_state_dict(ck["model"],
                                                        strict=False)
            assert all(added_on_load(k, args.grow_blocks) for k in missing) \
                and not unexpected, (missing, unexpected)
            if missing:
                grew = grew + [f"{len(missing)} new tensors at their "
                               "identity init ({:,} values)".format(sum(
                                   model.state_dict()[k].numel()
                                   for k in missing))]
            print("upgraded on load: " + "; ".join(grew), flush=True)
        else:
            model.load_state_dict(ck["model"])
        if args.char_emb:
            assert torch.equal(model.spell.cpu(), spell), \
                "--char-emb: the checkpoint's spellings are not this tokenizer's"
        if args.untie:
            # the output matrix becomes its own copy of the embedding, plus a
            # zero bias (the untied layout), so the model is unchanged at
            # step 0 and saves as a standard untied checkpoint
            assert model.fc2.weight is model.emb.weight
            model.fc2.weight = nn.Parameter(model.emb.weight.detach().clone())
            model.fc2.bias = nn.Parameter(torch.zeros(
                model.fc2.out_features, device=model.emb.weight.device))
            args.tie = False
            print("untied: output matrix = copy of the embedding + zero bias "
                  f"(+{model.fc2.weight.numel() + model.fc2.bias.numel():,} "
                  "params)", flush=True)
        fresh = (add_mtp or bool(drop_mtp) or add_gate or args.untie
                 or bool(grew) or args.fresh_opt)
        _optstate = None if fresh else ck.get("opt")
        if fresh and not (add_mtp or drop_mtp):
            print("optimizer state and EMA start fresh"
                  + (" (--fresh-opt)" if args.fresh_opt else
                     " (parameter set changed)"), flush=True)
        if ema is not None:
            if "ema" in ck and not fresh:
                ema.load_state_dict(ck["ema"])
                print(f"ema resumed ({ema.n} updates)", flush=True)
            else:
                ema = EMA(model, args.ema)       # start from the loaded weights
    n_par = sum(p.numel() for p in model.parameters())
    print(f"corpus {args.data}: {len(train):,} tokens, vocab {V}   E {E}, "
          f"H {H}, {n_blocks} blocks x {args.block_heads} heads, win {T}, "
          f"slots {args.slots}: {n_par:,} parameters")
    if loop_arch:
        print(f"arch loop: prelude + {args.rounds} rounds "
              f"({'ONE shared core + bank' if not args.no_share else 'own core + bank each'}"
              f", top-{args.bank_k} of {args.bank} experts, MLP {args.bank_ff}) "
              "+ coda (the block count above does not apply)", flush=True)
    if loop_arch:
        import loop_model
        ok, msg = (moe_grouped_probe(dev, H, args.bank_ff, args.bank)
                   if dev == "cuda" and args.bf16 else (False, "not CUDA bf16"))
        loop_model.GROUPED = ok
        loop_model.CAST_ONCE = not args.bank_cast_per_round
        loop_model.FUSED_WGRAD = args.bank_fused_wgrad
        loop_model.CAST_EAGER = args.bank_cast_eager
        print(f"bank dispatch: {'grouped_mm' if ok else 'split'} ({msg}); "
              f"bf16 bank weights cast "
              f"{'once per forward' if loop_model.CAST_ONCE else 'every round'}"
              + ("; weight gradient of all rounds fused"
                 if loop_model.FUSED_WGRAD and not args.no_share else "")
              + ("; cast outside the compiled graph"
                 if loop_model.CAST_EAGER else ""),
              flush=True)
        if ok:
            # grouped vs split, on this model with every zero-init tensor
            # given small random values (else both return exactly 0).
            # (1) ONE bank, same input, so the same picks: the expert math
            # must agree to bf16 precision. (2) the whole model: round 1
            # picks must be identical (nothing differs before the first
            # bank); later rounds drift, because bf16 rounding differs
            # between the paths and near-tied scores then pick another
            # expert (CPU: 96.9% identical by round 6, 2026-10-15), so the
            # whole-model logit gap is reported, not asserted.
            import copy
            mc = copy.deepcopy(model)
            with torch.no_grad():
                for q in mc.parameters():
                    if q.abs().sum() == 0:
                        q.normal_(0, 0.02)
            mc.eval()
            u = torch.randn(4096, H, device=dev)
            ys, outs, picks = [], [], []
            for g in (True, False):
                loop_model.GROUPED = g
                with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
                    ys.append(mc.banks[0](u)[0].float())
            d1 = (ys[0] - ys[1]).abs().max().item()
            sc1 = ys[1].abs().max().item()
            xc = torch.randint(0, V, (2, min(T, 256)), device=dev)
            mc.record = True
            for g in (True, False):
                loop_model.GROUPED = g
                with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
                    outs.append(mc(xc).float())
                picks.append([q.sort(-1).values for q in mc.round_picks])
            loop_model.GROUPED = True
            agree = [(a == b).all(-1).float().mean().item()
                     for a, b in zip(*picks)]
            gap = (outs[0] - outs[1]).abs()
            print(f"bank dispatch check: one bank, same picks: max |diff| "
                  f"{d1:.2e} (max |y| {sc1:.3f}); whole model: identical "
                  "picks by round " + " ".join(f"{v:.1%}" for v in agree)
                  + f", logit gap mean {gap.mean().item():.4f} max "
                  f"{gap.max().item():.3f}", flush=True)
            assert d1 <= 0.03 * max(sc1, 1e-6), "grouped and split disagree"
            assert agree[0] == 1.0, "round 1 picks differ between paths"
            del mc
    if args.moe_upcycle:
        # grouped kernel only where it demonstrably runs our shapes in bf16
        # (it is used under bf16 autocast only); otherwise the split path
        ok, msg = (moe_grouped_probe(dev, H, int(args.ff_mult * H),
                                     args.moe_upcycle)
                   if dev == "cuda" and args.bf16 else (False, "not CUDA bf16"))
        MOE_GROUPED = ok
        print(f"moe dispatch: {'grouped_mm' if ok else 'split (host sync per block)'}"
              f" ({msg})", flush=True)
        if not ok and args.compile:
            # the split path breaks the graph once per MoE block, and each
            # resumed frame compiles once per block (8 of them at 8 blocks:
            # exactly Dynamo's default limit of 8, measured on CPU)
            import torch._dynamo.config as dc
            dc.recompile_limit = max(dc.recompile_limit, 32)

    to = lambda a: torch.from_numpy(a.astype(np.int16)).to(dev)
    ids_t, idv_t = load_tokens(f"{args.data}_train.npy", dev), to(val)
    ids2_t = load_tokens(args.mix2, dev) if args.mix2 else None
    n2 = len(ids2_t) if ids2_t is not None else 0
    lens_t = torch.from_numpy(tok_lens).to(dev)
    K = args.mtp
    # val prefix covering --eval-chars characters, so every run and the char
    # bank score the same text
    n_eval = int(np.searchsorted(np.cumsum(tok_lens[val]), args.eval_chars)) + 1
    n_eval = min(n_eval, len(val))
    idv_split = None
    if args.stochastok:
        g_ = torch.Generator(device=dev).manual_seed(12345)
        idv_split = stochastok(idv_t[:n_eval].long().unsqueeze(0), st_left,
                               st_right, args.stochastok, g_)[0].to(idv_t.dtype)
    r10_path = None
    if args.ruler10 == "auto":
        for c in (Path(args.data).parent / "ruler10.npz",
                  Path(__file__).resolve().parent / "ruler10.npz"):
            if c.exists():
                r10_path = c
                break
    elif args.ruler10 != "off":
        r10_path = Path(args.ruler10)
    r10 = load_ruler10(r10_path, dev) if r10_path else None
    print(f"ruler10: {r10_path or 'NOT FOUND -- stories-only val/char'}")

    fn_group = None
    if args.muon:
        from muon import Muon, split_parameters
        muon_p, adam_p = split_parameters(model, muon_fc1=args.muon_fc1)
        # --wd now reaches the Muon path (2026-08-30). Muon owns exactly the
        # block matrices that AdamW's "matrix" group owns, and weight decay
        # 0.1 on that group is our largest adopted lever, so Muon's own
        # screen (-0.0029 raw, -0.0014 at equal wall clock) was measured
        # against a base that no longer exists. The speedrun runs Muon at
        # weight decay 1.2; --muon-wd defaults to --wd so the comparison is
        # like for like unless it is set explicitly.
        mwd = args.muon_wd if args.muon_wd is not None else args.wd
        opt_muon = Muon(muon_p, lr=args.muon_lr, momentum=args.muon_momentum,
                        wd=mwd)
        opt = torch.optim.Adam(adam_p, lr=args.lr,
                               fused=(dev in ("cuda", "mps")))
        print(f"muon weight decay {mwd}")
        print(f"muon on {sum(p.numel() for p in muon_p):,} params "
              f"({len(muon_p)} matrices), adam on "
              f"{sum(p.numel() for p in adam_p):,}")
        if args.wd_embed or args.betas_embed or args.betas_scalar:
            print("WARNING: --wd-embed/--betas-* are IGNORED on the muon "
                  "path (its Adam side takes no groups). --wd IS applied, "
                  "via Muon's own decoupled decay.", flush=True)
    else:
        opt_muon = None
        groups = adamw_param_groups(model, args.wd, args.wd_embed,
                                    args.betas, args.betas_embed,
                                    args.betas_scalar)
        # --final-norm params get their own group, appended AFTER any old
        # optimizer state is loaded: a checkpoint from before the norm then
        # still resumes every Adam moment (group shapes match)
        fn_ids = ({id(p) for p in model.fnorm.parameters()}
                  if hasattr(model, "fnorm") else set())
        fn_group = None
        if fn_ids:
            for g in groups:
                g["params"] = [p for p in g["params"] if id(p) not in fn_ids]
            groups = [g for g in groups if g["params"]]
            fn_group = {"name": "final_norm",
                        "params": list(model.fnorm.parameters()),
                        "weight_decay": args.wd_fnorm,
                        "betas": tuple(args.betas)}
        if args.cautious_wd:
            # AdamW then decays nothing; cautious_decay() below does it
            for g in groups:
                g["cwd"], g["weight_decay"] = g["weight_decay"], 0.0
        opt = torch.optim.AdamW(groups, lr=args.lr,
                                fused=(dev in ("cuda", "mps")))
        for g in groups:
            print(f"  adamw {g['name']}: "
                  f"{sum(p.numel() for p in g['params']):,} params, "
                  f"wd {g['weight_decay']}"
                  + (f" (cautious {g['cwd']})" if g.get("cwd") else "")
                  + f", betas {g['betas']}")
    amp = args.amp and dev != "cpu"
    # GradScaler doesn't know the xla device; with amp off it is a no-op,
    # so hand it "cuda" there to keep the constructor happy
    scaler = torch.amp.GradScaler("cuda" if dev == "xla" else dev,
                                  enabled=amp)
    fn_pending = opt_muon is None and fn_group is not None
    if (fn_pending and _optstate is not None
            and len(_optstate["param_groups"]) == len(opt.param_groups) + 1):
        opt.add_param_group(fn_group)            # state was saved with it
        fn_pending = False
    if _optstate is not None:
        try:
            # load_state_dict restores each group's SAVED weight decay and
            # betas; this run's flags must win (a resumed --betas or
            # --wd-fnorm arm would otherwise silently keep the old values)
            want = {g.get("name"): (g["weight_decay"], g["betas"])
                    for g in opt.param_groups}
            if fn_group is not None:
                want["final_norm"] = (fn_group["weight_decay"],
                                      fn_group["betas"])
            opt.load_state_dict(_optstate)
            for g in opt.param_groups:
                if g.get("name") in want and not g.get("cwd"):
                    g["weight_decay"], g["betas"] = want[g["name"]]
            print("optimiser state resumed")
        except Exception as ex:
            print(f"optimiser state NOT resumed ({type(ex).__name__}); "
                  "momentum restarts")
            _optstate = None
    if fn_pending:
        fn_group["lr"] = args.lr
        opt.add_param_group(fn_group)
        print("  adamw final_norm: "
              f"{sum(p.numel() for p in fn_group['params']):,} params, "
              f"own group, wd {fn_group['weight_decay']}", flush=True)
    def ckdict():
        return {"model": model.state_dict(), "opt": opt.state_dict(),
                **({"ema": ema.state_dict(), "ema_decay": args.ema}
                   if ema is not None else {}),
                "V": V, "E": E, "H": H, "win": T, "slots": args.slots,
                "blocks": n_blocks, "block_heads": args.block_heads,
                "dq": args.dq, "ff_mult": args.ff_mult,
                "swiglu": args.swiglu, "nope_heads": args.nope_heads,
                "canon": args.canon_conv, "loop_gate": args.loop_gate,
                "tie": args.tie, "rmsnorm": args.rmsnorm,
                "qk_norm": args.qk_norm, "vres": args.vres,
                "softcap": args.softcap, "ff_profile": args.ff_profile,
                "vres_learn": args.vres_learn, "sandwich": args.sandwich,
                "half_gate": args.half_gate,
                # phase-1 architecture flags: these MUST be stored or the
                # checkpoint cannot be rebuilt faithfully. Omitting relu2
                # silently evaluated ReLU^2 models as plain ReLU (2026-08-27).
                "relu2": args.relu2, "init_scale": args.init_scale,
                "drop_attn": args.drop_attn, "drop_mlp": args.drop_mlp,
                "embed_skip": args.embed_skip, "fuse_ff": args.fuse_ff,
                "canon_k": args.canon_k, "doc_mask": args.doc_mask,
                "parallel": args.parallel_block,
                "attn_gate": args.attn_gate, "hash_tables": args.hash_tables,
                "attn_gate_x2": args.attn_gate_x2, "z_loss": args.z_loss,
                "attn_gate_heads": args.attn_gate_heads,
                # 2026-10-12 screens: blocks already counts an inserted
                # block, ff_mult already the --grow-ff width; the spelling
                # table is a buffer inside "model"
                "grow_at": args.grow_blocks, "grow_ff": args.grow_ff,
                "moe": args.moe_upcycle, "moe_aux": args.moe_aux,
                "arch": args.arch, "rounds": args.rounds, "bank": args.bank,
                "bank_k": args.bank_k, "bank_ff": args.bank_ff,
                "share": not args.no_share,
                "conv_abc": args.conv_abc, "char_emb": n_chars,
                "char_len": CHAR_LEN,
                "wd_fnorm": args.wd_fnorm,
                "value_embed": args.value_embed, "qk_embed": args.qk_embed,
                "cautious_wd": args.cautious_wd,
                "qk_gain_max": args.qk_gain_max, "mlp_cap": args.mlp_cap,
                "stochastok": args.stochastok,
                "mlp_cap_blocks": args.mlp_cap_blocks,
                "final_norm": args.final_norm,
                "mtp": args.mtp, "mtp_ff": args.mtp_ff,
                "mtp_weight": args.mtp_weight,
                "stochastok_from": args.stochastok_from,
                "stochastok_input": args.stochastok_input,
                "stochastok_extra": args.stochastok_extra,
                "plain_total": plain_total,
                "sampler": args.sampler, "sampler_pass": args.sampler_pass,
                "sampler_fp": shuffle_fp,
                "run_total": args.total_steps or args.steps,
                "sched": args.sched, "decay_frac": args.decay_frac,
                "amp": args.amp, "warmup": args.warmup, "data": args.data,
                "steps": args.steps, "kind": "token",
                # optimizer provenance (not needed for rebuild, but a report
                # card must be able to say what trained the model)
                "fp8_mlp": args.fp8_mlp, "fp8_recipe": args.fp8_recipe,
                "wd": args.wd, "wd_embed": args.wd_embed,
                "betas": tuple(args.betas),
                "betas_embed": (tuple(args.betas_embed)
                                if args.betas_embed else None),
                "betas_scalar": (tuple(args.betas_scalar)
                                 if args.betas_scalar else None)}

    # compiled wrapper is used ONLY for the training forward; ckdict() and
    # evaluate() keep using `model` so checkpoint keys stay unprefixed
    # (parameters are shared between the two)
    # dynamic=False: --seq-warmup trains two window shapes; each gets its
    # own static graph instead of one slower dynamic-shape graph
    if args.compile and args.no_prologue_fusion:
        import torch._inductor.config as _ic
        _ic.prologue_fusion = False
        print("inductor prologue fusion OFF", flush=True)
    train_model = (torch.compile(model, dynamic=False,
                                 **({"mode": args.compile_mode}
                                    if args.compile_mode else {}))
                   if args.compile else model)

    def step_shape(g):
        """(window, windows per step) for global step g. --seq-warmup trains
        the first steps on short windows at the SAME tokens per step (Li et
        al. 2022, stability-efficiency dilemma): 2k windows from step 0 sat
        on the unigram plateau (train loss ~7-9 at step 750 vs 4.3) and
        escaped at random times (ruler10 1.1-1.8 vs 0.86, 2026-10-07)."""
        Tg = T
        if args.seq_schedule:
            # "256:0,512:0.75,1024:0.77,2048:0.80": window by fraction of
            # the TOTAL run, so a resumed session lands on the same shape
            # (--stochastok-extra: g is the PLAIN step, so the plain steps
            # get the shapes of a run without extra steps)
            total = plain_total or args.total_steps or args.steps
            for w, f in sched:
                if g >= f * total:
                    Tg = w
        elif g < args.seq_warmup:
            Tg = args.seq_warmup_win
        return Tg, args.batch_windows * T // Tg

    sched = sorted(((int(w), float(f)) for w, f in
                    (x.split(":") for x in args.seq_schedule.split(",") if x)),
                   key=lambda e: e[1])
    assert not sched or (sched[0][1] == 0 and max(w for w, _ in sched) <= T), \
        "--seq-schedule must start at fraction 0 and never exceed --win"
    # these read the run length before --equal-clock has decided it
    assert not (args.equal_clock and (args.mix2 or sched or args.seq_warmup
                                      or args.warmup <= EC_TO)), \
        "--equal-clock needs warmup > 400 and no --mix2 / --seq-* schedule"

    gnorms = []
    t0 = time.time()
    # steady-state timer: starts after step 100 (compile + warm-up done) and
    # excludes eval blocks, so it is comparable across compile modes, which
    # otherwise pollute wall-clock with cache-dependent compile time
    t_warm, eval_time, WARM = None, 0.0, 100
    warm_from = args.start_step if (args.init_from and _optstate is None) else 0
    mix2_from = int(args.mix2_start * (plain_total or args.total_steps
                                       or args.steps))
    shuffle = shuffle_fp = None
    if args.sampler == "shuffle":
        # stream 1's windows per step are fixed (no --seq-*), so one k2
        k2 = round(args.batch_windows * args.mix2_frac) if n2 else 0
        shuffle = ShuffledPasses(len(ids_t), T, K, args.batch_windows,
                                 args.seed, args.sampler_pass, k2, mix2_from)
        shuffle_fp = shuffle.fingerprint(args.sampler_pass)
        assert sampler_fp is None or tuple(sampler_fp) == shuffle_fp, \
            "--sampler shuffle: pass layout differs from the run being " \
            "resumed (torch randperm changed?)"
        nw, B_ = shuffle.n, args.batch_windows
        print(f"sampler shuffle: {nw:,} windows of {T} per pass = "
              f"{nw * T:,} tokens ({nw * T / len(ids_t):.2%} of train), "
              f"{nw / B_:,.2f} steps per pass at {B_} windows/step"
              + (f" ({B_ - k2} once --mix2 starts at plain step "
                 f"{mix2_from:,})" if k2 else "")
              + f"; plain stream starts at pass {args.sampler_pass}",
              flush=True)
        # the loop runs plain steps 0..P INCLUSIVE (P + 1 batches)
        P = plain_total or args.total_steps or args.steps
        used = shuffle.first(P + 1) - shuffle.base
        if args.equal_clock:
            print("sampler shuffle: --equal-clock decides the length "
                  "mid-run; pass coverage not checked", flush=True)
        elif used % nw == 0:
            print(f"sampler shuffle: plain steps 0..{P:,} cover exactly "
                  f"{used // nw} whole pass(es)", flush=True)
        else:
            whole = (f"; --steps {nw // B_ * (used // nw + 1) - 1:,} "
                     "would end on a pass boundary"
                     if nw % B_ == 0 and not k2 else "")
            print(f"WARNING sampler shuffle: plain steps 0..{P:,} = "
                  f"{used / nw:.4f} passes: pass "
                  f"{args.sampler_pass + used // nw} is cut after "
                  f"{used % nw:,} of {nw:,} windows ({nw - used % nw:,} "
                  f"unseen this run){whole}", flush=True)
    if args.start_step and shuffle is not None and not n2:
        # the shuffled stream has no RNG to replay: plain step s's windows
        # are computed from s directly
        ps = args.start_step - extras_before(
            args.start_step, args.total_steps or args.steps, n_extra)
        print(f"resume: sampler shuffle continues at plain step {ps:,} = "
              f"window {shuffle.first(ps) - shuffle.base:,} of the run's "
              "pass sequence", flush=True)
    elif args.start_step:
        # RESUME DATA BUG, fixed 2026-08-29. manual_seed() runs once at
        # startup, and the window draw below pulls from the DEVICE stream,
        # so a resumed run replayed the sequence from window 0: an arm that
        # died at global step 18,002 then re-trained on windows it had
        # already seen and never reached the rest of the epoch. Silent, and
        # it biases the loss the WRONG way (worse), so it looks like the
        # knob under test failed. It contaminated every arm that survived a
        # session death: dq128_wd_s1, blocks9_s1, lr007_s0 (2026-08-29).
        #
        # Fix: replay and discard exactly the draws the missing steps would
        # have made, one call per skipped step. Replaying the identical
        # call SHAPE is what guarantees the identical generator state, and
        # that is what keeps a resumed arm comparable to a ruler that never
        # died. (A single bulk draw happens to match on CPU, but the offset
        # arithmetic is backend-specific, so this does not rely on it.)
        # --stochastok-extra: only the plain steps drew from this stream
        gt = args.total_steps or args.steps
        for g in range(args.start_step):
            ne = extras_before(g, gt, n_extra)
            if extras_before(g + 1, gt, n_extra) > ne:
                continue
            Tg, Bg = step_shape(g - ne)
            draw_starts(len(ids_t), n2, Tg, Bg, dev, g - ne,
                        mix2_from, args.mix2_frac, args.win_group,
                        shuffle, replay=True)
        print(f"resume: fast-forwarded the window RNG past "
              f"{args.start_step:,} steps", flush=True)
    ec_t = None
    saver = None
    step = -1
    prof = None
    if args.profile:
        import importlib.metadata as im
        print(f"ENV torch {torch.__version__}, GPU "
              f"{torch.cuda.get_device_name() if dev == 'cuda' else dev}, "
              f"capability {torch.cuda.get_device_capability() if dev == 'cuda' else '-'}",
              flush=True)
        try:
            from liger_kernel.transformers import \
                LigerFusedLinearCrossEntropyLoss as _L
            import inspect
            print(f"ENV liger {im.version('liger-kernel')}, accum_dtype "
                  f"option: {'accum_dtype' in inspect.signature(_L).parameters}",
                  flush=True)
        except Exception as ex:
            print(f"ENV liger: {ex}", flush=True)
        if dev == "cuda":
            print("ENV attention backends for A/B rows "
                  f"{args.dq} wide, C rows {H // args.block_heads} wide: "
                  + "; ".join(attention_backends(dev, args.dq,
                                                 H // args.block_heads, T)),
                  flush=True)
    while step < args.steps:
        if args.profile and step == args.profile:
            if dev == "cuda":
                torch.cuda.synchronize()
            prof = torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA])
            prof.start()
        if prof is not None and step == args.profile + 10:
            if dev == "cuda":
                torch.cuda.synchronize()
            prof.stop()
            profile_report(prof, 10)
            prof = None
            try:
                from torch._dynamo.utils import counters
                gb = dict(counters["graph_break"])
                print(f"ENV compiler graph breaks: {sum(gb.values())} "
                      f"{list(gb)[:5]}", flush=True)
            except Exception as ex:
                print(f"ENV graph breaks: {ex}", flush=True)
        step += 1
        gstep, gtotal = args.start_step + step, args.total_steps or args.steps
        wstep, warm = gstep - warm_from, args.warmup
        if warm and wstep < warm:                  # linear ramp 0 -> args.lr
            lr = args.lr * (wstep + 1) / warm
        elif args.sched == "wsd":
            # warmup-stable-decay: flat at args.lr, then a straight line to
            # 0 over the final decay_frac of the run (global step, so a
            # chunked resume stays on the same line)
            dstart = gtotal * (1 - args.decay_frac)
            lr = args.lr * min(1.0, max(0.0, (gtotal - gstep)
                                        / max(1.0, gtotal - dstart)))
        else:
            # kept as pi*x/y, NOT pi*(x/y): same reproducibility rule as the
            # char script
            done = min(gstep - warm, gtotal - warm)
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * max(0, done)
                                               / max(1, gtotal - warm)))
        for g in opt.param_groups:
            g["lr"] = lr
        if opt_muon is not None:
            # Muon rides the same cosine shape, scaled to its own peak: its
            # step size is on a different scale entirely (orthogonalised
            # updates have magnitude ~1 per direction, gradient size drops out)
            for g in opt_muon.param_groups:
                g["lr"] = args.muon_lr * (lr / args.lr)
        # --win-group (diagnostic): short windows drawn as G consecutive
        # slices of one span, i.e. the data variety of a G-times-longer one
        # --stochastok-extra: is this global step one of the extra split-
        # input steps? pstep = the plain steps before it, i.e. the step a
        # run without extra steps would be on (= gstep without the flag)
        n_ex = extras_before(gstep, gtotal, n_extra)
        is_extra = extras_before(gstep + 1, gtotal, n_extra) > n_ex
        pstep = gstep - n_ex
        Tg, Bg = step_shape(pstep)
        if is_extra:
            # own sampler, seeded by the global step: the plain steps' window
            # stream is never touched, and a resume redraws the same windows
            # without any fast-forward. The 2T+2 read of the rule below fits.
            wgen = torch.Generator(device=dev).manual_seed(
                3_000_017 * args.seed + gstep)
            s1 = torch.randint(0, len(ids_t) - 2 * Tg - 2, (Bg,), device=dev,
                               generator=wgen)
            s2 = None
        else:
            s1, s2 = draw_starts(len(ids_t), n2, Tg, Bg, dev, pstep,
                                 mix2_from, args.mix2_frac, args.win_group,
                                 shuffle)
        # --mtp K: every window carries K extra tokens, the targets of the
        # chained heads (head j predicts y[:, j:j+Tg]). The clamps keep the
        # longer reads inside the corpus without touching the RNG.
        Tk = Tg + K
        st_on = args.stochastok and (
            is_extra if args.stochastok_extra
            else gstep >= args.stochastok_from * gtotal)
        st_in = st_on and args.stochastok_input
        if st_in:
            # same 2T read and same per-step generator as the rule below,
            # so both rules split exactly the same tokens
            s1 = s1.clamp(max=len(ids_t) - 2 * Tg - 2)
            x, y = windows(ids_t, s1, dev, 2 * Tg)
            sgen = torch.Generator(device=dev).manual_seed(
                1_000_003 * args.seed + gstep)
            x, tg, lab = split_input_targets(
                torch.cat([x, y[:, -1:]], 1), st_left, st_right,
                args.stochastok, sgen, Tg, K)
        elif st_on:
            # read 2T tokens so a heavily split window still fills Tk+1. The
            # splits draw from their OWN generator, seeded by the step, so
            # the window RNG (and with it the resume fast-forward) is
            # untouched
            s1 = s1.clamp(max=len(ids_t) - 2 * Tg - 2)
            x, y = windows(ids_t, s1, dev, 2 * Tg)
            sgen = torch.Generator(device=dev).manual_seed(
                1_000_003 * args.seed + gstep)
            full = stochastok(torch.cat([x, y[:, -1:]], 1), st_left,
                              st_right, args.stochastok, sgen)[:, :Tk + 1]
            x, y = full[:, :-1], full[:, 1:]
        else:
            if K:
                s1 = s1.clamp(max=len(ids_t) - Tk - 1)
            x, y = windows(ids_t, s1, dev, Tk)
        if not st_in:
            # head j's target = y shifted by j; branch k (0-based) is fed
            # token t+k+1 = y[:, k] and predicts y[:, k+1]. lab = the loss
            # targets (-100 = no loss, --stochastok-input only)
            tg = [y[:, j:j + Tg] for j in range(K + 1)]
            lab, x = tg, x[:, :Tg]
        if s2 is not None:
            if K:
                s2 = s2.clamp(max=n2 - Tk - 1)
            x2, y2 = windows(ids2_t, s2, dev, Tk)
            t2 = [y2[:, j:j + Tg] for j in range(K + 1)]
            x = torch.cat([x, x2[:, :Tg]])
            tg = [torch.cat([a, b]) for a, b in zip(tg, t2)]
            lab = [torch.cat([a, b]) for a, b in zip(lab, t2)]
        feeds = tg[:K]
        if STEP_HOOK is not None:
            STEP_HOOK(gstep=gstep, lr=lr, x=x, lab=lab, extra=is_extra,
                      model=model)
        with torch.autocast(dev, dtype=torch.bfloat16 if args.bf16
                            else torch.float16, enabled=amp or args.bf16):
            # --char-emb: E_eff once per step, shared by the input lookup,
            # the branches and the head/loss below (one CharCNN pass)
            w_eff = model.emb_weight() if args.char_emb else None
            kw = {"w": w_eff} if w_eff is not None else {}
            # --moe-upcycle: forward also returns (balance loss, shares)
            model.with_aux = moe_on
            # logits, or h when --chunk-ce / --liger-ce; --mtp: [h per head]
            pred = train_model(x, feeds, **kw) if K else train_model(x, **kw)
            model.with_aux = False
            if moe_on:
                pred, (moe_loss, moe_share) = pred

        def head_loss(h, yy):
            if args.liger_ce:
                return model.liger_loss(h, yy, w_eff)
            if args.chunk_ce:
                return model.chunked_loss(h, yy, args.chunk_ce, w_eff)
            # loss outside autocast: fp32 CE (logits already fp32 when
            # --bf16 because of the fp32 head)
            lg = (model.head(h, w_eff) if K else h).float().reshape(-1, V)
            return ce_z(lg, yy.reshape(-1), args.z_loss)

        if K and args.mtp_pos_frac < 1:
            # its own generator, seeded by step like --stochastok's, so the
            # data-order RNG is untouched and a resume redraws the same rows
            pgen = torch.Generator(device=dev).manual_seed(
                2_000_029 * args.seed + gstep)

        def pick(h, yy):
            """--mtp-pos-frac: the same count of random rows from every
            branch head, shaped (1, n, H) / (1, n) for any loss path."""
            if args.mtp_pos_frac >= 1:
                return h, yy
            h, yy = h.reshape(-1, h.shape[-1]), yy.reshape(-1)
            n = max(1, int(len(yy) * args.mtp_pos_frac))
            i = torch.randperm(len(yy), device=h.device, generator=pgen)[:n]
            return h[i][None], yy[i][None]
        if K and args.mtp_one_call:
            # mean over the K heads' rows together = average of the K
            # per-head means (every head has Tg targets per window, or the
            # same n rows under --mtp-pos-frac), so x K gives exactly the
            # sum of the per-head losses
            loss = head_loss(pred[0], lab[0])
            hy = [pick(pred[j], lab[j]) for j in range(1, K + 1)]
            cd = 1 if args.mtp_pos_frac < 1 else 0   # picked rows: (1, n)
            lbcd = head_loss(torch.cat([h for h, _ in hy], cd),
                             torch.cat([yy for _, yy in hy], cd))
            mtp_losses = [loss, lbcd]
            total = loss + args.mtp_weight * K * lbcd
        elif K:
            mtp_losses = [head_loss(*(pick(h, lab[j]) if j else
                                      (h, lab[j])))
                          for j, h in enumerate(pred)]
            loss = mtp_losses[0]           # head A: what train/tok reports
            total = loss + args.mtp_weight * sum(mtp_losses[1:])
        else:
            loss = total = head_loss(pred, lab[0])
        if moe_on:
            total = total + args.moe_aux * moe_loss
        opt.zero_grad(set_to_none=True)
        if opt_muon is not None:
            opt_muon.zero_grad(set_to_none=True)
        scaler.scale(total).backward()
        if args.log_gnorm or args.clip:
            # --clip: cap the global gradient norm. The trainer had none, and
            # a 2k-window seed spiked after the warmup switch (train 3.56 ->
            # 4.73, never recovered; SLW_SHUF 2026-10-07)
            if amp:
                scaler.unscale_(opt)
            gn = nn.utils.clip_grad_norm_(model.parameters(),
                                          args.clip or float("inf"))
            if args.log_gnorm:
                gnorms.append(gn)
        scaler.step(opt)
        if args.cautious_wd:
            cautious_decay(opt, lr)
        if args.qk_gain_max:
            clamp_qk_gains(model, args.qk_gain_max)
        if ema is not None:
            ema.update()
        if opt_muon is not None:
            opt_muon.step()          # bf16 path needs no gradient scaling
        scaler.update()
        if xm is not None:
            xm.mark_step()           # execute this step's lazy XLA graph
        if (args.save_every and step % args.save_every == 0
                and 0 < step < args.steps):
            # atomic: a spot interruption mid-write leaves the previous .part
            tmp = Path(str(part) + ".tmp")
            if args.async_save and xm is None:
                # one write in flight at a time; the CPU copy is the only
                # part training waits for
                if saver is not None:
                    saver.join()
                snap = to_cpu({**ckdict(), "gstep": gstep + 1})

                def _write(sd=snap, tmp=tmp):
                    torch.save(sd, tmp)
                    os.replace(tmp, part)
                saver = threading.Thread(target=_write, daemon=False)
                saver.start()
            else:
                save_fn({**ckdict(), "gstep": gstep + 1}, tmp)
                os.replace(tmp, part)
        if step == WARM:
            t_warm = time.time()
        if args.equal_clock and step in (EC_FROM, EC_TO):
            if dev == "cuda":
                torch.cuda.synchronize()
            if step == EC_FROM:
                ec_t = time.time()
            else:
                ms = (time.time() - ec_t) * 1000 / (EC_TO - EC_FROM)
                ref_steps, ref_ms = args.equal_clock.split("@")
                args.steps = equal_clock_steps(int(ref_steps), float(ref_ms),
                                               ms)
                args.total_steps = 0
                print(f"equal clock: {ms:.2f} ms/step over steps "
                      f"{EC_FROM}-{EC_TO} -> {args.steps} steps "
                      f"(ref {ref_steps} @ {ref_ms} ms)", flush=True)
        every = args.eval_every or max(1, args.steps // 4)
        if step % every == 0 or step == args.steps:
            t_ev = time.time()
            if dev == "mps":
                torch.mps.empty_cache()
            vc, vt = evaluate(model, idv_t[:n_eval], lens_t, dev, T)
            gtag = ""
            if gnorms:
                g_ = torch.stack(gnorms).float()
                gtag = f"  |g| med {g_.median().item():.3f} max {g_.max().item():.3f}"
                gnorms.clear()
            print(f"step {step:>6}  lr {lr:8.5f}  train/tok {loss.item():.4f}"
                  + (" (split-input step)" if is_extra else "") +
                  f"  val/char {vc:.4f}  val/tok {vt:.4f}{gtag}", flush=True)
            if hasattr(model, "fnorm"):
                # stability screen (2026-10-11): the final norm's gain and
                # the size of head A's log Z on two val windows
                with torch.no_grad():
                    xd = idv_t[:2 * T].long().reshape(2, T)
                    hd = model(xd)
                    lgd = (model.head(hd) if model.return_h else hd).float()
                    lse = torch.logsumexp(lgd, -1)
                    gw, gb = model.fnorm.weight, model.fnorm.bias
                print(f"diag final-norm gain |g| {gw.norm().item():.3f} "
                      f"(mean |g| {gw.abs().mean().item():.3f}), mean |bias| "
                      f"{gb.abs().mean().item():.3f}; head A log Z mean "
                      f"{lse.mean().item():.2f}, max logit mean "
                      f"{lgd.max(-1).values.mean().item():.1f}"
                      + (f"; z-loss term {args.z_loss * lse.pow(2).mean().item():.4f}"
                         " (inside train/tok)" if args.z_loss else ""),
                      flush=True)
            if loop_arch:
                # this step's training batch, per bank: balance loss (1.0 =
                # even), largest / smallest share of picks, and the experts
                # under 0.1% of the picks (uniform = 1 / bank)
                sh = moe_share.float().cpu()
                print(f"bank balance {moe_loss.item():.4f} (x{args.moe_aux} "
                      "in the loss); per bank max/min share, under 0.1%: "
                      + " | ".join(f"{r.max():.4f}/{r.min():.5f}, "
                                   f"{int((r < 0.001).sum())}" for r in sh),
                      flush=True)
            elif args.moe_upcycle:
                # this step's training batch: balance loss (1.0 = even) and
                # each block's token share per expert
                sh = moe_share.float().cpu()
                print(f"moe balance {moe_loss.item():.4f} (x{args.moe_aux} in "
                      "the loss); token share per expert by block: " + " | "
                      .join(" ".join(f"{v:.2f}" for v in r) for r in sh),
                      flush=True)
            if args.grow_blocks or args.char_emb:
                print("diag" + (f" inserted block rz "
                                f"{model.blocks[args.grow_blocks].rz.item():+.4f}"
                                if args.grow_blocks else "")
                      + (f" char-emb gate {model.char_gate.item():+.4f}"
                         if args.char_emb else ""), flush=True)
            if K:
                hv = evaluate_heads(model, idv_t[:n_eval], lens_t, dev, T, K)
                print("heads val/char " + "  ".join(
                    f"{'ABCDEFGH'[j]} {v:.4f}" for j, v in enumerate(hv))
                    + "   train/tok " + "  ".join(
                    f"{nm} {l.item():.4f}" for nm, l in zip(
                        (["A", "B-" + "ABCDEFGH"[K] + " mean"]
                         if args.mtp_one_call else "ABCDEFGH"),
                        mtp_losses)), flush=True)
            if idv_split is not None:
                # StochasTok test: the same val text with tokens
                # split at the training rate (fixed seed), logged at every
                # eval, so the log has it before AND after the split phase
                sc, _ = evaluate(model, idv_split, lens_t, dev, T)
                print(f"split val/char {sc:.4f} (p {args.stochastok}, "
                      + (f"split training on {n_extra:,} extra steps"
                         if args.stochastok_extra else
                         f"split training {'ON' if st_on else 'off'}") + ")",
                      flush=True)
                if args.stochastok_input:
                    si = evaluate_split_input(model, idv_t, lens_t, dev, T,
                                              st_left, st_right,
                                              args.stochastok, n_tok=n_eval)
                    print(f"split-input val/char {si:.4f} (split input, "
                          f"original targets)", flush=True)
            if r10 is not None:
                # --eval-wins: the same ruler at several window sizes (a
                # model trained at 256 is meaningless when scored at 2048;
                # the 256 score also stays comparable across the switch).
                # Cards named p2_* are reported but kept OUT of the mean.
                def print_ruler(prefix):
                    for w in ([int(x) for x in args.eval_wins.split(",")]
                              if args.eval_wins else [T]):
                        m, per = ruler10(model, {d: v for d, v in r10.items()
                                                 if not d.startswith("p2_")},
                                         lens_t, dev, w)
                        extra = {d: evaluate(model, v, lens_t, dev, w)[0]
                                 for d, v in r10.items()
                                 if d.startswith("p2_")}
                        print(f"{prefix}ruler10@{w} {m:.4f}  " + " ".join(
                            f"{d}:{v:.4f}"
                            for d, v in {**per, **extra}.items()), flush=True)
                print_ruler("")
                if ema is not None and step > 0:
                    with ema.swapped():
                        print_ruler("ema ")
            if not (math.isfinite(vt) and loss.item() > 1e-6):
                raise SystemExit("loss collapsed to 0/nan: GPU compute failure "
                                 "-- run aborted, nothing saved")
            if t_warm is not None:
                eval_time += time.time() - t_ev
    print(f"{args.steps} steps in {time.time() - t0:.1f}s")
    if t_warm is not None and args.steps > WARM:
        steady = (time.time() - t_warm - eval_time) / (args.steps - WARM)
        print(f"steady {steady * 1000:.2f} ms/step "
              f"({args.batch_windows * T / steady / 1e6:.3f}M tok/s)")
    if dev == "cuda":
        print(f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")

    if saver is not None:
        saver.join()
    save_fn(ckdict(), out)
    if ema is not None:
        # the averaged weights as a plain checkpoint test_token_model loads
        with ema.swapped():
            ema_sd = {k: v.detach().clone()
                      for k, v in model.state_dict().items()}
        ek = ckdict()
        ek.pop("opt"); ek.pop("ema")
        save_fn({**ek, "model": ema_sd}, out.with_suffix(".ema.pt"))
        print(f"saved {out.with_suffix('.ema.pt')}")
    if part.exists():
        part.unlink()
    print(f"saved {out}")


if __name__ == "__main__":
    main()
