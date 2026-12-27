"""Looped core + shared expert bank (wave 1).

    embedding + slots -> prelude block -> core round x R -> coda block -> head

A core round is a Block without its MLP (canon conv + attention, reading
the prelude's V as every block reads block 0's today) followed by a BANK:
a router scores the bank's N experts, the top k run on the normalized
stream, and their outputs, weighted by the router, are added to it.

share=True:  ONE core and ONE bank serve every round; the router picks
             afresh each round (repeats allowed).
share=False: round r has its own core and its own bank: a standard MoE
             stack with the same compute, the comparison variant.

Two learned vectors per round (zero init) are added to the normalized
attention input and the bank input, so a shared core can tell rounds
apart; at step 0 every round computes the same function.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from build_token_model import Block, TokenModel

# the grouped kernel (CUDA bf16); the trainer turns it off when its probe
# fails on this GPU, and the smoke check compares both paths
GROUPED = True
# the grouped path's bf16 weight copies: made ONCE per forward and shared by
# every round (True), or inside each bank call (False; the old way, kept for
# the speed A/B). With one shared bank the old way cast all 128 experts in
# every one of the 6 rounds and converted 6 full-size weight gradients back
# (2026-10-15 smoke: 149 ms/step vs 107 for the standard MoE, same math).
CAST_ONCE = True

# shared bank, training: the weight gradient of every round in ONE grouped
# multiply per matrix (rows of all rounds sorted by expert, ~R x the rows
# per expert) instead of one multiply per round plus R-1 adds of a
# full-size weight gradient (2026-10-16 bench, 128 experts: 24.5 -> 8.0 ms
# per step before the re-sort). Off by default; --bank-fused-wgrad.
FUSED_WGRAD = False

# make the bf16 bank copies OUTSIDE torch.compile (one graph break per
# forward): the compiled graph then gets them as inputs with fixed layouts.
# On sm_120 inductor's grouped-matmul template (max-autotune) fails when
# the cast is inside the graph ("Tensor descriptor last dim must be 1 but
# got 512", 2026-10-16, with and without prologue fusion), and runs when
# each multiply gets ready bf16 weights (loop_template_probe.py).
CAST_EAGER = False


@torch.compiler.disable
def _cast_eager(bank):
    return bank.cast()


# TokenModel options a LoopModel does not implement (they hook into the
# dense block loop that LoopModel.trunk replaces)
UNSUPPORTED = ("loop_gate", "half_gate", "embed_skip", "value_embed",
               "qk_embed", "mtp", "moe", "grow_at", "parallel", "drop_attn",
               "drop_mlp", "ff_profile", "hash_tables", "char_emb")


class _Defer(torch.autograd.Function):
    """Start node of the fused weight gradient. Forward: the bank's bf16
    weights (gate, up as (n, in, out); down) -> per round six zero
    placeholders (stride 0, no memory). Each round's multiplies take their
    placeholders as extra inputs and return, as their "gradients", the
    tensors the weight gradient needs (the multiply's input rows, the
    output gradient, the expert ids) and NO weight gradient. Autograd runs
    this backward after every round's, so it receives all rounds' rows and
    computes the weight gradients once. Pure autograd graph, no side
    effects: torch.compile traces it like any other Function."""

    @staticmethod
    def forward(ctx, wg, w1, w2, rounds, P):
        ctx.n = wg.shape[0]
        H, F = wg.shape[1], wg.shape[2]
        z = wg.new_zeros(())
        zf = torch.zeros((), device=wg.device)
        out = []
        for _ in range(rounds):
            out += [z.expand(P, H), z.expand(P, F), z.expand(P, F),
                    z.expand(P, F), z.expand(P, H), zf.expand(P)]
        return tuple(out)

    @staticmethod
    def backward(ctx, *g):
        # per round: x, gate grad, up grad, h, down grad, expert ids
        x, gg, gu, h, gd, ids = (g[i::6] for i in range(6))
        e = torch.cat(ids).long()
        order = torch.argsort(e, stable=True)           # expert-major
        dest = torch.empty_like(order).index_copy_(
            0, order, torch.arange(len(order), device=order.device))
        # fixed-size count, as in Bank.forward (bincount breaks the graph)
        offs = torch.zeros(ctx.n, dtype=torch.long, device=e.device
                           ).scatter_add_(0, e, torch.ones_like(e)
                                          ).cumsum(0).to(torch.int32)
        P = x[0].shape[0]

        def sort(ts):
            buf = ts[0].new_empty(len(order), ts[0].shape[1])
            for r, t in enumerate(ts):
                buf.index_copy_(0, dest[r * P:(r + 1) * P], t)
            return buf
        X, H_ = sort(x), sort(h)
        return (torch._grouped_mm(X.t(), sort(gg), offs=offs),
                torch._grouped_mm(X.t(), sort(gu), offs=offs),
                torch._grouped_mm(H_.t(), sort(gd), offs=offs), None, None)


class _DMM(torch.autograd.Function):
    """One round's grouped multiply a @ w for the fused weight gradient:
    backward returns the input gradient, no weight gradient, and hands
    the placeholders (_Defer) a (the rows), the output gradient and, for
    the gate multiply, the expert ids."""

    @staticmethod
    def forward(ctx, a, w, offs, da, dg, did, ids):
        ctx.save_for_backward(a, w, offs, ids)
        ctx.has = (da is not None, did is not None)
        return torch._grouped_mm(a, w, offs=offs)

    @staticmethod
    def backward(ctx, g):
        a, w, offs, ids = ctx.saved_tensors
        ga = torch._grouped_mm(g, w.transpose(-2, -1), offs=offs)
        return (ga, None, None, a if ctx.has[0] else None, g,
                ids.float() if ctx.has[1] else None, None)


class Bank(nn.Module):
    """n SwiGLU experts and a router. Each expert matrix is stored as ONE
    stacked tensor (n, out, in): a grouped matmul reads it with no per-step
    copy, and expert e's weights are the slices [e] (one file to stream).
    Same math per expert as a dense block's MLP; init as nn.Linear's, with
    the down projection at zero (a fresh bank writes nothing)."""

    def __init__(self, H, n, ff, k):
        super().__init__()
        assert 1 <= k <= n
        self.n, self.k = n, k
        self.router = nn.Linear(H, n)
        nn.init.normal_(self.router.weight, std=0.02)
        nn.init.zeros_(self.router.bias)
        b = 1 / math.sqrt(H)
        self.w1 = nn.Parameter(torch.empty(n, ff, H).uniform_(-b, b))
        self.b1 = nn.Parameter(torch.empty(n, ff).uniform_(-b, b))
        self.wg = nn.Parameter(torch.empty(n, ff, H).uniform_(-b, b))
        self.bg = nn.Parameter(torch.empty(n, ff).uniform_(-b, b))
        self.w2 = nn.Parameter(torch.zeros(n, H, ff))
        self.b2 = nn.Parameter(torch.zeros(n, H))
        # restriction test (loop_usage.py): a bool (n,) mask of the experts
        # the router may pick; None (always, in training) = all of them
        self.allowed = None

    def grouped_ok(self, x):
        return (GROUPED and x.device.type == "cuda"
                and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16)

    def cast(self):
        """The grouped path's bf16 weights: (gate, up, down) as (n, in, out)
        and the three biases."""
        dt = torch.bfloat16
        return tuple(t.to(dt).transpose(1, 2) for t in (self.wg, self.w1,
                                                       self.w2)) + tuple(
            t.to(dt) for t in (self.bg, self.b1, self.b2))

    def forward(self, u, wc=None, dmy=None):
        """u (..., H) -> (y (..., H), stats, picks (N, k)). wc: this bank's
        cast() made once by the caller (the grouped path then always runs;
        that is also how the CPU check exercises it). Router
        probabilities p over all n experts; the top k run; their weights
        are p rescaled to sum to 1 (k = 1: p / p.detach(), exactly 1 but
        the router keeps its gradient). stats = (picks per expert, sum of
        p over rows, rows), pooled by the caller into the balance loss."""
        sh = u.shape
        x = u.reshape(-1, sh[-1])
        N = x.shape[0]
        s = self.router(x).float()
        if self.allowed is not None:
            s = s.masked_fill(~self.allowed, float("-inf"))
        p = torch.softmax(s, -1)                                 # (N, n)
        pk, e = p.topk(self.k, -1)                               # (N, k)
        w = pk / (pk.detach() if self.k == 1 else pk.sum(-1, keepdim=True))
        ef = e.reshape(-1)                                       # (N*k,)
        # fixed-size count (bincount's output size depends on the data,
        # which torch.compile cannot trace)
        counts = torch.zeros(self.n, dtype=torch.long, device=x.device
                             ).scatter_add_(0, ef, torch.ones_like(ef))
        order = torch.argsort(ef, stable=True)
        xs = x[order // self.k]                  # each pick's input row
        if wc is not None or self.grouped_ok(x):
            ys = self._grouped(xs, ef[order], counts, wc or self.cast(), dmy)
        else:
            ys = self._split(xs, counts)
        y = torch.empty_like(ys).index_copy(0, order, ys)        # unsort
        y = (y.view(N, self.k, -1) * w.to(y.dtype)[..., None]).sum(1)
        return y.view(*sh[:-1], -1), (counts.float(), p.sum(0), N), e

    @torch.compiler.disable
    def _split(self, xs, counts):
        """Reference path (CPU, fp32 eval): one expert at a time."""
        outs = []
        for j, c in enumerate(xs.split(counts.tolist())):
            if c.shape[0]:
                h = (F.silu(F.linear(c, self.wg[j], self.bg[j]))
                     * F.linear(c, self.w1[j], self.b1[j]))
                outs.append(F.linear(h, self.w2[j], self.b2[j]))
        return torch.cat(outs)

    def _grouped(self, xs, es, counts, wc, dmy=None):
        """bf16: every expert in one grouped matmul per matrix. dmy: this
        round's _Defer placeholders (the fused weight gradient)."""
        wg, w1, w2, bg, b1, b2 = wc
        offs = counts.cumsum(0).to(torch.int32)
        xs = xs.to(torch.bfloat16)
        if dmy is not None:
            dx, dgg, dgu, dh, dgd, did = dmy
            g = _DMM.apply(xs, wg, offs, dx, dgg, did, es) + bg[es]
            u = _DMM.apply(xs, w1, offs, None, dgu, None, es) + b1[es]
            h = F.silu(g) * u
            return _DMM.apply(h, w2, offs, dh, dgd, None, es) + b2[es]

        def mm(a, wt, bt):
            return torch._grouped_mm(a, wt, offs=offs) + bt[es]
        h = F.silu(mm(xs, wg, bg)) * mm(xs, w1, b1)
        return mm(h, w2, b2)


def balance(stats, n):
    """Switch balance loss over ALL picks a bank made this forward (pooled
    over the rounds that share it): n x sum_e (share of picks to e) x (mean
    router probability of e). 1.0 when both are uniform, n when one expert
    takes everything; only the probability factor carries gradient.
    Returns (loss, share of picks per expert)."""
    c = sum(s[0] for s in stats)
    p = sum(s[1] for s in stats)
    rows = sum(s[2] for s in stats)
    f = c / c.sum()
    return n * (f * (p / rows)).sum(), f


class LoopModel(TokenModel):
    def __init__(self, V, E, H, win, slots=8, *, rounds=6, bank=128,
                 bank_k=2, bank_ff=1280, share=True, **kw):
        """bank = experts PER BANK (share=False: each round's own bank, so
        the standard-MoE variant passes 128 // rounds = 21)."""
        bad = [k for k in UNSUPPORTED if kw.get(k) not in (None, 0, False, "",
                                                           -1)]
        assert not bad, f"LoopModel does not support {bad}"
        assert kw.get("swiglu"), "the bank's experts are SwiGLU"
        kw.pop("blocks", None)
        super().__init__(V, E, H, win, slots, blocks=2, **kw)
        self.rounds, self.share = rounds, share
        self.moe = bank                     # makes forward() collect aux
        n = 1 if share else rounds
        Norm = nn.RMSNorm if kw.get("rmsnorm") else nn.LayerNorm
        self.cores = nn.ModuleList(
            Block(H, win, kw.get("block_heads", 4), kw.get("dq", 32),
                  kw.get("ff_mult", 2), True, kw.get("nope_heads", 0),
                  kw.get("canon", False), kw.get("rmsnorm", False),
                  kw.get("qk_norm", False), kw.get("vres", False),
                  kw.get("vres_learn", False), kw.get("sandwich", False),
                  kw.get("init_scale", 0.0), no_mlp=True,
                  canon_k=kw.get("canon_k", 3),
                  attn_gate=kw.get("attn_gate", False),
                  gate_heads=kw.get("attn_gate_heads", False),
                  conv_abc=kw.get("conv_abc", False))
            for _ in range(n))
        self.bnorm = nn.ModuleList(Norm(H) for _ in range(n))
        self.banks = nn.ModuleList(Bank(H, bank, bank_ff, bank_k)
                                   for _ in range(n))
        self.rva = nn.Parameter(torch.zeros(rounds, H))
        self.rvb = nn.Parameter(torch.zeros(rounds, H))
        self.record, self.round_picks = False, []

    def trunk(self, h, mask, lags, vt, qt, aux):
        pre, coda = self.blocks
        h, v1 = pre(h, None, mask, lags)
        stats = [[] for _ in self.banks]
        # self.record (False in training: no side effects in the compiled
        # graph): keep each round's (B*T, k) expert ids in round_picks
        picks = []
        wcs = [(_cast_eager(bk) if CAST_EAGER else bk.cast())
               if CAST_ONCE and bk.grouped_ok(h) else None
               for bk in self.banks]
        dmy = None
        if (FUSED_WGRAD and self.share and wcs[0] is not None
                and torch.is_grad_enabled()):
            bk = self.banks[0]
            P = h.shape[0] * h.shape[1] * bk.k
            dmy = _Defer.apply(*wcs[0][:3], self.rounds, P)
        for r in range(self.rounds):
            j = 0 if self.share else r
            h, _ = self.cores[j](h, v1, mask, lags, rv=self.rva[r])
            u = self.bnorm[j](h) + self.rvb[r]
            y, st, e = self.banks[j](
                u, wcs[j], None if dmy is None else dmy[6 * r:6 * r + 6])
            h = h + y.to(h.dtype)
            stats[j].append(st)
            picks.append(e)
        if self.record:
            self.round_picks = [e.detach() for e in picks]
        h, _ = coda(h, v1, mask, lags)
        if aux is not None:
            for bk, st in zip(self.banks, stats):
                aux.append(balance(st, bk.n))
        return h, v1


# TokenModel's positional parameters after (V, E, H, win, slots, blocks)
_TM_ARGS = ("block_heads", "dq", "ff_mult", "swiglu", "nope_heads", "canon",
            "loop_gate", "tie", "rmsnorm", "qk_norm", "vres", "softcap",
            "ff_profile", "vres_learn", "sandwich", "half_gate", "init_scale",
            "relu2", "drop_attn", "drop_mlp", "embed_skip")


def builder(rounds, bank, bank_k, bank_ff, share):
    """A constructor with TokenModel's signature that builds a LoopModel,
    so the trainer and test_token_model.load_model keep one call each
    (the dense block count is ignored: prelude + coda are fixed)."""
    def make(V, E, H, win, slots=8, blocks=None, *a, **kw):
        kw.update(zip(_TM_ARGS, a))
        return LoopModel(V, E, H, win, slots, rounds=rounds, bank=bank,
                         bank_k=bank_k, bank_ff=bank_ff, share=share, **kw)
    return make
