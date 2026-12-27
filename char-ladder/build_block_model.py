"""The champion character LM, and nothing else.

This is build_avg_model.py with every losing branch deleted and every measured
winner made the default. The ladder history (avg/hybrid/salient/scratch modes,
branch attention, the GRU and fast memories, the fc1b/fc1c funnel, attn2,
multi-mean, gradient clipping, amp) stays in build_avg_model.py so the 200+ old
checkpoints remain loadable; nothing here can load them and nothing there is
needed to train the champion.

Defaults reproduce N_LEANMAX (40k, merged5): two seeds 0.6314 / 0.6388,
statistically tied with the full model at 11.6% fewer parameters.

    emb 48, hidden 256, 4 blocks x 4 heads, dq 32, ff_mult 2
    8 recent slots, LayerNorm on the concat, RoPE (no att_dist table)
    warmup 500 then cosine, Adam lr 0.01, win 256, 32 windows/step

Chunked training (the Metal shmem leak resets on process exit):

    .venv/bin/python build_block_model.py --data merged5_data/char --seed 0 \
        --steps 10000 --start-step 0 --total-steps 40000 --out models/X_c1.pt
    ... then chunks 2-4 with --init-from the previous chunk.
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from build_charpos_model import CAP, story_positions
from prep_stories import load_corpus


def rope_tables(dq, T, device, base=10000.0):
    """Turn angles for RoPE. Row t, pair i is  t * base^(-2i/dq).

    dq numbers are read as dq/2 (x, y) PAIRS. Pair i turns at its own speed:
    pair 0 does a full circle every ~6 positions, the last pair every ~35,000.
    Fast pairs resolve fine local offsets, slow pairs survive long distances.

    Built on CPU in float64 then cast down, NOT computed in float32 on device:
    at position 299 the fastest pair's angle is 299 radians, and float32 holds
    that to only ~2e-5, which lands directly in every attention score.
    """
    inv = base ** (-torch.arange(0, dq, 2, dtype=torch.float64) / dq)
    ang = torch.outer(torch.arange(T, dtype=torch.float64), inv)     # (T, dq/2)
    return ang.cos().float().to(device), ang.sin().float().to(device)


def apply_rope(x, cos, sin):
    """Rotate every (x,y) pair of the last dimension by its position's angle.

    Rotation preserves length, so no content is lost. The payoff is in the dot
    product: (rotate q by m*w) . (rotate k by n*w) = q . (rotate k by (n-m)*w),
    the absolute positions cancel and only the DISTANCE survives, with no
    lookup table, no clamp, and no parameters.
    """
    Tn = x.shape[-2]
    c, s = cos[:Tn].view(1, 1, Tn, -1), sin[:Tn].view(1, 1, Tn, -1)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class Block(nn.Module):
    """The repeatable unit: same width in and out, so it stacks.

        x = x + attention(norm(x))
        x = x + mlp(norm(x))

    Pre-norm keeps the identity path clean; Wv and ff2 start at exactly zero,
    so a fresh stack of any depth is the identity at step 0 and each block
    grows in. Attention is keyed on the previous block's OUTPUT, which is what
    makes multi-hop retrieval possible at depth > 1.

    The MLP is relu by default. --swiglu swaps it for the gated form used by
    current LMs:  ff2( silu(gate(x)) * up(x) )  -- the up path carries content,
    the gate path decides per feature how much of it passes, and silu (a
    smooth relu, x*sigmoid(x)) keeps the gate differentiable everywhere. A
    swiglu MLP at the same ff_mult has 3 matrices instead of 2, so for a
    matched-parameter comparison shrink --ff-mult by a third.
    """

    def __init__(self, H, win, heads=4, dq=32, ff_mult=2, swiglu=False):
        super().__init__()
        assert H % heads == 0, "width must divide by head count"
        self.h, self.dq, self.T, self.swiglu = heads, dq, win, swiglu
        self.n1, self.n2 = nn.LayerNorm(H), nn.LayerNorm(H)
        self.Wq = nn.Linear(H, dq * heads)
        self.Wk = nn.Linear(H, dq * heads)
        self.Wv = nn.Linear(H, H)
        c, sn = rope_tables(dq, win, "cpu")
        self.register_buffer("rope_cos", c, persistent=False)
        self.register_buffer("rope_sin", sn, persistent=False)
        ff = ff_mult * H
        self.ff1 = nn.Linear(H, ff)
        if swiglu:
            self.ffg = nn.Linear(H, ff)
        self.ff2 = nn.Linear(ff, H)
        nn.init.zeros_(self.ff2.weight); nn.init.zeros_(self.ff2.bias)
        nn.init.zeros_(self.Wv.weight); nn.init.zeros_(self.Wv.bias)

    def attn(self, x):
        B, Tn, H = x.shape
        sp = lambda z, w: z.view(B, Tn, self.h, w).transpose(1, 2)
        q, k = sp(self.Wq(x), self.dq), sp(self.Wk(x), self.dq)
        v = sp(self.Wv(x), H // self.h)
        if self.rope_cos.shape[0] < Tn:            # generation can outrun win
            c, sn = rope_tables(self.dq, Tn, x.device)
            self.rope_cos, self.rope_sin = c, sn
        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)
        # fused causal attention. The legacy script scored this slower, but that
        # was branch attention, whose att_dist bias forced the unfused path;
        # bias-free block attention hits the fast path (verified identical to
        # the explicit mask/softmax to 1e-7, and 6% faster fwd+bwd on MPS)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True) \
            .transpose(1, 2).flatten(2)

    def mlp(self, x):
        if self.swiglu:
            return self.ff2(F.silu(self.ffg(x)) * self.ff1(x))
        return self.ff2(torch.relu(self.ff1(x)))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class BlockModel(nn.Module):
    """8 recent slots (+ optionally the story-position embedding) -> LayerNorm
    -> fc1 -> N blocks -> fc2. fc1 has NO relu: it is a linear adapter into
    the residual stream, the nonlinearity lives in the block MLPs.

    The slots are the surviving piece of the rung-2 MLP: a verbatim,
    order-preserving view of the immediate past, which block attention was
    measured unable to replace (removing them cost 0.22 even with 8 heads).

    pos_emb encodes ABSOLUTE story position capped at 67, so 92% of characters
    share one row; RoPE covers relative distance but not this. Whether it
    still earns its input columns is an open A/B (--no-pos-emb).
    """

    def __init__(self, V, E, H, n_pos, win, slots=8, blocks=4, block_heads=4,
                 dq=32, ff_mult=2, swiglu=False, no_pos_emb=False):
        super().__init__()
        self.K, self.T, self.no_pos_emb = slots, win, no_pos_emb
        self.emb = nn.Embedding(V, E)
        if not no_pos_emb:
            self.pos_emb = nn.Embedding(n_pos, E)
        in_dim = slots * E + (0 if no_pos_emb else E)
        self.lnorm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, H)
        self.blocks = nn.ModuleList(
            Block(H, win, block_heads, dq, ff_mult, swiglu)
            for _ in range(blocks))
        self.fc2 = nn.Linear(H, V)

    def forward(self, x, pos):                   # x (B,T) ids, pos (B,T) of targets
        e = self.emb(x)
        pad = F.pad(e, (0, 0, self.K - 1, 0))
        rec = pad.unfold(1, self.K, 1).permute(0, 1, 3, 2).flatten(2)   # (B,T,K*E)
        parts = [rec] if self.no_pos_emb else [rec, self.pos_emb(pos)]
        h = self.fc1(self.lnorm(torch.cat(parts, -1)))
        for b in self.blocks:
            h = b(h)
        return self.fc2(h)                       # (B,T,V)


def windows(ids_t, pos_t, starts, dev, T):
    """Slice B windows: inputs x[s..s+T-1], targets y = next char, pos of targets.
    ids/pos live on the GPU in their smallest dtype and are cast to int64 per
    window -- int64 storage for 500M chars cost 5 GB and corrupted MPS."""
    r = torch.arange(T, device=dev)
    ix = starts.view(-1, 1) + r
    return ids_t[ix].long(), ids_t[ix + 1].long(), pos_t[ix + 1].long()


def evaluate(model, ids_t, pos_t, dev, T, skip=64, batch=64):
    """Score every position with at least `skip` chars of real context."""
    model.eval()
    tot, n = 0.0, 0
    starts_all = torch.arange(0, len(ids_t) - T - 1, T - 64, device=dev)
    with torch.no_grad():
        for s in range(0, len(starts_all), batch):
            x, y, p = windows(ids_t, pos_t, starts_all[s:s + batch], dev, T)
            logits = model(x, p)[:, skip:]
            tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   y[:, skip:].reshape(-1), reduction="sum").item()
            n += y[:, skip:].numel()
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", type=int, default=48)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--block-heads", type=int, default=4)
    ap.add_argument("--dq", type=int, default=32,
                    help="query/key width per head inside the blocks")
    ap.add_argument("--ff-mult", type=int, default=2,
                    help="block MLP expansion: ff1 maps H -> ff_mult*H. The "
                         "literature default is 4; ours has never been swept")
    ap.add_argument("--swiglu", action="store_true",
                    help="gated MLP in the blocks instead of relu (see Block "
                         "docstring); 3 matrices per MLP instead of 2, so drop "
                         "--ff-mult by a third for a matched-parameter A/B")
    ap.add_argument("--slots", type=int, default=8,
                    help="recent characters concatenated into the head input "
                         "(8 confirmed at 40k/2 seeds; 16 was never better)")
    ap.add_argument("--no-pos-emb", action="store_true",
                    help="drop the story-position embedding. RoPE does NOT "
                         "cover it (relative-in-window vs absolute-in-story), "
                         "but 92%% of chars share its cap row -- needs the "
                         "standard 40k two-seed check before becoming default")
    ap.add_argument("--win", type=int, default=256,
                    help="window length (512/1024 measured WORSE at 2k, n=3)")
    ap.add_argument("--pos-cap", type=int, default=CAP,
                    help="positions beyond this share one bucket")
    ap.add_argument("--warmup", type=int, default=500,
                    help="linear lr ramp before the cosine. +0.0424 at 40k, "
                         "5.7x the noise floor, the project's clearest win. "
                         "Counted on the GLOBAL step so chunked resume does "
                         "not restart it, unless optimiser state was lost")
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
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--eval-every", type=int, default=0,
                    help="evaluate every N steps (0 = 4 times per run)")
    ap.add_argument("--eval-chars", type=int, default=500_000)
    ap.add_argument("--log-gnorm", action="store_true",
                    help="report gradient-norm stats per eval line (~7%%/step). "
                         "No clipping exists here: it reversed sign at 40k "
                         "(-0.0087) and was rejected")
    ap.add_argument("--amp", action="store_true",
                    help="train matmuls in float16 with a gradient scaler "
                         "(weights and eval stay float32). Rejected in the old "
                         "architecture because the memory scan chained "
                         "multiplications in fp16 (-0.057); the scan is gone, "
                         "so this is an open retest")
    ap.add_argument("--data", default="merged5_data/char")
    ap.add_argument("--device", default="auto",
                    choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    E, H, T = args.emb, args.hidden, args.win

    if args.device == "auto":
        dev = ("cuda" if torch.cuda.is_available()
               else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = args.device
    torch.manual_seed(args.seed)
    train, val, itos = load_corpus(args.data)
    V, n_pos = len(itos), args.pos_cap + 1
    pos_np = story_positions(train, args.pos_cap).astype(np.int16)
    pos_va = story_positions(val, args.pos_cap).astype(np.int16)

    model = BlockModel(V, E, H, n_pos, T, args.slots, args.blocks,
                       args.block_heads, args.dq, args.ff_mult, args.swiglu,
                       args.no_pos_emb).to(dev)
    _optstate = None
    if args.init_from:
        ck = torch.load(args.init_from, weights_only=True, map_location="cpu")
        model.load_state_dict(ck["model"])
        _optstate = ck.get("opt")
    n_par = sum(p.numel() for p in model.parameters())
    print(f"corpus {args.data}: {len(train):,} chars   E {E}, H {H}, "
          f"{args.blocks} blocks x {args.block_heads} heads, win {T}, "
          f"slots {args.slots}: {n_par:,} parameters")

    to = lambda a: torch.from_numpy(a).to(dev)
    ids_t, pos_t = to(train), to(pos_np)
    idv_t, posv_t = to(val), to(pos_va)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, fused=(dev != "cpu"))
    amp = args.amp and dev != "cpu"
    scaler = torch.amp.GradScaler(dev, enabled=amp)
    if _optstate is not None:
        try:
            opt.load_state_dict(_optstate)
            print("optimiser state resumed")
        except Exception as ex:
            print(f"optimiser state NOT resumed ({type(ex).__name__}); "
                  "momentum restarts")
            _optstate = None
    gnorms = []
    t0 = time.time()
    # A chunk that resumed Adam's momentum is mid-training, so warmup must not
    # fire again; a chunk that could not resume it has m=v=0 like a fresh run.
    warm_from = args.start_step if (args.init_from and _optstate is None) else 0
    for step in range(args.steps + 1):
        gstep, gtotal = args.start_step + step, args.total_steps or args.steps
        wstep, warm = gstep - warm_from, args.warmup
        if warm and wstep < warm:                  # linear ramp 0 -> args.lr
            lr = args.lr * (wstep + 1) / warm
        else:
            # kept as pi*x/y, NOT pi*(x/y): the reassociation shifts the result
            # by one ULP and old runs stop reproducing exactly
            done = min(gstep - warm, gtotal - warm)
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * max(0, done)
                                               / max(1, gtotal - warm)))
        for g in opt.param_groups:
            g["lr"] = lr
        starts = torch.randint(0, len(ids_t) - T - 1, (args.batch_windows,),
                               device=dev)
        x, y, p = windows(ids_t, pos_t, starts, dev, T)
        with torch.autocast(dev, dtype=torch.float16, enabled=amp):
            logits = model(x, p)
            loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if args.log_gnorm:
            if amp:                 # norms must be measured on TRUE gradients
                scaler.unscale_(opt)
            # measure without clipping; kept as a tensor to avoid a GPU sync
            gnorms.append(nn.utils.clip_grad_norm_(model.parameters(),
                                                   float("inf")))
        scaler.step(opt)
        scaler.update()
        every = args.eval_every or max(1, args.steps // 4)
        if step % every == 0 or step == args.steps:
            if dev == "mps":
                torch.mps.empty_cache()
            nv = args.eval_chars
            va = evaluate(model, idv_t[:nv], posv_t[:nv], dev, T)
            gtag = ""
            if gnorms:
                g_ = torch.stack(gnorms).float()
                gtag = f"  |g| med {g_.median().item():.3f} max {g_.max().item():.3f}"
                gnorms.clear()
            # min() keeps the report printable when a diverged run sends val
            # past exp()'s float range instead of dying on the format line
            print(f"step {step:>6}  lr {lr:8.5f}  train {loss.item():.4f}  "
                  f"val {va:.4f}  ppl {math.exp(min(va, 700)):.2f}{gtag}")
            if not (math.isfinite(va) and loss.item() > 1e-6):
                raise SystemExit("loss collapsed to 0/nan: GPU compute failure "
                                 "(MPS OOM corrupts silently) -- run aborted, "
                                 "nothing saved")
    print(f"{args.steps} steps in {time.time() - t0:.1f}s")

    xtag = (("_np" if args.no_pos_emb else "")
            + ("_amp" if args.amp else "")
            + ("_sg" if args.swiglu else "")
            + (f"_ff{args.ff_mult}" if args.ff_mult != 2 else "")
            + (f"_k{args.slots}" if args.slots != 8 else "")
            + (f"_w{T}" if T != 256 else "")
            + (f"_p{args.pos_cap}" if args.pos_cap != CAP else ""))
    out = Path(args.out or f"models/block_e{E}_h{H}_b{args.blocks}"
                           f"x{args.block_heads}{xtag}.pt")
    out.parent.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                "V": V, "E": E, "H": H, "n_pos": n_pos, "win": T,
                "pos_cap": args.pos_cap, "slots": args.slots,
                "blocks": args.blocks, "block_heads": args.block_heads,
                "dq": args.dq, "ff_mult": args.ff_mult,
                "swiglu": args.swiglu, "no_pos_emb": args.no_pos_emb,
                "amp": args.amp, "warmup": args.warmup, "data": args.data,
                "steps": args.steps}, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
