"""Bit-level language model: vocabulary 2, our own character code, no UTF-8.

Every character of the TinyStories alphabet (68 symbols, id 0 = story
separator) gets a bit pattern from OUR table, the model predicts the text one
bit at a time, and generated bits are decoded back to characters with the
same table. Two codes:

    fixed    every character ceil(log2 68) = 7 bits
    huffman  frequent characters short, rare ones long (prefix-free, so a bit
             stream decodes unambiguously from any character boundary)

and the character model itself (vocab 68) as the baseline. Same network
(build_token_model.TokenModel), same characters per step, same wall clock
(--minutes: steps 30-130 are timed and the run length is set from them,
before warmup ends). Score: nats per CHARACTER for every arm. For a bit
model a character's loss is the sum of its bits' losses, so the numbers are
directly comparable.

    python build_bit_model.py --code char    --minutes 20
    python build_bit_model.py --code fixed   --minutes 20
    python build_bit_model.py --code huffman --minutes 20
"""
import argparse
import heapq
import json
import math
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from build_token_model import Block, TokenModel, adamw_param_groups

DATA = "stories_data/char_big"
EC_FROM, EC_TO = 30, 130


def build_codes(kind, counts):
    """-> list of bit tuples, one per character id."""
    V = len(counts)
    if kind == "fixed":
        w = math.ceil(math.log2(V))
        return [tuple((i >> (w - 1 - b)) & 1 for b in range(w))
                for i in range(V)]
    # Huffman: repeatedly merge the two least frequent subtrees; a
    # character's code is its path from the root (0 = left, 1 = right).
    # Unseen characters get count 1 so every id still has a code.
    heap = [(max(int(c), 1), i, (i,)) for i, c in enumerate(counts)]
    heapq.heapify(heap)
    codes = {i: () for i in range(V)}
    tie = V
    while len(heap) > 1:
        c1, _, s1 = heapq.heappop(heap)
        c2, _, s2 = heapq.heappop(heap)
        for i in s1:
            codes[i] = (0,) + codes[i]
        for i in s2:
            codes[i] = (1,) + codes[i]
        heapq.heappush(heap, (c1 + c2, tie, s1 + s2))
        tie += 1
    return [codes[i] for i in range(V)]


class Coder:
    """Character ids <-> bits on the device, with each bit's share of its
    character (1 / code length), which turns summed bit losses into
    per-character losses."""

    def __init__(self, codes, dev):
        self.codes = codes
        L = max(len(c) for c in codes)
        tab = torch.zeros(len(codes), L, dtype=torch.long)
        for i, c in enumerate(codes):
            tab[i, :len(c)] = torch.tensor(c)
        self.tab = tab.to(dev)
        self.len = torch.tensor([len(c) for c in codes], device=dev)
        self.min_len = int(self.len.min())
        self.decode_map = {c: i for i, c in enumerate(codes)}
        assert len(self.decode_map) == len(codes), "codes must be distinct"

    def expand(self, ch):
        """ch (B, C) char ids -> bits (B, C*L) left-packed, char weight per
        bit, and the number of valid bits per row."""
        B, C = ch.shape
        L = self.tab.shape[1]
        ln = self.len[ch]                                       # (B, C)
        mask = (torch.arange(L, device=ch.device) < ln.unsqueeze(-1))
        mask = mask.reshape(B, C * L)
        bits_all = self.tab[ch].reshape(B, C * L)
        w_all = (1.0 / ln.float()).unsqueeze(-1).expand(B, C, L).reshape(B, -1)
        # valid bits go to their packed rank; invalid ones to a spare last
        # column that is cut off (so they can never overwrite a real bit)
        rank = mask.long().cumsum(1) - 1
        rank = torch.where(mask, rank, torch.full_like(rank, C * L))
        bits = torch.zeros(B, C * L + 1, dtype=bits_all.dtype,
                           device=ch.device).scatter_(1, rank, bits_all)
        w = torch.zeros(B, C * L + 1, device=ch.device).scatter_(1, rank,
                                                                 w_all)
        return bits[:, :-1], w[:, :-1], mask.sum(1)

    def decode(self, bits):
        """Bits -> char ids. A pattern that reaches the longest code length
        without matching (the fixed code leaves 60 of its 128 patterns
        unused) decodes to -1 and decoding restarts at the next bit."""
        out, cur = [], ()
        L = self.tab.shape[1]
        for b in bits:
            cur = cur + (int(b),)
            if cur in self.decode_map:
                out.append(self.decode_map[cur])
                cur = ()
            elif len(cur) >= L:
                out.append(-1)
                cur = ()
        return out


PAUSE = 2   # the "not sure" symbol t (vocab 0, 1, t)


def insert_t(bits, m):
    """bits (B, L); m (B, L) bool: put a t right BEFORE every bit where m.
    -> (seq (B, 2L) with -1 in unused tail slots, pos (B, L) = where each
    original bit landed)."""
    B, L = bits.shape
    width = 1 + m.long()
    pos = width.cumsum(1) - width                 # slot start of each bit
    out = torch.full((B, 2 * L + 1), -1, dtype=bits.dtype, device=bits.device)
    out.scatter_(1, pos, torch.where(m, torch.full_like(bits, PAUSE), bits))
    pos2 = torch.where(m, pos + 1, torch.full_like(pos, 2 * L))  # spare col
    out.scatter_(1, pos2, torch.where(m, bits, out.gather(1, pos2)))
    return out[:, :2 * L], pos + m.long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", choices=["char", "fixed", "huffman"],
                    required=True)
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--ctx-chars", type=int, default=256,
                    help="context per window, in characters")
    ap.add_argument("--batch-windows", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.004)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-chars", type=int, default=200_000)
    ap.add_argument("--two-heads", action="store_true",
                    help="same as --branch-heads 1")
    ap.add_argument("--branch-heads", type=int, default=0,
                    help="K > 0: block N is replaced by a CHAIN of K "
                         "branch blocks. Blocks 1..N-1 feed head A (bit "
                         "t+1); branch k reads the previous state PLUS the "
                         "bit at t+k and feeds a head for bit t+k+1; loss = "
                         "sum of all heads")
    ap.add_argument("--self-fix", action="store_true",
                    help="(2026-10-08) every branch also outputs "
                         "a flag 'the bit I was fed is wrong'; trained on "
                         "the chain's OWN sampled bits; generation rolls "
                         "back at the first raised flag, no verify pass")
    ap.add_argument("--flag-threshold", type=float, default=0.5)
    ap.add_argument("--branch-ff", type=float, default=4.0,
                    help="MLP width multiplier of the branch blocks (1.5 "
                         "with K=2 splits block N's size between them)")
    ap.add_argument("--pause-rate", type=float, default=0.0,
                    help="(2026-10-09) vocab 0/1/t: in training a "
                         "t is inserted before this share of bits at random, "
                         "never as a target (no loss where the next symbol is "
                         "t); the position after t predicts the true bit. At "
                         "generation the model writes t instead of a bit when "
                         "its top bit probability is under --pause-thr; the "
                         "decoder skips every t")
    ap.add_argument("--pause-thr", default="0.6,0.75,0.9",
                    help="thresholds scored by the t eval; the first one is "
                         "used for generation")
    ap.add_argument("--steps", type=int, default=0,
                    help="fixed step count instead of --minutes")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = args.device

    itos = json.load(open(f"{DATA}_meta.json"))["itos"]
    train = np.load(f"{DATA}_train.npy", mmap_mode="r")
    val = np.load(f"{DATA}_val.npy")[:args.eval_chars]
    counts = np.bincount(np.asarray(train[:50_000_000]), minlength=len(itos))

    if args.code == "char":
        V, coder, avg_len = len(itos), None, 1.0
        T = args.ctx_chars
    else:
        coder = Coder(build_codes(args.code, counts), dev)
        V = 2
        avg_len = float((counts * coder.len.cpu().numpy()).sum()
                        / counts.sum())
        T = round(args.ctx_chars * avg_len)
        print(f"{args.code} code: {avg_len:.3f} bits/char on average, "
              f"lengths {int(coder.len.min())}-{int(coder.len.max())}; "
              f"e.g. ' '={''.join(map(str, coder.codes[1]))} "
              f"'e'={''.join(map(str, coder.codes[2]))} "
              f"'Q'={''.join(map(str, coder.codes[itos.index('Q')]))}")

    K = args.branch_heads or (1 if args.two_heads else 0)
    assert not K or coder is not None, "branch heads are for the bit arms"
    pz = args.pause_rate > 0
    assert not pz or (coder is not None and not K), \
        "--pause-rate: bit arm, head A only (start with head A)"
    if pz:
        V = 3
    model = TokenModel(V, args.hidden, args.hidden, T, args.slots,
                       args.blocks - (1 if K else 0), args.heads, 32, 4,
                       swiglu=True, nope_heads=1, canon=True, tie=True,
                       qk_norm=True, vres=True).to(dev)
    groups = adamw_param_groups(model, wd=0.1)
    branches = torch.nn.ModuleList()
    for k in range(K):
        # branch k: the same Block (zero-init output rows, so its head
        # starts as a copy of the previous head); the bit at t+k+1 enters
        # through its embedding row times P_k (H x H, zero init, so it is
        # learned in). DeepSeek-V3's multi-token modules chain the same
        # way, with a concat + projection instead of a sum.
        b = Block(args.hidden, T, args.heads, 32, args.branch_ff,
                  swiglu=True, nope_heads=1, canon=True, qk_norm=True,
                  vres=True)
        b.nxt = torch.nn.Linear(args.hidden, args.hidden, bias=False)
        torch.nn.init.zeros_(b.nxt.weight)
        if args.self_fix:
            # flag: one number per position, sigmoid = P(the bit this
            # branch was fed is wrong)
            b.flag = torch.nn.Linear(args.hidden, 1)
        branches.append(b)
    if K:
        branches.to(dev)
        model.branches = branches
        mat = [p for n, p in branches.named_parameters()
               if p.ndim == 2 and ".cv." not in "." + n]
        rest = [p for n, p in branches.named_parameters()
                if not (p.ndim == 2 and ".cv." not in "." + n)]
        for g in groups:
            if g["name"] == "matrix":
                g["params"] += mat
            if g["name"] == "scalar":
                g["params"] += rest
        model.return_h = True
    names = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:K + 1]
    n_par = sum(p.numel() for p in model.parameters())
    n_br = sum(p.numel() for p in branches.parameters())
    print(f"arm {args.code}{f' heads {names}' if K else ''}: vocab {V}, "
          f"window {T} positions (~{args.ctx_chars} chars), {n_par:,} "
          f"params" + (f" ({n_br:,} in {K} branch block(s), ff "
                       f"{args.branch_ff})" if K else ""), flush=True)
    opt = torch.optim.AdamW(groups, lr=args.lr)

    fix = args.self_fix
    assert not fix or K, "--self-fix needs --branch-heads"

    def fwd_sampled(x, ys):
        """--self-fix training/eval chain: each branch is fed the bit the
        PREVIOUS head sampled (no gradient through the sample). Returns
        head logits, flag logits, and flag targets (fed bit != true bit)."""
        h = model(x)
        outs, flags, ftgt, g = [model.head(h)], [], [], h
        for k, b in enumerate(branches):
            with torch.no_grad():
                p1 = F.softmax(outs[-1].float(), -1)[..., 1]
                fed = torch.bernoulli(p1).long()
            g = b(g + b.nxt(model.emb(fed)))[0]
            outs.append(model.head(g))
            flags.append(b.flag(g).squeeze(-1))
            ftgt.append((fed != ys[k]).float())
        return outs, flags, ftgt

    def fwd(x, nxts=()):
        """-> logits per head. nxts[k] = the bit at t+k+1 for every
        position (true bits in training/eval; at generation the window's
        own bits plus the bits sampled this pass)."""
        if not K:
            return (model(x),)
        h = model(x)
        outs, g = [model.head(h)], h
        for b, nx in zip(branches, nxts):
            g = b(g + b.nxt(model.emb(nx)))[0]
            outs.append(model.head(g))
        return outs

    train_t = torch.from_numpy(np.asarray(train).astype(np.int64))
    val_t = torch.from_numpy(val.astype(np.int64)).to(dev)
    # chars to read per window: enough that even all-shortest codes cover T+1
    C = T + 1 if coder is None else (T + K + 1) // coder.min_len + 2

    def batch():
        s = torch.randint(0, len(train_t) - C - 1, (args.batch_windows,))
        ch = train_t[s.unsqueeze(1) + torch.arange(C)].to(dev)
        if coder is None:
            return ch[:, :-1], [ch[:, 1:]]
        bits, _, _ = coder.expand(ch)
        if pz:
            m = torch.rand(bits.shape, device=dev) < args.pause_rate
            m[:, 0] = False
            seq, _ = insert_t(bits, m)
            y = seq[:, 1:T + 1].clone()
            y[y == PAUSE] = -100            # t is never a target
            return seq[:, :T], [y]
        return bits[:, :T], [bits[:, 1 + k:T + 1 + k] for k in range(K + 1)]

    # validation as one stream; w = each position's share of a character
    if coder is None:
        vstream, vw = val_t, torch.ones(len(val_t), device=dev)
    else:
        b, w, n = coder.expand(val_t.unsqueeze(0))
        vstream, vw = b[0, :int(n[0])], w[0, :int(n[0])]

    @torch.no_grad()
    def evaluate(skip=64):
        """nats/char per head: head k scored on bit t+k+1 (each bit
        weighted by its share of its own character)."""
        model.eval()
        nats, chars = [0.0] * (K + 1), [0.0] * (K + 1)
        starts = torch.arange(0, len(vstream) - T - K - 1, T - skip,
                              device=dev)
        for i in range(0, len(starts), 16):
            ix = starts[i:i + 16].unsqueeze(1) + torch.arange(T, device=dev)
            x = vstream[ix]
            with torch.autocast(dev, dtype=torch.bfloat16):
                outs = fwd(x, [vstream[ix + 1 + k] for k in range(K)])
            for k, lg in enumerate(outs):
                y, w = vstream[ix + 1 + k], vw[ix + 1 + k]
                lg = lg[..., :2]           # bits only (t is never sampled)
                ce = F.cross_entropy(lg[:, skip:].float().reshape(-1, 2),
                                     y[:, skip:].reshape(-1),
                                     reduction="none")
                nats[k] += ce.sum().item()
                chars[k] += w[:, skip:].sum().item()
        model.train()
        return [n / c for n, c in zip(nats, chars)]

    @torch.no_grad()
    def flag_eval(skip=64, n_win=64):
        """On validation windows, run the SAMPLED chain and report, over all
        branches: how often the fed bit is wrong, and the flags' recall
        (wrong bits caught) and false-alarm rate (right bits flagged)."""
        model.eval()
        wrong = caught = right = alarms = 0.0
        starts = torch.arange(0, len(vstream) - T - K - 1, T - skip,
                              device=dev)[:n_win]
        for i in range(0, len(starts), 16):
            ix = starts[i:i + 16].unsqueeze(1) + torch.arange(T, device=dev)
            ys = [vstream[ix + 1 + k] for k in range(K + 1)]
            with torch.autocast(dev, dtype=torch.bfloat16):
                _, flags, ftgt = fwd_sampled(vstream[ix], ys)
            for f, t in zip(flags, ftgt):
                up = (torch.sigmoid(f.float()) > args.flag_threshold)[:, skip:]
                t = t[:, skip:].bool()
                wrong += t.sum().item(); right += (~t).sum().item()
                caught += (up & t).sum().item()
                alarms += (up & ~t).sum().item()
        model.train()
        return (f"  | fed bits wrong {wrong / (wrong + right):.3f}, flags "
                f"catch {caught / max(wrong, 1):.3f} of them, false alarm "
                f"{alarms / max(right, 1):.3f}")

    @torch.no_grad()
    def pause_eval(thr, skip=64):
        """Validation with t inserted where the model is unsure. Pass 1 on
        the plain bits gives each bit's top probability; every bit predicted
        with top probability < thr gets a t before it; pass 2 scores the
        true bits on that sequence. Both passes are scored on the SAME bits
        (those still inside the window after the insertions). Returns plain
        and with-t nats/char, the same two on the unsure bits only, and the
        share of bits that got a t (= extra positions)."""
        model.eval()
        a1 = a2 = u1 = u2 = wsum = n_bits = n_t = 0.0
        starts = torch.arange(0, len(vstream) - T - 1, T - skip, device=dev)
        for i in range(0, len(starts), 16):
            ix = starts[i:i + 16].unsqueeze(1) + torch.arange(T + 1, device=dev)
            b, w = vstream[ix], vw[ix]                       # (B, T+1)
            with torch.autocast(dev, dtype=torch.bfloat16):
                lp1 = F.log_softmax(model(b[:, :T])[..., :2].float(), -1)
            top = lp1.exp().max(-1).values                   # predicts b[:, 1:]
            m = torch.zeros_like(b, dtype=torch.bool)
            m[:, 1:] = top < thr
            seq, pos = insert_t(b, m)
            with torch.autocast(dev, dtype=torch.bfloat16):
                lp2 = F.log_softmax(model(seq[:, :T])[..., :2].float(), -1)
            j = torch.arange(1, T + 1, device=dev)
            ok = (pos[:, 1:] <= T - 1 + 1) & (pos[:, 1:] - 1 < T) & (j > skip)
            p2 = (pos[:, 1:] - 1).clamp(max=T - 1)
            l1 = -lp1.gather(-1, b[:, 1:].unsqueeze(-1)).squeeze(-1)
            l2 = -lp2.gather(1, p2.unsqueeze(-1).expand(-1, -1, 2)).gather(
                -1, b[:, 1:].unsqueeze(-1)).squeeze(-1)
            # nats are summed per bit; a bit's share of its character only
            # enters the character COUNT (as in evaluate())
            uu = m[:, 1:] & ok
            a1 += (l1 * ok).sum().item(); a2 += (l2 * ok).sum().item()
            u1 += (l1 * uu).sum().item(); u2 += (l2 * uu).sum().item()
            wsum += (w[:, 1:] * ok).sum().item()
            n_bits += ok.sum().item(); n_t += uu.sum().item()
        model.train()
        return (a1 / wsum, a2 / wsum, u1 / max(n_t, 1), u2 / max(n_t, 1),
                n_t / n_bits)

    total = 10 ** 9                       # set by the timing window below
    step, t_ec, t0 = 0, None, time.time()
    eval_time = 0.0
    while step <= total:
        if step < args.warmup:
            lr = args.lr * (step + 1) / args.warmup
        else:
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * (step - args.warmup)
                                               / max(1, total - args.warmup)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, ys = batch()
        with torch.autocast(dev, dtype=torch.bfloat16):
            if fix:
                outs, flags, ftgt = fwd_sampled(x, ys)
            else:
                outs = fwd(x, ys[:K])
        parts = [F.cross_entropy(lg.float().reshape(-1, V), t.reshape(-1),
                                 ignore_index=-100)
                 for lg, t in zip(outs, ys)]
        loss = sum(parts)
        if fix:
            fl = sum(F.binary_cross_entropy_with_logits(f.float(), t)
                     for f, t in zip(flags, ftgt))
            loss = loss + fl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (EC_FROM, EC_TO):
            torch.mps.synchronize() if dev == "mps" else None
            if step == EC_FROM:
                t_ec = time.time()
            else:
                ms = (time.time() - t_ec) * 1000 / (EC_TO - EC_FROM)
                # never below the timing window itself: a run slower than
                # the budget allows would otherwise end before its first
                # eval (128x11 Huffman, 3.5 s/step, 2026-10-07)
                total = (args.steps or
                         max(args.warmup + 1, EC_TO + 1,
                             round(args.minutes * 60_000 / ms)))
                print(f"timing: {ms:.1f} ms/step -> {total} steps"
                      + ("" if args.steps else f" for {args.minutes} min"),
                      flush=True)
        if total < 10 ** 9 and (step % max(1, total // 4) == 0
                                or step == total):
            te = time.time()
            vc = evaluate()
            fx = flag_eval() if fix else ""
            if pz:
                for th in map(float, args.pause_thr.split(",")):
                    a1, a2, u1, u2, sh = pause_eval(th)
                    fx += (f"\n    t at p<{th}: {sh:.1%} of bits get a t | "
                           f"nats/char plain {a1:.4f} -> with t {a2:.4f} | "
                           f"unsure bits only (nats/bit) {u1:.4f} -> {u2:.4f}")
            eval_time += time.time() - te
            tr = "  ".join(f"{n} {p.item():.4f}"
                           for n, p in zip(names, parts))
            va = "  ".join(f"{n} {v:.4f}" for n, v in zip(names, vc))
            print(f"step {step:>6}  lr {lr:.5f}  train/pos {tr}  "
                  f"val nats/char {va}{fx}", flush=True)
        step += 1
    print(f"done: {total} steps, {time.time() - t0 - eval_time:.0f}s "
          f"training", flush=True)

    # sample: start from the separator, generate ~400 characters
    model.eval()
    if coder is None:
        seq = [0]
        with torch.no_grad():
            for _ in range(400):
                x = torch.tensor([seq[-T:]], device=dev)
                p = F.softmax(model(x)[0, -1].float() / 0.8, -1)
                seq.append(int(torch.multinomial(p, 1)))
        chars = seq[1:]
    else:
        def sample(lg):
            p = F.softmax(lg[0, -1].float() / 0.8, -1)
            return int(torch.multinomial(p, 1))

        def gen(per_pass):
            """per_pass bits from ONE trunk pass: head A samples bit t+1;
            each branch then gets the bits sampled so far and its head
            samples the next one."""
            seq, passes = list(coder.codes[0]), 0
            with torch.no_grad():
                while len(coder.decode(seq)) < 301 and len(seq) < 300 * 24:
                    win = seq[-T:]
                    x = torch.tensor([win], device=dev)
                    passes += 1
                    if not K:
                        seq.append(sample(model(x)))
                        continue
                    h = model(x)
                    new, g = [sample(model.head(h))], h
                    for k, b in enumerate(branches[:per_pass - 1]):
                        full = win + new
                        nx = torch.tensor([full[1 + k:1 + k + len(win)]],
                                          device=dev)
                        g = b(g + b.nxt(model.emb(nx)))[0]
                        new.append(sample(model.head(g)))
                    seq += new
            return coder.decode(seq)[1:], passes
        def gen_fix():
            """--self-fix generation: one pass drafts up to K+1 bits; the
            first branch whose flag says its fed bit is wrong cuts the draft
            there (that bit and everything after it are dropped). Head A's
            bit is always kept, so every pass makes progress."""
            seq, passes, kept, cuts = list(coder.codes[0]), 0, [], 0
            with torch.no_grad():
                while len(coder.decode(seq)) < 301 and len(seq) < 300 * 24:
                    win = seq[-T:]
                    x = torch.tensor([win], device=dev)
                    passes += 1
                    h = model(x)
                    new, g = [sample(model.head(h))], h
                    for k, b in enumerate(branches):
                        full = win + new
                        nx = torch.tensor([full[1 + k:1 + k + len(win)]],
                                          device=dev)
                        g = b(g + b.nxt(model.emb(nx)))[0]
                        if (torch.sigmoid(b.flag(g)[0, -1].float()).item()
                                > args.flag_threshold):
                            new = new[:max(k, 1)]
                            cuts += 1
                            break
                        new.append(sample(model.head(g)))
                    kept.append(len(new))
                    seq += new
            return coder.decode(seq)[1:], passes, seq, kept, cuts

        @torch.no_grad()
        def score(seq):
            """Head A's nats per character on a generated bit sequence (how
            likely the model itself finds the text, one bit at a time)."""
            bits = torch.tensor(seq, device=dev)
            nats, n = 0.0, 0
            for s0 in range(0, len(bits) - 1, T):
                x = bits[s0:s0 + T].unsqueeze(0)
                y = bits[s0 + 1:s0 + T + 1].unsqueeze(0)
                lg = model.head(model(x[:, :y.shape[1]])) if K else model(x)
                lg = lg[..., :2]
                nats += F.cross_entropy(lg[0, :y.shape[1]].float(), y[0],
                                        reduction="sum").item()
            return nats / max(1, len(coder.decode(seq)))

        if pz:
            thr = float(args.pause_thr.split(",")[0])

            def gen_pause(use_t, seed=7):
                """Head A, one symbol per pass. With use_t, a bit predicted
                with top probability < thr is replaced by a t (never two t
                in a row); the decoder skips every t."""
                torch.manual_seed(seed)
                seq, n_t = list(coder.codes[0]), 0
                with torch.no_grad():
                    while len([s for s in seq if s != PAUSE]) < 300 * 5 and \
                            len(coder.decode([s for s in seq if s != PAUSE])) < 301:
                        x = torch.tensor([seq[-T:]], device=dev)
                        p = F.softmax(model(x)[0, -1, :2].float(), -1)
                        if use_t and seq[-1] != PAUSE and p.max() < thr:
                            seq.append(PAUSE); n_t += 1
                            continue
                        p = F.softmax(p.log() / 0.8, -1)
                        seq.append(int(torch.multinomial(p, 1)))
                bits = [s for s in seq if s != PAUSE]
                return bits, n_t, len(seq)

            for use_t in (False, True):
                bits, n_t, n_pass = gen_pause(use_t)
                chars = coder.decode(bits)[1:]
                text = "".join("\n<SEP>\n" if c == 0 else "?" if c < 0
                               else itos[c] for c in chars)
                print(f"---- sample, {'WITH t (p<' + str(thr) + ')' if use_t else 'no t'}"
                      f": {len(chars)} chars, {n_t} t's, {n_pass} passes, "
                      f"head-A score {score(bits):.4f} nats/char ----\n"
                      + text + "\n----------------")
            modes = []
        else:
            modes = [1, K + 1] if fix else range(1, K + 2)
        runs = [(f"{k} bit(s) per pass", gen(k)) for k in modes]
        if fix:
            ch, ps, sq, kept, cuts = gen_fix()
            runs.append((f"SELF-FIX (avg {sum(kept) / len(kept):.2f} bits "
                         f"kept per pass, {cuts} cut(s))", (ch, ps)))
            fix_seq = sq
        for label, (chars, passes) in runs:
            text = "".join("\n<SEP>\n" if c == 0 else "?" if c < 0
                           else itos[c] for c in chars)
            print(f"---- sample, {label}: {len(chars)} chars in {passes} "
                  f"passes ----\n" + text + "\n----------------")
        if fix:
            # head-A score of each mode's text (re-generated to keep seqs)
            for label, per in (("1 bit/pass", 1), (f"{K + 1} bits/pass", K + 1)):
                torch.manual_seed(7)
                sq = list(coder.codes[0])
                with torch.no_grad():
                    while len(coder.decode(sq)) < 301 and len(sq) < 300 * 24:
                        win = sq[-T:]
                        h = model(torch.tensor([win], device=dev))
                        new, g = [sample(model.head(h))], h
                        for k, b in enumerate(branches[:per - 1]):
                            full = win + new
                            nx = torch.tensor([full[1 + k:1 + k + len(win)]],
                                              device=dev)
                            g = b(g + b.nxt(model.emb(nx)))[0]
                            new.append(sample(model.head(g)))
                        sq += new
                print(f"head-A score of generated text, {label}: "
                      f"{score(sq):.4f} nats/char")
            print(f"head-A score of generated text, self-fix: "
                  f"{score(fix_seq):.4f} nats/char")
        chars = None
    if chars is not None:
        text = "".join("\n<SEP>\n" if c == 0 else "?" if c < 0 else itos[c]
                       for c in chars)
        print("---- sample ----\n" + text + "\n----------------")
    if args.out:
        torch.save({"model": model.state_dict(), "code": args.code,
                    "codes": None if coder is None else coder.codes,
                    "itos": itos, "args": vars(args)}, args.out)


if __name__ == "__main__":
    main()
