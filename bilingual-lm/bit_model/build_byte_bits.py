"""Byte model with an 8-bit output head (2026-10-09).

No character table anywhere: the text is UTF-8 bytes. One position per
byte; the input vector is a linear map of the byte's 8 bits (as +-1), and
the output is 8 sigmoids, one per bit of the NEXT byte ("is this bit 1?"),
no softmax. Loss = the sum of the 8 bits' yes/no losses = nats per byte.
Decoding thresholds every sigmoid at 0.5.

Trunk = build_token_model.TokenModel blocks, the bit baseline's shape by
default (width 128, 14 blocks, 4 heads), final norm on. --minutes sets the
run length from the measured step time (steps 30-130), so a run matches
another one's wall clock.

    .venv/bin/python build_byte_bits.py --minutes 31.83 --out results/bytebits/run.pt
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from build_token_model import TokenModel, adamw_param_groups

DATA = "stories_data/char_big"
EC_FROM, EC_TO = 30, 130
SHIFT = torch.arange(7, -1, -1)                  # MSB first


def to_bytes(ids, itos):
    """Char-id stream -> UTF-8 byte stream (uint8)."""
    enc = [c.encode("utf-8") for c in itos]
    lens = np.array([len(b) for b in enc])
    flat = np.frombuffer(b"".join(enc), dtype=np.uint8)
    off = np.concatenate([[0], np.cumsum(lens)[:-1]])
    n = lens[ids]
    start = np.repeat(off[ids], n)
    within = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    return flat[start + within]


def byte_data(split):
    path = f"stories_data/bytes_{split}.npy"
    if not os.path.exists(path):
        itos = json.load(open(f"{DATA}_meta.json"))["itos"]
        ids = np.load(f"{DATA}_{split}.npy")
        out = np.empty(0, np.uint8)
        parts = [to_bytes(ids[i:i + 50_000_000], itos)
                 for i in range(0, len(ids), 50_000_000)]
        out = np.concatenate(parts)
        np.save(path, out)
    return np.load(path, mmap_mode="r")


def bits_of(b):
    """(...,) byte ids -> (..., 8) float bits, MSB first."""
    return ((b[..., None] >> SHIFT.to(b.device)) & 1).float()


# Hamming(12,8): code positions 1..12, check bits at 1, 2, 4, 8, data bits
# (MSB first) at the rest; check k is the parity of the data positions
# whose position number has bit k set.
_DPOS = [3, 5, 6, 7, 9, 10, 11, 12]
HAMMING = [[i for i, p in enumerate(_DPOS) if p >> k & 1] for k in range(4)]


def parity_sets(n_out):
    """The parity questions added to the 8 data bits: none (8 outputs),
    Hamming's 4 (12), or those 4 plus random subsets of 2+ data bits
    (seed 0) up to n_out, so every larger code contains the smaller."""
    if n_out == 8:
        return []
    sets = [tuple(s) for s in HAMMING]
    rng = np.random.default_rng(0)
    while len(sets) < n_out - 8:
        s = tuple(sorted(int(i) for i in
                         rng.choice(8, rng.integers(2, 9), replace=False)))
        if s not in sets:
            sets.append(s)
    return sets


def codebook(sets):
    """(256, 8 + len(sets)) float: each byte's data bits then its parities."""
    d = bits_of(torch.arange(256))
    par = [d[:, list(s)].sum(1) % 2 for s in sets]
    return torch.cat([d] + [p[:, None] for p in par], 1)


class BitEmbed(nn.Module):
    """The input side without a table: 8 bits (as +-1) -> H."""

    def __init__(self, H):
        super().__init__()
        self.proj = nn.Linear(8, H)

    def forward(self, x):
        return self.proj(bits_of(x) * 2 - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=256, help="window in bytes")
    ap.add_argument("--batch-windows", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=14)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--parities", default="",
                    help="explicit parity questions, data-bit indices 0-7 "
                         "MSB first, e.g. '1,4,5,6;1,3,4,6,7' (overrides "
                         "--outputs)")
    ap.add_argument("--outputs", type=int, default=8,
                    help="8 data bits, plus parity questions up to this "
                         "many independent sigmoids (12 = Hamming)")
    ap.add_argument("--ahead", type=int, default=1,
                    help="bytes predicted per position: the next K bytes, "
                         "each with the same code (K x outputs sigmoids, "
                         "equal weight); scores stay next-byte, bytes 2..K "
                         "are reported apart")
    ap.add_argument("--ahead-weight", type=float, default=None,
                    help="loss weight of bytes 2..K relative to the next "
                         "byte (loss = next + w x later, per position); "
                         "unset = all K bytes equal, averaged")
    ap.add_argument("--lr", type=float, default=0.004)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-bytes", type=int, default=100_000)
    ap.add_argument("--data", default="",
                    help="a build_bytes5.py directory (bytes_train.npy, "
                         "bytes_val.npy, meta.json): val is scored per "
                         "source and weighted by its share; default = the "
                         "TinyStories bytes")
    ap.add_argument("--gen", type=int, default=400)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile the trunk (Mac: 211 -> 124 ms/step, "
                         "bench_byte_bits.py; causal, same losses)")
    ap.add_argument("--fused-adam", action="store_true",
                    help="one fused AdamW kernel (optimizer 13.5 -> 2 ms)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev, T = args.device, args.ctx

    meta = None
    if args.data:
        train = np.load(f"{args.data}/bytes_train.npy", mmap_mode="r")
        val = torch.from_numpy(np.load(f"{args.data}/bytes_val.npy")
                               .astype(np.int64)).to(dev)
        meta = json.load(open(f"{args.data}/meta.json"))
    else:
        train = byte_data("train")
        val = torch.from_numpy(np.asarray(byte_data("val")[:args.eval_bytes],
                                          np.int64)).to(dev)
    # bytes that ever occur: a thresholded pattern outside this set is
    # not a byte of the training text at all
    seen = torch.zeros(256, dtype=torch.bool)
    seen[torch.from_numpy(np.unique(np.asarray(train[:50_000_000]))
                          .astype(np.int64))] = True
    seen = seen.to(dev)

    model = TokenModel(256, args.hidden, args.hidden, T, args.slots,
                       args.blocks, args.heads, 32, 4, swiglu=True,
                       nope_heads=1, canon=True, tie=False, qk_norm=True,
                       vres=True, final_norm=True)
    model.emb = BitEmbed(args.hidden)
    del model.fc2                       # no 256-row output table
    model.return_h = True
    sets = ([tuple(int(i) for i in g.split(",")) for g in
             args.parities.split(";")] if args.parities
            else parity_sets(args.outputs))
    args.outputs = 8 + len(sets)
    C = codebook(sets).to(dev)                    # (256, n_out)
    K = args.ahead
    head = nn.Linear(args.hidden, K * args.outputs)
    model.to(dev)
    head.to(dev)
    groups = adamw_param_groups(model, wd=0.1)
    groups.append({"params": list(head.parameters()), "weight_decay": 0.0,
                   "name": "head"})
    opt = torch.optim.AdamW(groups, lr=args.lr,
                            **({"fused": True} if args.fused_adam else {}))
    trunk = torch.compile(model) if args.compile else model
    n_par = (sum(p.numel() for p in model.parameters())
             + sum(p.numel() for p in head.parameters()))
    print(f"byte model, 8-bit output head: window {T} bytes, width "
          f"{args.hidden}, {args.blocks} blocks, {n_par:,} params, "
          f"{int(seen.sum())} distinct bytes in the data", flush=True)
    print(f"outputs: 8 data bits + {len(sets)} parity questions over data "
          f"bits {sets}", flush=True)

    def logits(x, eager=False):
        # evaluation runs the eager model: its many window counts would
        # each cost the compiled one a recompile
        with torch.autocast(dev, dtype=torch.bfloat16):
            z = head((model if eager else trunk)(x)).float()
        return z.unflatten(-1, (K, args.outputs))     # (B, T, K, n_out)

    def byte_logp(z):
        """log P(byte) for all 256 bytes: the product of every output's
        probability for that byte's codeword, normalized over the 256
        codewords. With 8 outputs the sum is already 1 (= the bit loss)."""
        lp = F.logsigmoid(z) @ C.T + F.logsigmoid(-z) @ (1 - C).T
        return F.log_softmax(lp, -1)

    @torch.no_grad()
    def evaluate(v=None, skip=64):
        """nats per byte and per character (a character = a byte that is
        not a UTF-8 continuation byte), byte and bit accuracy of threshold
        decoding, and the share of decoded bytes never seen in the data.
        nats = -log P(true byte) under byte_logp; byte right = the most
        likely byte (ok_thr: thresholding the 8 data bits alone)."""
        v = val if v is None else v
        model.eval()
        nats = n_b = n_c = ok_byte = ok_bit = unseen = ok_thr = dnats = 0.0
        ahead = [0.0] * (K - 1)              # nats of bytes 2..K
        starts = torch.arange(0, len(v) - T - K, T - skip, device=dev)
        for i in range(0, len(starts), 64):
            ix = starts[i:i + 64, None] + torch.arange(T, device=dev)
            x, y = v[ix], v[ix + 1][:, skip:]
            zk = logits(x, eager=True)[:, skip:]
            for k in range(1, K):
                yk = v[ix + 1 + k][:, skip:]
                ahead[k - 1] += -byte_logp(zk[..., k, :]).gather(
                    -1, yk[..., None]).sum().item()
            z = zk[..., 0, :]
            lp = byte_logp(z)
            nats += -lp.gather(-1, y[..., None]).sum().item()
            # the 8 data-bit outputs alone: a proper distribution over the
            # 256 bytes whatever the parity outputs do
            dnats += F.binary_cross_entropy_with_logits(
                z[..., :8], bits_of(y), reduction="sum").item()
            n_b += y.numel()
            n_c += ((y & 0xC0) != 0x80).sum().item()
            dec = lp.argmax(-1)
            ok_byte += (dec == y).sum().item()
            ok_bit += ((z > 0).float() == C[y]).sum().item()
            thr = ((z[..., :8] > 0).long() << SHIFT.to(dev)).sum(-1)
            ok_thr += (thr == y).sum().item()
            unseen += (~seen[dec]).sum().item()
        model.train()
        return (nats / n_b, nats / n_c, ok_byte / n_b,
                ok_bit / (C.shape[1] * n_b), unseen / n_b, ok_thr / n_b,
                dnats / n_c, *[a / n_c for a in ahead])

    def evaluate_sources():
        """corpus mode: every source's val scored apart; a group's numbers
        are its sources' weighted by train share, overall by all shares."""
        per = {}
        for m in meta["sources"]:
            r = evaluate(val[m["val_start"]:m["val_end"]])
            per[m["source"]] = (m["group"], m["share"], r)
        out = {}
        for g in ["all"] + sorted(meta["group_share"]):
            rows = [(sh, r) for gg, sh, r in per.values()
                    if g == "all" or gg == g]
            tot = sum(sh for sh, _ in rows)
            out[g] = [sum(sh * r[i] for sh, r in rows) / tot
                      for i in range(len(rows[0][1]))]
        return out

    def prompt_bytes(src=None):
        if src is None:
            return val[:128].tolist()
        m = next(m for m in meta["sources"] if m["source"] == src)
        return val[m["val_start"]:m["val_start"] + 128].tolist()

    @torch.no_grad()
    def generate(n, start):
        """Most-likely-byte decoding from 128 val bytes."""
        model.eval()
        seq = list(start)
        for _ in range(n):
            x = torch.tensor([seq[-T:]], device=dev)
            seq.append(int(byte_logp(logits(x, eager=True)[0, -1, 0])
                           .argmax()))
        model.train()
        return (bytes(seq[:128]).decode("utf-8", "replace"),
                bytes(seq[128:]).decode("utf-8", "replace"))

    train_t = torch.from_numpy(np.asarray(train, np.uint8))
    total, step, t_ec, t0, eval_time = 10 ** 9, 0, None, time.time(), 0.0
    while step <= total:
        if step < args.warmup:
            lr = args.lr * (step + 1) / args.warmup
        else:
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * (step - args.warmup)
                                               / max(1, total - args.warmup)))
        for g in opt.param_groups:
            g["lr"] = lr
        s = torch.randint(0, len(train_t) - T - K, (args.batch_windows,))
        w = train_t[s[:, None] + torch.arange(T + K)].long().to(dev)
        z = logits(w[:, :T])
        y = torch.stack([w[:, k:T + k] for k in range(1, K + 1)], -1)
        # every output its own yes/no loss (independent sigmoids), per
        # predicted byte
        if args.ahead_weight is None:
            loss = F.binary_cross_entropy_with_logits(
                z, C[y], reduction="sum") / y.numel()
        else:
            per = F.binary_cross_entropy_with_logits(
                z, C[y], reduction="none").sum(-1)            # (B, T, K)
            wts = torch.full((K,), args.ahead_weight, device=dev)
            wts[0] = 1.0
            loss = (per * wts).sum() / per[..., 0].numel()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(model.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        if step in (EC_FROM, EC_TO):
            if dev == "mps":
                torch.mps.synchronize()
            elif dev == "cuda":
                torch.cuda.synchronize()
            if step == EC_FROM:
                t_ec = time.time()
            else:
                ms = (time.time() - t_ec) * 1000 / (EC_TO - EC_FROM)
                total = (args.steps or max(args.warmup + 1, EC_TO + 1,
                                           round(args.minutes * 60_000 / ms)))
                print(f"timing: {ms:.1f} ms/step -> {total} steps"
                      + ("" if args.steps else f" for {args.minutes} min"),
                      flush=True)
        if total < 10 ** 9 and (step % max(1, total // 8) == 0
                                or step == total):
            te = time.time()
            res = evaluate_sources() if meta else {"all": evaluate()}
            nb, nc, ab, abit, un, at, dc, *ah = res["all"]
            eval_time += time.time() - te
            print(f"step {step:>6}  lr {lr:.5f}  train bit-loss/byte "
                  f"{loss.item():.4f}  val nats/byte {nb:.4f}  nats/char "
                  f"{nc:.4f}  data bits alone nats/char {dc:.4f}  "
                  f"byte right {ab:.2%} (data-bit threshold "
                  f"{at:.2%})  output right {abit:.2%}  unseen byte "
                  f"{un:.2%}" + ("  bytes 2.." + str(K) + " nats/char "
                                 + " ".join(f"{a:.4f}" for a in ah)
                                 if ah else ""), flush=True)
            if meta:
                print("  by group, nats/char (byte right): " + "  ".join(
                    f"{g} {r[1]:.4f} ({r[2]:.1%})" for g, r in res.items()
                    if g != "all"), flush=True)
        step += 1
    train_s = time.time() - t0 - eval_time
    print(f"done: {total} steps, {train_s:.0f}s training, "
          f"{total * args.batch_windows * T / train_s:,.0f} bytes/s",
          flush=True)
    for src in (["en_wiki", "tr_wiki"] if meta else [None]):
        prompt, cont = generate(args.gen, prompt_bytes(src))
        print(f"PROMPT ({src or 'val'}):", prompt,
              "\nMOST LIKELY BYTE DECODING:", cont, flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        torch.save({"model": model.state_dict(), "head": head.state_dict(),
                    "args": vars(args)}, args.out)
        print("saved", args.out)


if __name__ == "__main__":
    main()
