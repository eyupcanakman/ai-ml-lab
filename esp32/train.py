"""Train dense llama2.c-style baselines with the stories260K recipe, and evaluate checkpoints.

Recipe (from stories260K/readme.md and the checkpoint's saved config): 65,536 tokens per step,
AdamW lr 1e-3, betas (0.9, 0.99), weight decay 0.01 on 2-D weights only, warmup 1000 steps,
cosine decay to 0 at max_iters (llama2.c min_lr = 0.0), grad clip 1.0, dropout 0.05,
100,000 steps. Ours trains on 128-token sequences (batch 512 x 128 = the same 65,536 tokens
per step), because the ESP32 keeps only a 128-token window of keys and values.

Scoring (all models, stories260K included): the val shard data00 cut into non-overlapping
512-token windows (llama2.c's PretokDataset layout), each position seeing only the last
--eval-window tokens (128 = the device's ring cache; 0 = full causal). fp32, no autocast.

Data: train = shards data01..data49, val = data00 (llama2.c layout).

    python esp32/train.py eval --ckpt esp32/data/ref/stories260K.pt
    python esp32/train.py train --out esp32/runs/dense260k --device cuda --compile 1
"""
import argparse
import glob
import json
import math
import os
import queue
import threading
import time

import numpy as np
import torch

from llama import Cfg, Llama, load_llama2c

HERE = os.path.dirname(os.path.abspath(__file__))
TOKDIR = os.environ.get("ESP_TOKDIR", os.path.join(HERE, "data", "tok512"))
EVAL_SEQ = 512


def shards(split):
    files = sorted(glob.glob(os.path.join(TOKDIR, "data*.bin")))
    assert len(files) == 50, f"expected 50 token shards in {TOKDIR}, found {len(files)}"
    return files[:1] if split == "val" else files[1:]


def set_window(model, w):
    for b in model.layers:
        b.attention.window = w


@torch.no_grad()
def evaluate(model, dev, window, max_windows=0, bs=64):
    """Mean cross-entropy over the val shard's 512-token windows (all, or the first max_windows)."""
    was = model.training
    model.eval()
    set_window(model, window)
    fetch = [b.feed_forward for b in model.layers if hasattr(b.feed_forward, "route")]
    for f in fetch:
        f.usage = torch.zeros(f.c.pk_sub ** 2, device=dev)
        f.stats = {"qrms": 0.0, "gmax": 0.0, "n": 0}
    m = np.memmap(shards("val")[0], dtype=np.uint16, mode="r")
    n = len(m) // EVAL_SEQ - 1
    if max_windows:
        n = min(n, max_windows)
    ar = np.arange(EVAL_SEQ + 1)
    tot, cnt = 0.0, 0
    for s in range(0, n, bs):
        idx = np.arange(s, min(s + bs, n)) * EVAL_SEQ
        chunk = torch.from_numpy(m[idx[:, None] + ar].astype(np.int64)).to(dev)
        loss = model(chunk[:, :-1], chunk[:, 1:])
        tot += loss.item() * len(idx)
        cnt += len(idx)
    set_window(model, 0)
    model.train(was)
    evaluate.usage = ""
    for f in fetch:
        u = f.usage / f.usage.sum()
        eff = torch.exp(-(u[u > 0] * u[u > 0].log()).sum()).item()
        evaluate.usage += f" experts used {(f.usage > 0).float().mean().item():.1%} effective {eff:,.0f}"
        st, kn = f.stats, f.keys.detach().float().norm(dim=-1)
        t = f.log_t.exp().item() if f.log_t is not None else float("nan")
        nw = model.layers[[b.feed_forward for b in model.layers].index(f)].ffn_norm.weight
        evaluate.usage += (f" | health temp {t:.2f} qrms {math.sqrt(st['qrms'] / st['n']):.3g} gate_max {st['gmax'] / st['n']:.3f}"
                           f" key_norm_max/med {(kn.max() / kn.median()).item():.2f} fetch_norm_rms {nw.float().pow(2).mean().sqrt().item():.2f}")
        f.usage = None
    return tot / cnt, cnt


class Batches:
    """Random (seq+1)-token windows starting at multiples of seq inside random train shards,
    prepared in a background thread."""

    def __init__(self, seed, bs, seq, dev):
        self.rng = np.random.default_rng(seed)
        self.maps = [np.memmap(f, dtype=np.uint16, mode="r") for f in shards("train")]
        self.nw = np.array([len(m) // seq - 1 for m in self.maps])
        self.p = self.nw / self.nw.sum()
        self.bs, self.seq, self.dev = bs, seq, dev
        self.ar = np.arange(seq + 1)
        self.q = queue.Queue(maxsize=8)
        threading.Thread(target=self._fill, daemon=True).start()

    def _one(self):
        sh = self.rng.choice(len(self.maps), size=self.bs, p=self.p)
        out = np.empty((self.bs, self.seq + 1), dtype=np.int64)
        for s in np.unique(sh):
            rows = np.nonzero(sh == s)[0]
            starts = self.rng.integers(self.nw[s], size=len(rows)) * self.seq
            out[rows] = self.maps[s][starts[:, None] + self.ar]
        t = torch.from_numpy(out)
        return t.pin_memory() if self.dev.type == "cuda" else t

    def _fill(self):
        while True:
            self.q.put(self._one())

    def get(self):
        return self.q.get().to(self.dev, non_blocking=True)


def lr_at(it, a):
    # llama2.c get_lr: linear warmup from 0, cosine to min_lr = 0.0 at lr_decay_iters = max_iters
    if it < a.warmup:
        return a.lr * it / a.warmup
    r = (it - a.warmup) / max(1, a.iters - a.warmup)
    return 0.5 * (1 + math.cos(math.pi * min(r, 1.0))) * a.lr


def save(path, model, opt, scaler, it, a, best):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "iter": it, "cfg": vars(model.c), "args": vars(a), "best_val": best}, tmp)
    os.replace(tmp, path)


def amp_dtype(dev):
    if dev.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    if dev.type == "mps":
        return torch.bfloat16
    return None


def train(a):
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    c = Cfg(dim=a.dim, n_layers=a.layers, n_heads=a.heads, n_kv_heads=a.kv, vocab_size=512,
            multiple_of=4, max_seq_len=EVAL_SEQ, dropout=a.dropout, hidden_dim=a.hidden,
            fetch_layer=a.fetch_layer, fetch_layers=a.fetch_layers, pk_sub=a.pk_sub, pk_dim=a.pk_dim, pk_topk=a.pk_topk, fetch_k=a.fetch_k,
            pk_cos=a.pk_cos, pk_tmax=a.pk_tmax, route_from=a.route_from)
    model = Llama(c).to(dev)
    uniq = model.device_params()
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.txt"), "a")

    def p(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    dt_amp = amp_dtype(dev) if a.amp else None
    decay = [q for q in model.parameters() if q.dim() >= 2]
    nodecay = [q for q in model.parameters() if q.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd},
                             {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.99), fused=dev.type == "cuda")
    scaler = torch.amp.GradScaler(enabled=dt_amp == torch.float16)
    start, best = 0, float("inf")
    ck = os.path.join(a.out, "last.pt")
    src = a.resume_from or (ck if os.path.exists(ck) else "")
    if src:
        s = torch.load(src, map_location="cpu", weights_only=False)
        # a code fix may add or drop parameters: load what matches, report the rest, and start a
        # fresh optimizer state only if the old one no longer fits
        missing, unexpected = model.load_state_dict(s["model"], strict=False)
        if missing or unexpected:
            p(f"resume: new parameters {missing} (fresh init), dropped {unexpected}")
        try:
            opt.load_state_dict(s["opt"])
        except (ValueError, KeyError) as e:
            p(f"resume: optimizer state not loaded ({e}); fresh AdamW moments")
        scaler.load_state_dict(s["scaler"])
        if scaler.is_enabled() and scaler.get_scale() < 1.0:
            scaler.update(2.0 ** 16)  # a collapsed fp16 scale would skip every step again
        start, best = s["iter"], s["best_val"]
        p(f"resumed from {src} at iter {start}")
    p(f"config {json.dumps(vars(c))} params {uniq:,} (device) {model.n_params() - uniq:,} (server bank) amp {dt_amp} args {json.dumps(vars(a))}")
    fwd = torch.compile(model) if a.compile else model
    data = Batches(a.seed + start, a.batch, a.seq, dev)
    t0, tok, bad = time.time(), 0, 0
    for it in range(start, a.iters):
        if a.max_steps_run and it - start >= a.max_steps_run:
            p(f"stopping after {a.max_steps_run} steps (speed test), peak memory "
              f"{torch.cuda.max_memory_allocated() / 2**30 if dev.type == 'cuda' else 0:.2f} GiB")
            return
        for g in opt.param_groups:
            g["lr"] = lr_at(it, a)
        b = data.get()
        opt.zero_grad(set_to_none=True)
        for mb in b.chunk(a.micro):
            with torch.autocast(dev.type, dtype=dt_amp or torch.float32, enabled=dt_amp is not None):
                loss = fwd(mb[:, :-1], mb[:, 1:])
            scaler.scale(loss / a.micro).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        tok += a.batch * a.seq
        if (it + 1) % a.log_every == 0:
            dt = time.time() - t0
            lv = loss.item()
            p(f"iter {it+1} loss {lv:.4f} lr {lr_at(it, a):.2e} {tok/dt:,.0f} tok/s"
              + (f" scale {scaler.get_scale():.3g}" if scaler.is_enabled() else ""))
            t0, tok = time.time(), 0
            # run 1 of the expert model went NaN at step 34.6K, the fp16 scaler fell to 0 and the
            # run kept skipping every step for 65K more steps; stop instead (last.pt = last eval)
            bad = bad + 1 if (not math.isfinite(lv) or (scaler.is_enabled() and scaler.get_scale() < 1.0)) else 0
            if bad >= 3:
                p(f"DIVERGED at iter {it+1}: loss {lv} for {bad} log intervals; last.pt and best.pt are from earlier evals")
                return
        if (it + 1) % a.eval_every == 0 and it + 1 < a.iters:
            v, n = evaluate(model, dev, a.eval_window, max_windows=a.eval_windows)
            if v < best:
                save(os.path.join(a.out, "best.pt"), model, opt, scaler, it + 1, a, v)
            best = min(best, v)
            p(f"eval iter {it+1} val(w{a.eval_window}) {v:.4f} ({n} windows) best {best:.4f}{evaluate.usage}")
            save(ck, model, opt, scaler, it + 1, a, best)
            if a.keep_ckpts:
                save(os.path.join(a.out, f"ckpt_{it+1:06d}.pt"), model, opt, scaler, it + 1, a, best)
            t0, tok = time.time(), 0
    save(ck, model, opt, scaler, a.iters, a, best)
    for w in (a.eval_window, 0):
        v, n = evaluate(model, dev, w, max_windows=a.final_windows)
        p(f"final val(w{w}) {v:.4f} over all {n} val windows, params {uniq:,}{evaluate.usage}")
    p("DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--iters", type=int, default=100000)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--fetch-layer", type=int, default=-1)  # -1 = dense
    ap.add_argument("--fetch-layers", default="")  # e.g. "1,3": several fetch layers (passes)
    ap.add_argument("--pk-sub", type=int, default=256)
    ap.add_argument("--pk-dim", type=int, default=32)
    ap.add_argument("--pk-topk", type=int, default=32)
    ap.add_argument("--fetch-k", type=int, default=256)
    ap.add_argument("--pk-cos", type=int, default=1)
    ap.add_argument("--pk-tmax", type=float, default=30.0)
    ap.add_argument("--route-from", type=int, default=-2)  # -2 after attention, -1 block input, L>=0 one request from block L
    ap.add_argument("--keep-ckpts", type=int, default=1)  # also save ckpt_<iter>.pt at every eval
    ap.add_argument("--resume-from", default="")  # continue from this checkpoint (e.g. after a code fix)
    ap.add_argument("--micro", type=int, default=1)  # gradient accumulation chunks per step
    ap.add_argument("--max-steps-run", type=int, default=0)  # stop after this many steps (speed tests)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--compile", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--eval-windows", type=int, default=2000)
    ap.add_argument("--eval-window", type=int, default=128)
    ap.add_argument("--final-windows", type=int, default=0)  # 0 = all 72,839
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.mode == "eval":
        dev = torch.device(a.device)
        model, ck = load_llama2c(a.ckpt)
        model.to(dev)
        print(f"params {model.n_params():,}; checkpoint says iter {ck['iter_num']} "
              f"best_val {float(ck['best_val_loss']):.4f}")
        for w in (0, a.eval_window):
            v, n = evaluate(model, dev, w)
            print(f"val(w{w}) {v:.4f} over all {n} val windows", flush=True)
    else:
        assert a.out, "--out is required"
        train(a)


if __name__ == "__main__":
    main()
