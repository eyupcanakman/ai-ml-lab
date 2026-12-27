"""The Phase D shared bank with its experts fetched over a network
(2026-10-16).

The device keeps the core: embeddings, prelude, the shared core block, the
router, the coda and the output head. The 128 experts exist only as files
on the server (nginx) and reach the client through shaper.py, one shared
25 Mbit/s link with a fixed one-way delay. A missing expert is always
waited for, never replaced, so the output must
equal the same model computed locally.

  export   write each expert of a loop checkpoint's bank to
           BANK/bf16/E{e:03d}.bin: gate (ff, H), gate bias (ff), up (ff, H),
           up bias (ff), down (H, ff), down bias (H), bf16, row-major
  run      greedy-decode prompts three ways and compare:
             network  core here, experts fetched through the shaper
             local    same code, experts read from the BANK files (no link)
             model    the unmodified checkpoint (fp32 bank weights)
           network vs local must be token- and logit-identical; local vs
           model differs only by the bf16 rounding of the bank.

Decoding recomputes the core over the whole text each step (no attention
cache for the looped model yet). The bank does not: a row's bank output
depends only on that row's input, so each round's outputs for earlier
positions are kept and only the new token's experts are computed, which is
also all a device would fetch.

    .venv/bin/python remote_experts/loop_net.py export CKPT --bank models/loop_bank
    nginx -p /tmp/loop_net/nginx -c $PWD/remote_experts/nginx_loop.conf
    .venv/bin/python remote_experts/shaper.py --mbit 25 --delay-ms 25 \\
        --port 8091 --up-port 8090
    .venv/bin/python remote_experts/loop_net.py run CKPT --port 8091
"""
import argparse
import http.client
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from test_token_model import load_model  # noqa: E402

PARTS = ("wg", "bg", "w1", "b1", "w2", "b2")


def export(a):
    m, ck = load_model(a.ckpt, "cpu")
    assert ck.get("arch") == "loop" and ck.get("share"), "shared-bank loop only"
    bk = m.banks[0]
    os.makedirs(f"{a.bank}/bf16", exist_ok=True)
    for e in range(bk.n):
        data = b"".join(getattr(bk, p)[e].detach().to(torch.bfloat16)
                        .contiguous().view(torch.uint16).numpy().tobytes()
                        for p in PARTS)
        with open(f"{a.bank}/bf16/E{e:03d}.bin", "wb") as f:
            f.write(data)
    meta = {"ckpt": a.ckpt, "experts": bk.n, "H": bk.w2.shape[1],
            "ff": bk.w1.shape[1], "k": bk.k,
            "bytes_per_expert": len(data)}
    json.dump(meta, open(f"{a.bank}/meta.json", "w"), indent=1)
    print(f"wrote {bk.n} experts x {len(data):,} bytes to {a.bank}/bf16")


def unpack(data, H, ff):
    flat = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).float()
    sizes = (ff * H, ff, ff * H, ff, H * ff, H)
    wg, bg, w1, b1, w2, b2 = flat.split(sizes)
    return (wg.view(ff, H), bg, w1.view(ff, H), b1, w2.view(H, ff), b2)


class Fetcher:
    """Experts by id: from the server (port given) or from the BANK files."""

    def __init__(self, bank, meta, host=None, port=None):
        self.bank, self.H, self.ff = bank, meta["H"], meta["ff"]
        self.host, self.port = host, port
        self.conn = None

    def __call__(self, e):
        if self.port is None:
            data = open(f"{self.bank}/bf16/E{e:03d}.bin", "rb").read()
        else:
            if self.conn is None:
                self.conn = http.client.HTTPConnection(self.host, self.port)
            self.conn.request("GET", f"/bf16/E{e:03d}.bin")
            r = self.conn.getresponse()
            data = r.read()
            if r.status != 200:
                raise RuntimeError(f"expert {e}: HTTP {r.status}")
        return unpack(data, self.H, self.ff), len(data)


class RemoteBank(nn.Module):
    """loop_model.Bank's math (router softmax over all experts, top-k,
    weights rescaled to sum to 1, SwiGLU experts) with the expert weights
    from a Fetcher through a least-recently-used cache of `slots` experts.
    Called once per round; keeps each round's outputs for rows already
    computed (reset() before a new text)."""

    def __init__(self, bank, fetch, slots, rounds):
        super().__init__()
        self.router, self.n, self.k = bank.router, bank.n, bank.k
        self.allowed = None
        self.fetch, self.slots, self.rounds = fetch, slots, rounds
        self.cache = OrderedDict()
        self.s = {"hit": 0, "miss": 0, "bytes": 0, "wait": 0.0}
        self.reset()

    def reset(self):
        self.call, self.done = 0, [None] * self.rounds

    def grouped_ok(self, x):
        return False                    # LoopModel.trunk asks every bank

    def get(self, e):
        if e in self.cache:
            self.s["hit"] += 1
            self.cache.move_to_end(e)
            return self.cache[e]
        self.s["miss"] += 1
        t = time.perf_counter()
        w, nb = self.fetch(e)
        self.s["wait"] += time.perf_counter() - t
        self.s["bytes"] += nb
        self.cache[e] = w
        while len(self.cache) > self.slots:
            self.cache.popitem(last=False)
        return w

    def forward(self, u, wc=None, dmy=None):
        r = self.call % self.rounds
        self.call += 1
        sh = u.shape
        assert sh[0] == 1, "batch 1"
        x = u.reshape(-1, sh[-1])
        old = self.done[r]
        x_new = x[0 if old is None else old.shape[0]:]
        p = torch.softmax(self.router(x_new).float(), -1)
        pk, e = p.topk(self.k, -1)
        w = pk / pk.sum(-1, keepdim=True)
        y = torch.zeros(x_new.shape[0], sh[-1])
        for ex in sorted(set(e.flatten().tolist())):
            wg, bg, w1, b1, w2, b2 = self.get(ex)
            row, slot = torch.where(e == ex)
            c = x_new[row].float()
            h = F.silu(F.linear(c, wg, bg)) * F.linear(c, w1, b1)
            y.index_add_(0, row, F.linear(h, w2, b2) * w[row, slot, None])
        y = y if old is None else torch.cat([old, y])
        self.done[r] = y
        N = x.shape[0]
        stats = (torch.zeros(self.n), torch.zeros(self.n), N)
        return y.view(*sh[:-1], -1), stats, e


def tokenizer():
    from build_tok4 import Fold
    from build_tokenizer import make_encoder
    import re
    meta = json.load(open(f"{ROOT}/corpus6_data/tok32000_meta.json"))
    itos = meta["itos"]
    word_re = re.compile(meta["word_re"])
    enc = make_encoder([(tuple(p), n) for p, n in meta["merges"]],
                       {c: i for i, c in enumerate(meta["alphabet"])})
    fold = Fold(set(meta["alphabet"]))
    sep = itos.index("\x00")

    def encode(t):
        t = t.translate(fold)
        return [sep] + np.frombuffer(
            b"".join(enc(w) for w in word_re.findall(" " + t)),
            dtype=np.uint16).astype(np.int64).tolist()
    return encode, itos, sep


@torch.no_grad()
def greedy(m, ids, n_new, sep, bank=None):
    """-> new tokens, last-step logits of every step (n, V), seconds."""
    if bank is not None:
        bank.reset()
    ids, out, logs = list(ids), [], []
    t = time.perf_counter()
    for _ in range(n_new):
        lg = m(torch.tensor([ids]))[0, -1].float()
        logs.append(lg)
        nxt = int(lg.argmax())
        if nxt == sep:
            break
        ids.append(nxt)
        out.append(nxt)
    return out, torch.stack(logs), time.perf_counter() - t


def run(a):
    meta = json.load(open(f"{a.bank}/meta.json"))
    encode, itos, sep = tokenizer()
    model, ck = load_model(a.ckpt, "cpu")
    rounds = ck["rounds"]

    def client(fetch):
        m, _ = load_model(a.ckpt, "cpu")
        rb = RemoteBank(m.banks[0], fetch, a.cache, rounds)
        m.banks[0] = rb                 # the trained expert weights go
        left = [n for n, _ in m.named_parameters()
                if n.startswith("banks.0.") and "router" not in n]
        assert not left, left
        return m, rb

    net, net_bank = client(Fetcher(a.bank, meta, a.host, a.port))
    loc, loc_bank = client(Fetcher(a.bank, meta))
    dev_params = sum(p.numel() for p in net.parameters())
    print(f"device holds {dev_params:,} weights (core + router); "
          f"server holds {meta['experts']} experts x "
          f"{meta['bytes_per_expert'] / 1e6:.2f} MB; "
          f"device cache {a.cache} experts "
          f"({a.cache * meta['bytes_per_expert'] / 1e6:.0f} MB); "
          f"link via 127.0.0.1:{a.port}", flush=True)
    for prompt in a.prompts:
        ids = encode(prompt)
        net_bank.s = {k: 0 * v for k, v in net_bank.s.items()}
        t_net, l_net, s_net = greedy(net, ids, a.tokens, sep, net_bank)
        t_loc, l_loc, s_loc = greedy(loc, ids, a.tokens, sep, loc_bank)
        t_mod, l_mod, _ = greedy(model, ids, a.tokens, sep)
        n = min(len(l_net), len(l_loc))
        same = t_net == t_loc and torch.equal(l_net[:n], l_loc[:n])
        agree = sum(x == y for x, y in zip(t_loc, t_mod))
        dmod = (l_loc[:min(len(l_loc), len(l_mod))]
                - l_mod[:min(len(l_loc), len(l_mod))]).abs().max().item()
        st = net_bank.s
        print(f"\nPROMPT: {prompt}")
        print("OUTPUT:", "".join(itos[t] for t in t_net))
        print(f"  network == local: {'IDENTICAL' if same else 'DIFFERENT'} "
              f"(tokens and logits, {len(t_net)} tokens)")
        print(f"  local vs fp32 model: {agree}/{len(t_mod)} tokens equal, "
              f"max logit diff {dmod:.4f} (bf16 rounding of the bank)")
        print(f"  network: {st['miss']} fetches ({st['bytes'] / 1e6:.1f} MB), "
              f"{st['hit']} cache hits, waited {st['wait']:.1f} s of "
              f"{s_net:.1f} s total; local run {s_loc:.1f} s; "
              f"{st['miss'] / max(1, len(t_net)):.1f} fetches per new token "
              f"(prompt {len(ids)} tokens)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("ckpt")
    ex.add_argument("--bank", default=f"{ROOT}/models/loop_bank")
    rn = sub.add_parser("run")
    rn.add_argument("ckpt")
    rn.add_argument("--bank", default=f"{ROOT}/models/loop_bank")
    rn.add_argument("--host", default="127.0.0.1")
    rn.add_argument("--port", type=int, default=8091)
    rn.add_argument("--cache", type=int, default=32,
                    help="experts kept on the device")
    rn.add_argument("--tokens", type=int, default=30)
    rn.add_argument("prompts", nargs="*",
                    default=["Once upon a time, a little girl named Lily",
                             "Dün akşam Ankara'da"])
    a = ap.parse_args()
    export(a) if a.cmd == "export" else run(a)


if __name__ == "__main__":
    main()
