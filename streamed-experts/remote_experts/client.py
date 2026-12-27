"""Run Granite 3.0 1B-A400M with its experts fetched over HTTP.

The client loads the checkpoint, keeps the base (embedding, attention, norms,
routers) and deletes every expert weight. Each MoE layer then asks an
ExpertStore for the experts its router picked; the store keeps a RAM cache
(per-layer least-recently-used slots, so the 24-layer cycle cannot flush
it) and downloads misses from the server through the shaped link, several
in parallel. With --prefetch K, layer L also applies layer L+1's router to
its own input and starts downloading those top-K experts early (the
speculative loading of Eliseev & Mazur 2023, arXiv 2312.17238).

    # check: client logits/tokens == local model with the same bank weights
    .venv/bin/python remote_experts/client.py --verify --fmt int4
    # timed run through the shaper on port 8089
    .venv/bin/python remote_experts/client.py --fmt int4 --cache 192 --tokens 32
"""
import argparse
import gc
import http.client
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_bank import dequant_int4  # noqa: E402


def decode(data, fmt, n):
    if fmt == "bf16":
        return torch.frombuffer(bytearray(data), dtype=torch.bfloat16).float()
    return dequant_int4(data, n)


class ExpertStore:
    def __init__(self, a, meta, dev):
        self.fmt, self.dev = a.fmt, dev
        self.host, self.port = a.host, a.port
        self.gu_shape, self.dn_shape = meta["gate_up_shape"], meta["down_shape"]
        self.n_gu = self.gu_shape[0] * self.gu_shape[1]
        self.n = self.n_gu + self.dn_shape[0] * self.dn_shape[1]
        self.slots = max(1, a.cache // meta["layers"])   # per layer
        self.prefetch_k = a.prefetch
        self.cache = [OrderedDict() for _ in range(meta["layers"])]
        self.inflight = {}
        self.from_prefetch = set()
        self.pool = ThreadPoolExecutor(a.threads)
        self.tls = threading.local()
        self.reset_stats()

    def reset_stats(self):
        self.s = {"hit": 0, "miss": 0, "prefetch_hit": 0, "prefetch_late": 0,
                  "prefetch_wasted": 0, "bytes": 0, "files": 0, "wait": 0.0}

    def _fetch(self, key):
        conn = getattr(self.tls, "conn", None)
        if conn is None:
            conn = self.tls.conn = http.client.HTTPConnection(self.host, self.port)
        li, e = key
        conn.request("GET", f"/{self.fmt}/L{li:02d}_E{e:02d}.bin")
        r = conn.getresponse()
        data = r.read()
        if r.status != 200:
            raise RuntimeError(f"{key}: HTTP {r.status}")
        flat = decode(data, self.fmt, self.n)
        return (flat[:self.n_gu].view(*self.gu_shape),
                flat[self.n_gu:].view(*self.dn_shape), len(data))

    def request(self, keys, prefetch=False):
        for k in keys:
            if k in self.cache[k[0]] or k in self.inflight:
                continue
            self.inflight[k] = self.pool.submit(self._fetch, k)
            if prefetch:
                self.from_prefetch.add(k)

    def _insert(self, k, gu, dn, nbytes):
        self.cache[k[0]][k] = (gu.to(self.dev), dn.to(self.dev))
        self.s["bytes"] += nbytes
        self.s["files"] += 1

    def _evict(self, li, keep):
        c = self.cache[li]
        for k in list(c):
            if len(c) <= self.slots:
                break
            if k in keep:
                continue
            del c[k]
            if k in self.from_prefetch:
                self.from_prefetch.discard(k)
                self.s["prefetch_wasted"] += 1

    def get(self, keys):
        """Demand access for one layer call; blocks until every key is in RAM.

        Only this layer's slots are trimmed afterwards: experts prefetched for
        the next layer stay until that layer has used them."""
        t0 = time.perf_counter()
        li = keys[0][0]
        for k in [k for k, f in self.inflight.items() if f.done()]:
            gu, dn, nb = self.inflight.pop(k).result()
            self._insert(k, gu, dn, nb)
        for k in keys:
            if k in self.cache[li]:
                self.s["hit"] += 1
                if k in self.from_prefetch:
                    self.s["prefetch_hit"] += 1
                    self.from_prefetch.discard(k)
            elif k in self.from_prefetch:
                self.s["prefetch_late"] += 1      # requested early, still arriving
                self.from_prefetch.discard(k)
            else:
                self.s["miss"] += 1
        self.request(keys)
        # every finished download (demand or prefetch) moves into RAM
        for k in list(self.inflight):
            if k in keys or self.inflight[k].done():
                gu, dn, nb = self.inflight.pop(k).result()
                self._insert(k, gu, dn, nb)
        out = []
        for k in keys:
            self.cache[li].move_to_end(k)
            out.append(self.cache[li][k])
        # the tensors in `out` stay alive for this call even if evicted, so a
        # layer with fewer slots than top-k keeps only its most recent ones
        self._evict(li, set())
        self.s["wait"] += time.perf_counter() - t0
        return out


class RemoteMoE(nn.Module):
    """Granite's MoE block with the expert weights coming from an ExpertStore.

    Same math as transformers' GraniteMoeMoE: top-8 router logits, softmax
    over those 8, each expert silu(gate) * up then down, weighted sum."""

    def __init__(self, li, router, store, next_router):
        super().__init__()
        self.li, self.router, self.store = li, router, store
        self._next = [next_router]          # list: not a registered submodule

    def forward(self, x):
        b, n, d = x.shape
        h = x.reshape(-1, d)
        idx, w, _ = self.router(h)
        ids = sorted(set(idx.flatten().tolist()))
        keys = [(self.li, e) for e in ids]
        self.store.request(keys)
        if self.store.prefetch_k and self._next[0] is not None:
            nl = F.linear(h, self._next[0].weight).float()
            nid = nl.topk(self.store.prefetch_k, -1).indices.flatten().unique()
            self.store.request([(self.li + 1, e) for e in nid.tolist()],
                               prefetch=True)
        out = torch.zeros_like(h)
        for e, (gu, dn) in zip(ids, self.store.get(keys)):
            tok, pos = torch.where(idx == e)
            gate, up = F.linear(h[tok], gu).chunk(2, dim=-1)
            y = F.linear(F.silu(gate) * up, dn) * w[tok, pos, None]
            out.index_add_(0, tok, y)
        return out.view(b, n, d)


def build_client(a, meta, dev):
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    store = ExpertStore(a, meta, dev)
    layers = model.model.layers
    for li, layer in enumerate(layers):
        moe = layer.block_sparse_moe
        nxt = (layers[li + 1].block_sparse_moe.router
               if li + 1 < len(layers) else None)
        layer.block_sparse_moe = RemoteMoE(li, moe.router, store, nxt)
        del moe
    gc.collect()
    left = [n for n, _ in model.named_parameters() if "experts" in n]
    assert not left, left
    model.to(dev).eval()
    return model, store


def build_reference(a, meta, dev):
    """The unmodified transformers model with its experts set to the bank's
    weights read from disk (so int4 rounding is identical on both sides)."""
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    n_gu = meta["gate_up_shape"][0] * meta["gate_up_shape"][1]
    n = n_gu + meta["down_shape"][0] * meta["down_shape"][1]
    with torch.no_grad():
        for li, layer in enumerate(model.model.layers):
            ex = layer.block_sparse_moe.experts
            for e in range(meta["experts"]):
                data = open(f"{a.bank}/{a.fmt}/L{li:02d}_E{e:02d}.bin", "rb").read()
                flat = decode(data, a.fmt, n)
                ex.gate_up_proj[e].copy_(flat[:n_gu].view(*meta["gate_up_shape"]))
                ex.down_proj[e].copy_(flat[n_gu:].view(*meta["down_shape"]))
    return model.to(dev).eval()


def sync(dev):
    if dev == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def generate(model, ids, n, dev, store=None):
    """Greedy decode with the KV cache; per-step wall time and store stats."""
    t0 = time.perf_counter()
    out = model(input_ids=ids, use_cache=True)
    nxt = out.logits[0, -1].argmax()
    toks = [nxt.item()]
    sync(dev)
    steps = [{"step": "prefill", "s": time.perf_counter() - t0,
              **(dict(store.s) if store else {})}]
    past = out.past_key_values
    for _ in range(n - 1):
        if store:
            store.reset_stats()
        t0 = time.perf_counter()
        out = model(input_ids=nxt.view(1, 1), past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[0, -1].argmax()
        toks.append(nxt.item())
        sync(dev)
        steps.append({"step": len(toks) - 1, "s": time.perf_counter() - t0,
                      **(dict(store.s) if store else {})})
    return toks, steps, out


def prompt_text(n_chars):
    import numpy as np
    base = json.load(open("corpus3_fresh/char_meta.json"))["itos"]
    ids = np.load("corpus3_fresh/freshen_val.npy")[:20000]
    text = "".join(base[i] for i in ids).replace("\x00", "\n\n")
    return text[:n_chars]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/granite-3.0-1b-a400m-base")
    ap.add_argument("--bank", default="models/granite_bank")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--fmt", default="int4", choices=["bf16", "int4"])
    ap.add_argument("--cache", type=int, default=768,
                    help="experts held in RAM in total (split evenly per layer)")
    ap.add_argument("--prefetch", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--prompt-chars", type=int, default=300)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", default="results/remote_experts/runs.jsonl")
    a = ap.parse_args()
    meta = json.load(open(f"{a.bank}/meta.json"))
    tok = AutoTokenizer.from_pretrained(a.model)
    text = prompt_text(a.prompt_chars)
    ids = tok(text, return_tensors="pt").input_ids.to(a.device)

    model, store = build_client(a, meta, a.device)
    toks, steps, out_c = generate(model, ids, a.tokens, a.device, store)

    if a.verify:
        with torch.no_grad():
            lc = model(input_ids=ids).logits
        del model
        gc.collect()
        ref = build_reference(a, meta, a.device)
        with torch.no_grad():
            lr = ref(input_ids=ids).logits
        rtoks, _, _ = generate(ref, ids, a.tokens, a.device)
        diff = (lc - lr).abs().max().item()
        print(f"prompt logits max |client - reference| = {diff:.3e} "
              f"(logit scale {lr.abs().max().item():.1f})")
        print(f"greedy tokens identical: {toks == rtoks} "
              f"({sum(x == y for x, y in zip(toks, rtoks))}/{len(toks)})")
        print("client:", repr(tok.decode(toks)))
        return

    pre, dec = steps[0], steps[1:]
    dec_s = sum(r["s"] for r in dec)
    acc = sum(r["hit"] + r["miss"] + r["prefetch_late"] for r in dec)
    row = {
        "fmt": a.fmt, "cache": a.cache, "slots_per_layer": store.slots,
        "prefetch": a.prefetch, "threads": a.threads,
        "prompt_tokens": ids.shape[1], "tokens": a.tokens,
        "prefill_s": round(pre["s"], 2),
        "prefill_MB": round(pre["bytes"] / 1e6, 1),
        "prefill_files": pre["files"],
        "decode_tok_s": round(len(dec) / dec_s, 3),
        "decode_s_per_tok": round(dec_s / len(dec), 3),
        "decode_MB_per_tok": round(sum(r["bytes"] for r in dec) / len(dec) / 1e6, 2),
        "decode_wait_share": round(sum(r["wait"] for r in dec) / dec_s, 3),
        "hit_rate": round(sum(r["hit"] for r in dec) / acc, 3),
        "prefetch_hit": sum(r["prefetch_hit"] for r in dec),
        "prefetch_late": sum(r["prefetch_late"] for r in dec),
        "prefetch_wasted": sum(r["prefetch_wasted"] for r in dec),
        "text": tok.decode(toks),
    }
    print(json.dumps(row))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps({**row, "steps": steps}) + "\n")


if __name__ == "__main__":
    main()
