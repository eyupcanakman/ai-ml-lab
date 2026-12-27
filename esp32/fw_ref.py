"""Reference for the ESP32 firmware: what the chip computes, written in NumPy one token at a time.

Steps (python esp32/fw_ref.py <ckpt> [n_windows]):
1. quantization cost: val loss (window 128) with the server bank in fp32 vs per-row int8
   (each up/down row = 64 int8 + one fp16 scale = 66 bytes), and with the device weights int8 too.
2. the NumPy token step (ring KV cache of 128 positions, absolute RoPE positions, product-key routing
   with the device's grid rule) must give the same logits as the PyTorch model.
3. a test bundle for the simulator: greedy generation from a fixed prompt with the int8 bank; the
   expert rows those tokens fetch are saved, so the firmware can run the whole loop from flash
   (Wokwi free tier has no route to the Mac) and must reproduce the same tokens.
"""
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from llama import Cfg, Llama  # noqa: E402
import train  # noqa: E402

W = 128  # device KV window


def load(path):
    s = torch.load(path, map_location="cpu", weights_only=False)
    c = Cfg(**{**s["cfg"], "dropout": 0.0})
    if os.environ.get("FW_FETCH_K"):  # timing runs: fetch fewer experts than the model was trained with
        c.fetch_k = int(os.environ["FW_FETCH_K"])
    if os.environ.get("FW_ROUTE_FROM"):  # timing runs: one-request routing on a model trained without it
        c.route_from = int(os.environ["FW_ROUTE_FROM"])
    m = Llama(c)
    m.load_state_dict(s["model"])
    return m.eval(), c


def q8_rows(w):
    """Per-row symmetric int8: returns (int8 rows, fp16 scales) and the dequantized fp32 copy."""
    sc = (w.abs().amax(1, keepdim=True) / 127.0).clamp(min=1e-12).half().float()
    q = torch.round(w / sc).clamp(-127, 127)
    return q.to(torch.int8), sc.squeeze(1).half(), q * sc


def quantize(m, device_too=False):
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n.endswith(("up.weight", "down.weight")) or (device_too and p.dim() == 2):
                p.copy_(q8_rows(p)[2])


def keys8(k):
    """Subkeys (..., pk_dim) -> int8 rows and per-row fp32 scales with 1/|dequantized row| folded in, so
    (q . k8) * scale is the cosine with the renormalized dequantized key (what the firmware computes)."""
    k = np.asarray(k, np.float32)
    kn = k / np.maximum(np.linalg.norm(k, axis=-1, keepdims=True), 1e-12)
    sc = (np.abs(kn).max(-1, keepdims=True) / np.float32(127.0)).astype(np.float32)
    k8 = np.clip(np.rint(kn / sc), -127, 127).astype(np.int8)
    deq = k8.astype(np.float32) * sc
    return k8, (sc / np.linalg.norm(deq, axis=-1, keepdims=True)).squeeze(-1).astype(np.float32), deq


def kv8(x):
    """(kv heads, hd) -> int8 per row with scale max|row| / 127 (1 when the row is zero), dequantized (firmware KV mode 2)."""
    x = np.asarray(x, np.float32)
    sc = (np.abs(x).max(-1, keepdims=True) / np.float32(127.0)).astype(np.float32)
    sc[sc == 0] = 1
    return (np.clip(np.rint(x / sc), -127, 127) * sc).astype(np.float32)


def bf16(x):
    """float32 -> bfloat16 -> float32, round to nearest even (what the firmware's f2bf does)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


# ---------------- NumPy token step (mirrors what the C firmware does) ----------------
class Ref:
    def __init__(self, m, c):
        self.c = c
        sd = {k: v.detach().float().numpy() for k, v in m.state_dict().items()}
        self.sd = sd
        self.hd = c.dim // c.n_heads
        self.fl = sorted({int(v) for v in c.fetch_layers.split(",")} if c.fetch_layers else {c.fetch_layer})
        L = c.n_layers
        self.kc = np.zeros((L, W, c.n_kv_heads, self.hd), np.float32)
        self.vc = np.zeros((L, W, c.n_kv_heads, self.hd), np.float32)
        freqs = 1.0 / (10000.0 ** (np.arange(0, self.hd, 2)[: self.hd // 2] / self.hd))
        self.freqs = freqs.astype(np.float32)
        self.fetched = []  # per token: list of id arrays, one per fetch layer
        self.fetch = None  # optional callback(layer, ids) -> (up, down) rows; default reads the bank
        self.kv16 = os.environ.get("FW_KV_BF16") == "1"  # cache stored as bfloat16 (round to nearest even)
        self.kv8 = os.environ.get("FW_KV8") == "1"  # cache stored as int8, one fp32 scale per position and kv head

    @staticmethod
    def rms(x, w):
        return x / np.sqrt((x * x).mean() + 1e-5) * w

    def rope(self, x, pos):  # x: (H, hd), pairs (2i, 2i+1)
        a = pos * self.freqs
        co, si = np.cos(a), np.sin(a)
        e, o = x[:, 0::2], x[:, 1::2]
        out = np.empty_like(x)
        out[:, 0::2] = e * co - o * si
        out[:, 1::2] = e * si + o * co
        return out

    def route(self, l, x):
        c, p = self.c, f"layers.{l}.feed_forward."
        q = (self.sd[p + "query.weight"] @ x).reshape(2, c.pk_dim)
        k = self.sd[p + "keys"]
        if c.pk_cos:
            t = min(math.exp(float(self.sd[p + "log_t"])), c.pk_tmax)
            q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12) * t
            k = k / np.maximum(np.linalg.norm(k, axis=2, keepdims=True), 1e-12)
        s = np.einsum("hd,hkd->hk", q, k)
        # top pk_topk per half (descending; torch.topk order), then top fetch_k of the grid sums
        i0 = np.argsort(-s[0], kind="stable")[: c.pk_topk]
        i1 = np.argsort(-s[1], kind="stable")[: c.pk_topk]
        comb = (s[0][i0][:, None] + s[1][i1][None, :]).ravel()
        j = np.argsort(-comb, kind="stable")[: c.fetch_k]
        ids = i0[j // c.pk_topk] * c.pk_sub + i1[j % c.pk_topk]
        return comb[j], ids

    def fetch_ffn(self, l, x, rx=None):
        sc, ids = self.route(l, x if rx is None else rx)
        p = f"layers.{l}.feed_forward."
        if self.fetch:
            up, dn = self.fetch(l, ids)
        else:
            up, dn = self.sd[p + "up.weight"][ids], self.sd[p + "down.weight"][ids]
        g = np.exp(sc - sc.max())
        g /= g.sum()
        h = up @ x
        a = 0.5 * h * (1.0 + np.vectorize(math.erf)(h / math.sqrt(2.0))) * g
        return a @ dn, ids

    def step(self, tok, pos):
        c, sd, hd = self.c, self.sd, self.hd
        x = sd["tok_embeddings.weight"][tok].copy()
        ids_tok = []
        n = min(pos + 1, W)  # positions visible: the last W including this one
        rf, shared = getattr(c, "route_from", -2), None
        for l in range(c.n_layers):
            p = f"layers.{l}."
            if l == rf:  # one request: every fetch layer routes from the plain-normalized state entering block rf
                shared = x / np.sqrt((x * x).mean() + 1e-5)
            h = self.rms(x, sd[p + "attention_norm.weight"])
            h_att = h
            q = self.rope((sd[p + "attention.wq.weight"] @ h).reshape(c.n_heads, hd), pos)
            k = self.rope((sd[p + "attention.wk.weight"] @ h).reshape(c.n_kv_heads, hd), pos)
            v = (sd[p + "attention.wv.weight"] @ h).reshape(c.n_kv_heads, hd)
            if self.kv16:
                k, v = bf16(k), bf16(v)
            if self.kv8:
                k, v = kv8(k), kv8(v)
            self.kc[l, pos % W], self.vc[l, pos % W] = k, v
            slots = [(pos - i) % W for i in range(n)]
            K, V = self.kc[l, slots], self.vc[l, slots]  # (n, kvh, hd)
            rep = c.n_heads // c.n_kv_heads
            o = np.empty((c.n_heads, hd), np.float32)
            for hh in range(c.n_heads):
                s = K[:, hh // rep] @ q[hh] / math.sqrt(hd)
                pr = np.exp(s - s.max())
                pr /= pr.sum()
                o[hh] = pr @ V[:, hh // rep]
            x = x + sd[p + "attention.wo.weight"] @ o.ravel()
            h = self.rms(x, sd[p + "ffn_norm.weight"])
            if l in self.fl:
                f, ids = self.fetch_ffn(l, h, h_att if rf == -1 else shared)
                ids_tok.append(ids)
            else:
                f = sd[p + "feed_forward.w2.weight"] @ (
                    (lambda a: a / (1 + np.exp(-a)))(sd[p + "feed_forward.w1.weight"] @ h)
                    * (sd[p + "feed_forward.w3.weight"] @ h))
            x = x + f
        self.fetched.append(ids_tok)
        return sd["output.weight"] @ self.rms(x, sd["norm.weight"])


def main():
    path = sys.argv[1]
    nwin = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    out = os.path.join(HERE, "fw")
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(8)
    m, c = load(path)
    print("config", json.dumps({k: getattr(c, k) for k in ("fetch_layers", "fetch_k", "hidden_dim")}),
          "device params", m.device_params())

    # 1. quantization cost
    res = {}
    res["fp32"] = train.evaluate(m, "cpu", W, nwin)[0]
    quantize(m)
    res["bank int8"] = train.evaluate(m, "cpu", W, nwin)[0]
    m2, _ = load(path)
    quantize(m2, device_too=True)
    res["bank + device int8"] = train.evaluate(m2, "cpu", W, nwin)[0]
    for k, v in res.items():
        print(f"val(w{W}, {nwin} windows) {k}: {v:.4f}")

    # 2. NumPy step vs PyTorch (int8 bank), 160 tokens so the ring wraps past 128
    val = np.memmap(train.shards("val")[0], dtype=np.uint16, mode="r")
    seq = val[:160].astype(np.int64)
    train.set_window(m, W)
    with torch.no_grad():
        lt = m(torch.from_numpy(seq)[None])[0].numpy()
    train.set_window(m, 0)
    r = Ref(m, c)
    ln = np.stack([r.step(int(t), i) for i, t in enumerate(seq)])
    err = np.abs(ln - lt).max()
    agree = (ln.argmax(1) == lt.argmax(1)).mean()
    print(f"numpy step vs torch: max |logit diff| {err:.2e}, argmax agreement {agree:.4f}")

    # 3. test bundle: greedy generation from BOS + a short prompt, int8 bank
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=os.path.join(HERE, "data", "ref", "tok512.model"))
    prompt = [1] + sp.encode("Once upon a time")
    r = Ref(m, c)
    toks = list(prompt)
    for i in range(96):
        lg = r.step(toks[i], i)
        if i >= len(prompt) - 1:
            toks.append(int(lg.argmax()))
    print("greedy text:", sp.decode(toks[1:]))
    used = {l: sorted({int(e) for t in r.fetched for e in t[k]}) for k, l in enumerate(r.fl)}
    nrows = sum(len(v) for v in used.values())
    print("distinct experts fetched per layer:", {l: len(v) for l, v in used.items()},
          f"-> {nrows * 132 / 1024:.0f} KB of int8 rows for the bundle")
    json.dump({"prompt": prompt, "tokens": toks, "used": used}, open(os.path.join(out, "bundle.json"), "w"))


if __name__ == "__main__":
    main()
