"""Generate with the trained Qwen pieces model on the Mac, its expert pieces
loaded only when a token picks them (2026-10-18).

In RAM for good: attention, routers (1024 pieces per layer), shared
experts and their gates, norms, embedding table, output head = the
released weights with the trained ones from qwen_pieces_s0.pt, bf16.

The 40 x 1024 expert pieces live as files, BANK/L{l:02d}/P{j:04d}.bin
(j = expert * 4 + piece, units in the run's grouped order), 405,504 bytes:
  gate+up codes  256 x 2048 4-bit       262,144 bytes
  down codes     2048 x 128 4-bit       131,072
  gate+up scales 256 x 16 fp16            8,192   (one per 128 inputs)
  down scales    2048 fp16                4,096
Codes are qwen_pieces.fake_quant's (symmetric, round-to-nearest); the
scales are stored in fp16 (the run kept them in fp32: `export` reports how
many dequantized weights that changes).

Each MoE layer runs the student's math (router softmax over 1024 pieces,
top 8, weights rescaled to sum to 1 times the layer's factor, SwiGLU
pieces) with the picked pieces from a Store: a least-recently-used cache
of packed pieces (a byte budget; 0 = nothing kept after the layer is
done), filled from the BANK files or from nginx behind shaper.py. A
missing piece is always waited for. A layer's misses are fetched in
parallel; a prompt is one forward pass, so each layer fetches the union of
the prompt tokens' picks once.

  export   released experts -> 4-bit piece files
  check    the Mac model vs the G4's routing log on the first held-out
           documents (top-8 picks and next tokens)
  run      greedy generation of PROMPTS; per-token bytes, hits, wait

    nice -n 10 env OMP_NUM_THREADS=4 .venv/bin/python remote_experts/qwen_net.py export
    nice -n 10 env OMP_NUM_THREADS=4 .venv/bin/python remote_experts/qwen_net.py run \\
        --cache-gb 1 --tag disk_1gb
"""
import argparse
import glob
import http.client
import json
import os
import resource
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import qwen_pieces as qp      # noqa: E402

MODEL = f"{ROOT}/models/qwen35_base"
BANK = f"{ROOT}/models/qwen_bank"
RES = f"{ROOT}/results/remote_experts/qwen_pieces/qwen_pieces_s0.pt"
OUT = f"{ROOT}/results/remote_experts/qwen_net"
E, PP, W, H = 256, qp.P, 128, 2048          # experts, pieces, piece width, d_model
K = qp.PARENTS * qp.P                       # 8 pieces per token
G = qp.GROUP
NGU, NDN = 2 * W * H, H * W                 # weights per piece part
PIECE = NGU // 2 + NDN // 2 + NGU // G * 2 + NDN // W * 2
assert PIECE == qp.piece_bytes(H, W) == 405504

PROMPTS = [
    "The capital of Australia is",
    "Question: A farmer has 12 cows and buys 3 times as many sheep as cows. "
    "Then he sells 10 sheep. How many animals does he have now?\n"
    "Answer: Let's think step by step.",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
    "Photosynthesis is the process by which",
    "Once upon a time, in a small village by the sea, there lived",
    "The French Revolution began in 1789 when",
    "Translate English to French.\nEnglish: The weather is nice today, "
    "so we are going to the park.\nFrench:",
    "The planets of the solar system, in order from the Sun, are:\n1.",
    "Q: What is the boiling point of water at sea level in degrees "
    "Fahrenheit?\nA:",
    "In machine learning, overfitting means",
]


# ---------------------------------------------------------------- pieces

def quant(w):
    """(n, out, in) -> int8 codes in [-7, 7] and fp32 scales (n, out, in/g),
    the same numbers as qwen_pieces.fake_quant."""
    qmax = 2 ** (qp.BITS - 1) - 1
    g = min(G, w.shape[-1])
    v = w.float().reshape(*w.shape[:-1], -1, g)
    s = v.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qmax
    q = torch.clamp(torch.round(v / s), -qmax, qmax)
    return q.reshape(w.shape).to(torch.int8), s.squeeze(-1)


def pack(q):
    u = (q.reshape(-1) + 8).to(torch.uint8)
    return (u[0::2] | (u[1::2] << 4)).numpy().tobytes()


def unpack_codes(b):
    u = torch.frombuffer(b, dtype=torch.uint8)
    return torch.stack([u & 15, u >> 4], -1).reshape(-1).to(torch.int8) - 8


def dequant(data):
    """piece bytes -> (GU (256, 2048), DN (2048, 128)) bf16."""
    b = memoryview(data)
    o1, o2 = NGU // 2, NGU // 2 + NDN // 2
    o3 = o2 + NGU // G * 2
    cg, cd = unpack_codes(b[:o1]), unpack_codes(b[o1:o2])
    sg = torch.frombuffer(b[o2:o3], dtype=torch.float16).float()
    sd = torch.frombuffer(b[o3:], dtype=torch.float16).float()
    gu = (cg.float().view(2 * W, H // G, G) * sg.view(2 * W, H // G, 1))
    dn = cd.float().view(H, W) * sd.view(H, 1)
    return gu.view(2 * W, H).to(torch.bfloat16), dn.to(torch.bfloat16)


def shards():
    p = sorted(glob.glob(f"{MODEL}/*.safetensors"))
    assert len(p) == 14, f"{len(p)} shards in {MODEL}"
    return p


def layer_experts(li):
    """Released fused experts of layer li: (E, 2I, H), (E, H, I) bf16."""
    from safetensors import safe_open
    pre = f"model.language_model.layers.{li}.mlp.experts."
    out = {}
    for path in shards():
        with safe_open(path, "pt") as f:
            for n in ("gate_up_proj", "down_proj"):
                if pre + n in f.keys():
                    out[n] = f.get_tensor(pre + n)
    return out["gate_up_proj"], out["down_proj"]


def regroup(Wgu, Wdn, perm):
    """qwen_pieces.regroup's tensor math -> gu (E*P, 2w, H), dn (E*P, H, w)."""
    Ee, I2, Hh = Wgu.shape
    I = I2 // 2
    idx = perm.long()
    ix = idx[..., None].expand(Ee, I, Hh)
    g = torch.gather(Wgu[:, :I], 1, ix).view(Ee, PP, W, Hh)
    u = torch.gather(Wgu[:, I:], 1, ix).view(Ee, PP, W, Hh)
    gu = torch.stack([g, u], 2)
    d = torch.gather(Wdn, 2, idx[:, None, :].expand(Ee, Hh, I))
    dn = d.view(Ee, Hh, PP, W).permute(0, 2, 1, 3).contiguous()
    return gu.reshape(Ee * PP, 2 * W, Hh), dn.reshape(Ee * PP, Hh, W)


def export(a):
    res = torch.load(RES, mmap=True, weights_only=False)
    perm = res["perm"]
    for li in range(perm.shape[0]):
        t = time.time()
        gu, dn = regroup(*layer_experts(li), perm[li])
        qg, sg = quant(gu)
        qd, sd = quant(dn)
        os.makedirs(f"{BANK}/L{li:02d}", exist_ok=True)
        for j in range(gu.shape[0]):
            data = (pack(qg[j]) + pack(qd[j])
                    + sg[j].half().numpy().tobytes()
                    + sd[j].half().numpy().tobytes())
            assert len(data) == PIECE
            with open(f"{BANK}/L{li:02d}/P{j:04d}.bin", "wb") as f:
                f.write(data)
        if li == 0:
            # the files vs the run's own rounding (fp32 scales)
            ref_g, ref_d = qp.fake_quant(gu[:64]), qp.fake_quant(dn[:64])
            got = [dequant(open(f"{BANK}/L00/P{j:04d}.bin", "rb").read())
                   for j in range(64)]
            dg = torch.stack([x[0] for x in got]) != ref_g
            dd = torch.stack([x[1] for x in got]) != ref_d
            print(f"layer 0, 64 pieces: dequantized weights that differ from "
                  f"the run's rounding: gate+up {dg.float().mean():.2e}, "
                  f"down {dd.float().mean():.2e}", flush=True)
        print(f"layer {li}: {gu.shape[0]} pieces ({time.time() - t:.0f} s)",
              flush=True)
    json.dump({"piece_bytes": PIECE, "layers": int(perm.shape[0]),
               "pieces": E * PP, "res": RES},
              open(f"{BANK}/meta.json", "w"), indent=1)


# ---------------------------------------------------------------- store

class Store:
    """Pieces by (layer, id) through an LRU cache of packed bytes."""

    def __init__(self, cap_bytes, port=None, workers=8):
        self.cap = None if cap_bytes < 0 else int(cap_bytes // PIECE)
        self.port = port
        self.cache = OrderedDict()
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(workers)
        self.tok = None
        self.reset_stats()

    def reset_stats(self):
        self.s = {"hit": 0, "miss": 0, "bytes": 0, "wait": 0.0,
                  "layers_missed": 0}

    def fetch(self, key):
        li, j = key
        path = f"L{li:02d}/P{j:04d}.bin"
        if self.port is None:
            with open(f"{BANK}/{path}", "rb") as f:
                return f.read()
        c = getattr(self.local, "conn", None)
        for attempt in range(3):
            try:
                if c is None:
                    c = http.client.HTTPConnection("127.0.0.1", self.port,
                                                   timeout=600)
                    self.local.conn = c
                c.request("GET", "/" + path)
                r = c.getresponse()
                data = r.read()
                if r.status != 200 or len(data) != PIECE:
                    raise RuntimeError(f"{path}: HTTP {r.status}, "
                                       f"{len(data)} bytes")
                return data
            except (OSError, http.client.HTTPException):
                c = self.local.conn = None
                if attempt == 2:
                    raise

    def get(self, li, ids):
        """-> {id: packed bytes} for the layer's picked pieces."""
        keys = [(li, j) for j in ids]
        out, miss = {}, []
        for k in keys:
            if k in self.cache:
                self.cache.move_to_end(k)
                out[k[1]] = self.cache[k]
            else:
                miss.append(k)
        self.s["hit"] += len(keys) - len(miss)
        if miss:
            t = time.perf_counter()
            for k, data in zip(miss, self.pool.map(self.fetch, miss)):
                out[k[1]] = data
            self.s["wait"] += time.perf_counter() - t
            self.s["miss"] += len(miss)
            self.s["bytes"] += len(miss) * PIECE
            self.s["layers_missed"] += 1
            if self.cap != 0:               # None = unlimited, 0 = keep nothing
                for k in miss:
                    self.cache[k] = out[k[1]]
                while self.cap is not None and len(self.cache) > self.cap:
                    self.cache.popitem(last=False)
        return out


STORE = [None]
PICKS = [None]      # layer -> list of (N, 8) picks, when recording


def moe_forward(self, hidden_states):
    """qwen_pieces.student_moe's math with pieces from the Store."""
    B, T, Hh = hidden_states.shape
    x = hidden_states.reshape(-1, Hh)
    N = x.shape[0]
    shared = torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
    p = torch.softmax(F.linear(x, self.gate.weight).float(), -1)
    top, idx = p.topk(K, -1)
    wts = top / top.sum(-1, keepdim=True) * self.scale
    if PICKS[0] is not None:
        PICKS[0][self.idx].append(idx.short())
    ids = torch.unique(idx).tolist()
    got = STORE[0].get(self.idx, ids)
    Y = x.new_zeros(N, K, Hh)
    for j in ids:
        rows, slot = (idx == j).nonzero(as_tuple=True)
        gu, dn = dequant(got[j])
        h = (x[rows] @ gu.T).view(-1, 2, W)
        Y[rows, slot] = (F.silu(h[:, 0]) * h[:, 1]) @ dn.T
    y = (Y * wts[..., None].to(Y.dtype)).sum(1)
    return (y + shared).view(B, T, Hh)


# ---------------------------------------------------------------- model

def _dw_conv(x, weight, bias):
    """Depthwise causal conv as multiply-and-sum: x (B, C, L) already
    left-padded, weight (C, K) -> (B, C, L-K+1), fp32 sums. On the Mac's
    CPU torch's grouped conv1d took 95 ms per call (bit-identical to this,
    which takes 0.4 ms): 15 of 16.8 s in a 4-token profile."""
    out = (x.float().unfold(-1, weight.shape[-1], 1)
           * weight.float()[:, None, :]).sum(-1)
    if bias is not None:
        out = out + bias.float()[:, None]
    return out.to(weight.dtype)


def fast_conv1d_update(hidden_states, conv_state, weight, bias=None,
                       activation=None):
    from transformers.activations import ACT2FN
    seq_len = hidden_states.shape[-1]
    new = torch.cat([conv_state, hidden_states], -1).to(weight.dtype)
    conv_state.copy_(new[:, :, -conv_state.shape[-1]:])
    out = _dw_conv(new, weight, bias)[:, :, -seq_len:]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def fast_conv1d_fn(hidden_states, weight, bias=None, activation=None,
                   **kwargs):
    from transformers.activations import ACT2FN
    seq_len = hidden_states.shape[-1]
    x = F.pad(hidden_states.to(weight.dtype), (weight.shape[-1] - 1, 0))
    out = _dw_conv(x, weight, bias)[:, :, :seq_len]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def patch_conv():
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as mq
    mq.causal_conv1d_update = fast_conv1d_update
    mq.causal_conv1d_fn = fast_conv1d_fn


def build():
    """The trained model with no routed experts in RAM, bf16, CPU."""
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    t = time.time()
    patch_conv()
    cfg = AutoConfig.from_pretrained(MODEL).text_config
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16)
    for ly in m.model.layers:
        ly.mlp.experts = None
    sd = {}
    for path in shards():
        with safe_open(path, "pt") as f:
            for key in f.keys():
                if key == "lm_head.weight":
                    name = key
                elif (key.startswith("model.language_model.")
                      and ".mlp.experts." not in key):
                    name = "model." + key[len("model.language_model."):]
                else:
                    continue
                sd[name] = f.get_tensor(key)
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected and not missing, (missing[:5], unexpected[:5])
    del sd
    m.model.rotary_emb = type(m.model.rotary_emb)(config=cfg, device="cpu")
    res = torch.load(RES, mmap=True, weights_only=False)
    n = 0
    for name, t_ in res["train_weights"].items():
        li, tag = name.split(".")[:2]
        ly = m.model.layers[int(li)]
        t_ = t_.to(torch.bfloat16).clone()
        if tag == "router":
            ly.mlp.gate.weight = nn.Parameter(t_, requires_grad=False)
            ly.mlp.gate.num_experts, ly.mlp.gate.top_k = E * PP, K
        elif tag == "scale":
            ly.mlp.scale = t_
        else:
            mod = {"attn": getattr(ly, "self_attn", None) or ly.linear_attn,
                   "shared": ly.mlp.shared_expert,
                   "sgate": ly.mlp.shared_expert_gate}[tag]
            *path, leaf = name.split(".", 2)[2].split(".")
            for p_ in path:
                mod = getattr(mod, p_)
            old = getattr(mod, leaf)
            assert old.shape == t_.shape, (name, old.shape, t_.shape)
            setattr(mod, leaf, nn.Parameter(t_, requires_grad=False))
        n += t_.numel()
    import types
    for li, ly in enumerate(m.model.layers):
        ly.mlp.idx = li
        ly.mlp.forward = types.MethodType(moe_forward, ly.mlp)
    for name, p_ in list(m.named_parameters()) + list(m.named_buffers()):
        assert p_.device.type == "cpu", f"{name} still on {p_.device}"
    m.config.use_cache = True
    tok = AutoTokenizer.from_pretrained(MODEL)
    nb = sum(p_.numel() * p_.element_size() for p_ in m.parameters())
    print(f"model built in {time.time() - t:.0f} s: {nb / 1e9:.2f} GB "
          f"resident ({n / 1e9:.2f}B trained weights applied)", flush=True)
    return m.eval(), tok


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # macOS: bytes


# ---------------------------------------------------------------- check

def check(a):
    m, tok = build()
    STORE[0] = Store(-1)
    # the G4's first held-out documents, found by content in fineweb-edu
    # shard 1 (the Mac's datasets 5.1 streams them in another order)
    z = torch.load(f"{OUT}/held_g4.pt")
    held, g4_docs = z["held"], z["docs"]
    res = torch.load(RES, mmap=True, weights_only=False)
    lg = res["evals"]["6104"]["log"]
    T = a.check_t
    rep = []
    for r, d in enumerate(g4_docs[:held.shape[0]]):
        PICKS[0] = {i: [] for i in range(40)}
        with torch.no_grad():
            out = m(input_ids=held[r:r + 1, :T].long(), use_cache=False)
        mine = torch.stack([torch.cat(PICKS[0][i]) for i in range(40)], 1)
        theirs = lg["picks"][d, :T].long()                   # (T, 40, 8)
        same = (mine[..., :, None] == theirs[..., None, :]).any(-1)
        nxt = out.logits[0].argmax(-1)
        agree = float((nxt == lg["final"][d, :T].long()).float().mean())
        rep.append({"g4_doc": d, "pick_overlap": float(same.float().mean()),
                    "pick_overlap_layer0": float(same[:, 0].float().mean()),
                    "next_token_agree": agree})
        print(f"doc {d}: top-8 pick overlap {rep[-1]['pick_overlap']:.4f} "
              f"(layer 0 {rep[-1]['pick_overlap_layer0']:.4f}), next token "
              f"agrees {agree:.4f} over {T} tokens", flush=True)
    PICKS[0] = None
    json.dump(rep, open(f"{OUT}/check.json", "w"), indent=1)


# ---------------------------------------------------------------- run

def generate(m, tok, prompt, new):
    ids = tok(prompt, return_tensors="pt")["input_ids"]
    st = STORE[0]
    steps, toks, tops = [], [], []
    past, x = None, ids
    for i in range(new + 1):
        st.reset_stats()
        t = time.perf_counter()
        with torch.no_grad():
            out = m(input_ids=x, past_key_values=past, use_cache=True)
        dt = time.perf_counter() - t
        past = out.past_key_values
        lgt = out.logits[0, -1].float()
        steps.append(dict(st.s, seconds=dt, tokens_in=int(x.shape[1])))
        if i == new:
            break
        nt = int(lgt.argmax())
        v, j = lgt.topk(5)
        tops.append([v.tolist(), j.tolist()])
        toks.append(nt)
        if nt == tok.eos_token_id:
            break
        x = torch.tensor([[nt]])
    return {"prompt": prompt, "prompt_tokens": int(ids.shape[1]),
            "tokens": toks, "text": tok.decode(toks), "top5": tops,
            "steps": steps}


def run(a):
    torch.set_num_threads(a.threads)
    m, tok = build()
    STORE[0] = Store(a.cache_gb * 1e9 if a.cache_gb >= 0 else -1, a.port)
    sel = [int(i) for i in a.prompts.split(",")] if a.prompts else range(
        len(PROMPTS))
    out = {"args": vars(a), "piece_bytes": PIECE, "runs": []}
    path = f"{OUT}/gen_{a.tag}.json"
    for i in sel:
        r = generate(m, tok, PROMPTS[i], a.new)
        r["index"] = i
        out["runs"].append(r)
        pre, gen = r["steps"][0], r["steps"][1:-1] or r["steps"][1:]
        gs = sum(s["seconds"] for s in gen) / max(1, len(gen))
        gw = sum(s["wait"] for s in gen) / max(1, len(gen))
        gm = sum(s["bytes"] for s in gen) / max(1, len(gen)) / 1e6
        hit = sum(s["hit"] for s in gen) / max(1, sum(s["hit"] + s["miss"]
                                                       for s in gen))
        print(f"[{a.tag}] prompt {i}: {r['prompt_tokens']} prompt tokens "
              f"{pre['seconds']:.1f} s ({pre['bytes'] / 1e9:.2f} GB fetched); "
              f"{len(r['tokens'])} new tokens {gs:.2f} s/token (waiting "
              f"{gw:.2f}), {gm:.1f} MB/token, hits {hit:.3f}; "
              f"peak RSS {rss_gb():.1f} GB", flush=True)
        print("   " + repr(r["text"])[:400], flush=True)
        out["peak_rss_gb"] = rss_gb()
        json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


def compare(a):
    """Generations of two tags: same tokens? largest top-5 logit gap."""
    ra = json.load(open(f"{OUT}/gen_{a.ref}.json"))["runs"]
    for tag in a.tags.split(","):
        rb = {r["index"]: r for r in json.load(open(f"{OUT}/gen_{tag}.json"))
              ["runs"]}
        for x in ra:
            y = rb.get(x["index"])
            if y is None:
                continue
            n = min(len(x["tokens"]), len(y["tokens"]))
            same = x["tokens"][:n] == y["tokens"][:n]
            gap = max((abs(u - v) for s, t in zip(x["top5"][:n], y["top5"][:n])
                       for u, v in zip(s[0], t[0])), default=0.0)
            print(f"{a.ref} vs {tag} prompt {x['index']}: {n} tokens "
                  f"{'identical' if same else 'DIFFER'}, max top-5 logit "
                  f"diff {gap:.3g}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export")
    c = sub.add_parser("check")
    c.add_argument("--check-t", type=int, default=256)
    r = sub.add_parser("run")
    r.add_argument("--cache-gb", type=float, default=1.0,
                   help="LRU budget in GB; 0 = keep nothing, -1 = unlimited")
    r.add_argument("--port", type=int, default=None,
                   help="fetch from this port (shaper.py) instead of BANK")
    r.add_argument("--prompts", default=None, help="indices, e.g. 0,1")
    r.add_argument("--new", type=int, default=64)
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--tag", required=True)
    cp = sub.add_parser("compare")
    cp.add_argument("--ref", required=True)
    cp.add_argument("--tags", required=True)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"export": export, "check": check, "run": run, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
