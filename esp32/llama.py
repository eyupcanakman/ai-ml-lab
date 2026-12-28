"""The llama2.c model (Karpathy's model.py, rewritten small), used for two things:
1. loading stories260K.pt and measuring its loss on our val split (1.3028 at window 128);
2. our own dense baselines, trained with the same recipe.

Shapes follow llama2.c: RMSNorm (eps 1e-5), rotary position angles with base 10000, grouped
key/value heads, SwiGLU feed-forward (hidden = multiple_of-rounded 2/3 of 4*dim), output
matrix tied to the token table. Attention is computed in fp32 with an explicit causal mask,
so the MPS bf16 attention bug cannot touch it.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Cfg:
    dim: int = 64
    n_layers: int = 5
    n_heads: int = 8
    n_kv_heads: int = 4
    vocab_size: int = 512
    multiple_of: int = 4
    max_seq_len: int = 512
    dropout: float = 0.0
    hidden_dim: int = 0  # 0 = llama2.c rule
    window: int = 0  # 0 = full causal; W = each position sees only the last W tokens (ring KV cache on the device)
    # network experts: the feed-forward of layer fetch_layer is replaced by fetch_k experts picked from a
    # server bank of pk_sub**2 experts (one hidden unit each: an up row and a down row of dim numbers)
    fetch_layer: int = -1  # -1 = dense model
    fetch_layers: str = ""  # several fetch layers ("1,3"): one chained round trip each; overrides fetch_layer
    # where each fetch layer's routing query reads from:
    #  -2 = ffn_norm(x after attention) (the original design, one round trip per fetch layer, after attention)
    #  -1 = attention_norm(x), the block input: the request can go out before attention and travel while
    #       the chip computes attention (same token, nothing about future tokens)
    #  L >= 0 = every fetch layer routes from the residual entering block L (weightless RMS norm), so all
    #       banks' rows come back in ONE round trip sent after block L-1; experts still act on their own input
    route_from: int = -2
    pk_sub: int = 256  # subkeys per half; bank size = pk_sub ** 2
    pk_dim: int = 32  # dims per half of the routing vector
    pk_topk: int = 32  # candidates kept per half before the final pick
    fetch_k: int = 256  # experts fetched per token (one round trip)
    pk_cos: int = 1  # 1 = cosine routing: unit-length query halves and subkeys, times a learned temperature <= pk_tmax
    pk_tmax: float = 30.0


def ffn_hidden(c):
    if c.hidden_dim:
        return c.hidden_dim
    h = int(2 * (4 * c.dim) / 3)
    return c.multiple_of * ((h + c.multiple_of - 1) // c.multiple_of)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def rope_tables(hd, n, base=10000.0):
    freqs = 1.0 / (base ** (torch.arange(0, hd, 2)[: hd // 2].float() / hd))
    ang = torch.outer(torch.arange(n).float(), freqs)
    return torch.cos(ang), torch.sin(ang)


def rope(x, cos, sin):
    # x: (B, T, H, hd); pairs (2i, 2i+1) rotate together, as in llama2.c
    xr = x.float().reshape(*x.shape[:-1], -1, 2)
    a, b = xr[..., 0], xr[..., 1]
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    out = torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(3)
    return out.type_as(x)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.nh, self.nkv = c.n_heads, c.n_kv_heads
        self.hd = c.dim // c.n_heads
        self.wq = nn.Linear(c.dim, self.nh * self.hd, bias=False)
        self.wk = nn.Linear(c.dim, self.nkv * self.hd, bias=False)
        self.wv = nn.Linear(c.dim, self.nkv * self.hd, bias=False)
        self.wo = nn.Linear(self.nh * self.hd, c.dim, bias=False)
        self.drop = c.dropout
        self.window = c.window

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.nh, self.hd)
        k = self.wk(x).view(B, T, self.nkv, self.hd)
        v = self.wv(x).view(B, T, self.nkv, self.hd)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        rep = self.nh // self.nkv
        k = k.repeat_interleave(rep, dim=2)
        v = v.repeat_interleave(rep, dim=2)
        if x.device.type == "cuda" and not self.window:
            # CUDA: fused causal attention in the autocast dtype (flash/mem-efficient kernels)
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            o = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0.0)
            o = self.wo(o.transpose(1, 2).reshape(B, T, -1))
            if self.training and self.drop:
                o = F.dropout(o, self.drop)
            return o
        q, k, v = (t.transpose(1, 2).float() for t in (q, k, v))
        s = (q @ k.transpose(-1, -2)) / math.sqrt(self.hd)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
        if self.window:
            mask |= torch.ones(T, T, dtype=torch.bool, device=x.device).tril(-self.window)
        s = s.masked_fill(mask, float("-inf"))
        p = F.softmax(s, dim=-1)
        if self.training and self.drop:
            p = F.dropout(p, self.drop)
        o = (p @ v).transpose(1, 2).reshape(B, T, -1).type_as(x)
        o = self.wo(o)
        if self.training and self.drop:
            o = F.dropout(o, self.drop)
        return o


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = ffn_hidden(c)
        self.w1 = nn.Linear(c.dim, h, bias=False)
        self.w2 = nn.Linear(h, c.dim, bias=False)
        self.w3 = nn.Linear(c.dim, h, bias=False)
        self.drop = c.dropout

    def forward(self, x):
        o = self.w2(F.silu(self.w1(x)) * self.w3(x))
        if self.training and self.drop:
            o = F.dropout(o, self.drop)
        return o


class FetchFFN(nn.Module):
    """Feed-forward made of experts fetched from a server bank (product-key routing, as in PKM/PEER).

    On the device: the routing projection (dim -> 2*pk_dim) and the two subkey tables (pk_sub x pk_dim).
    Each half scores its subkeys, keeps its best pk_topk, the pk_topk**2 sums are ranked and the best
    fetch_k expert ids (i1 * pk_sub + i2) are requested in one round trip. The server returns, per id,
    an up row u and a down row d (dim numbers each) and does no arithmetic. Output:
        sum_i g_i * gelu(u_i . x) * d_i,  g = softmax of the fetch_k routing scores.
    """

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.query = nn.Linear(c.dim, 2 * c.pk_dim, bias=False)
        self.keys = nn.Parameter(torch.randn(2, c.pk_sub, c.pk_dim) / math.sqrt(c.pk_dim))
        # cosine routing (added after run 1 collapsed: routing vector rms grew to 822, scores to the
        # thousands, and every token picked the same 32 large-norm subkeys per half)
        self.log_t = nn.Parameter(torch.tensor(math.log(10.0))) if c.pk_cos else None
        n = c.pk_sub ** 2
        self.up = nn.Embedding(n, c.dim)  # server bank
        self.down = nn.Embedding(n, c.dim)  # server bank
        self.drop = c.dropout
        self.usage = None  # set by evaluate() to count how often each expert is fetched

    def route(self, x):
        c = self.c
        q = self.query(x).float().view(-1, 2, c.pk_dim)
        if self.usage is not None:  # health stats during evaluate(): raw routing vector size
            self.stats["qrms"] += q.pow(2).mean().item() * len(q)
        k = self.keys.float()
        if self.log_t is not None:
            q = F.normalize(q, dim=-1) * self.log_t.float().exp().clamp(max=c.pk_tmax)
            k = F.normalize(k, dim=-1)
        s = torch.einsum("nhd,hkd->nhk", q, k)  # (N, 2, pk_sub)
        v, i = s.topk(c.pk_topk, dim=-1)  # (N, 2, t)
        comb = (v[:, 0, :, None] + v[:, 1, None, :]).flatten(1)  # (N, t*t)
        sc, j = comb.topk(c.fetch_k, dim=-1)
        ids = i[:, 0].gather(1, j // c.pk_topk) * c.pk_sub + i[:, 1].gather(1, j % c.pk_topk)
        return sc, ids

    def forward(self, x, rx=None):
        B, T, D = x.shape
        xf = x.reshape(-1, D)
        sc, ids = self.route(xf if rx is None else rx.reshape(-1, D))
        if self.usage is not None:
            self.usage += torch.bincount(ids.flatten(), minlength=self.usage.numel())
        g = F.softmax(sc, dim=-1)
        if self.usage is not None:  # health stats: how peaked the gates are
            self.stats["gmax"] += g.max(-1).values.sum().item()
            self.stats["n"] += len(g)
        g = g.type_as(x)
        u = self.up(ids).type_as(x)  # (N, K, D)
        a = F.gelu(torch.einsum("nkd,nd->nk", u, xf)) * g
        o = torch.einsum("nk,nkd->nd", a, self.down(ids).type_as(x)).view(B, T, D)
        if self.training and self.drop:
            o = F.dropout(o, self.drop)
        return o


class Block(nn.Module):
    def __init__(self, c, fetch=False):
        super().__init__()
        self.attention = Attention(c)
        self.feed_forward = FetchFFN(c) if fetch else FeedForward(c)
        self.attention_norm = RMSNorm(c.dim)
        self.ffn_norm = RMSNorm(c.dim)

    def forward(self, x, cos, sin, shared=None):
        h = self.attention_norm(x)
        x = x + self.attention(h, cos, sin)
        if isinstance(self.feed_forward, FetchFFN):
            rf = self.feed_forward.c.route_from
            rx = h if rf == -1 else (shared if rf >= 0 else None)
            return x + self.feed_forward(self.ffn_norm(x), rx)
        return x + self.feed_forward(self.ffn_norm(x))


class Llama(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.tok_embeddings = nn.Embedding(c.vocab_size, c.dim)
        fl = {int(v) for v in c.fetch_layers.split(",")} if c.fetch_layers else {c.fetch_layer}
        self.layers = nn.ModuleList(Block(c, i in fl) for i in range(c.n_layers))
        assert c.route_from < 0 or c.route_from <= min(fl), "one-request routing must read a state before the first fetch layer"
        self.norm = RMSNorm(c.dim)
        self.output = nn.Linear(c.dim, c.vocab_size, bias=False)
        self.output.weight = self.tok_embeddings.weight
        cos, sin = rope_tables(c.dim // c.n_heads, c.max_seq_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        # llama2.c: scaled init for the residual output projections
        for n, p in self.named_parameters():
            if n.endswith("w3.weight") or n.endswith("wo.weight") or n.endswith("down.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * c.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def device_params(self):
        """Numbers stored on the ESP32: everything except the server bank (up/down rows)."""
        bank = sum(p.numel() for n, p in self.named_parameters() if n.endswith(("up.weight", "down.weight")))
        return self.n_params() - bank

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        x = self.tok_embeddings(idx)
        if self.training and self.c.dropout:
            x = F.dropout(x, self.c.dropout)
        shared, rf = None, self.c.route_from
        for i, b in enumerate(self.layers):
            if i == rf:  # one-request routing: the state every fetch layer routes from
                shared = F.rms_norm(x, (x.shape[-1],), eps=1e-5)
            x = b(x, self.cos[:T], self.sin[:T], shared)
        logits = self.output(self.norm(x)).float()
        if targets is None:
            return logits
        return F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.reshape(-1))


def load_llama2c(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = dict(ck["model_args"])
    a["dropout"] = 0.0
    m = Llama(Cfg(**a))
    sd = {k.removeprefix("_orig_mod."): v for k, v in ck["model"].items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return m, ck
