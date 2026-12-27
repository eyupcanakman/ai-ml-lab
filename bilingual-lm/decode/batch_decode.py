"""Batched greedy decoding with head A (2026-10-13): faster
tests where the results do not change.

spec_decode.decode runs one sequence at a time: one forward pass per new
token, so a 52M model on the Mac GPU spends most of each pass on kernel
launches, not arithmetic. Here B sequences step together: one forward pass
computes the next token of all of them.

Each sequence keeps its own position. Per block, B rows of the cache are
preallocated; a sequence's new B / C rows are written at its own position
and its attention mask admits only keys at or before that position, so the
padding after a shorter prompt (and anything a finished sequence leaves) is
never read. The arithmetic per row is kv_cache.block_rows' (same layers,
same order); only the batch shape and the masked key range differ, so the
tokens equal decode(..., heads=1, temp=0, kv=True) up to float rounding in
near-ties (check_batch_decode.py compares them item by item).

Same semantics as decode: stop(new_tokens) is checked before every step;
doc_end ends a sequence and is not part of its output; at most n_new
tokens.
"""
import torch
import torch.nn.functional as F

from build_token_model import rope_tables
from kv_cache import KVCache


def _rope(x, cos, sin):
    """build_token_model.apply_rope with one position per batch row:
    cos, sin (B, n, d/2)."""
    c, s = cos[:, None], sin[:, None]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


class BatchCache:
    def __init__(self, m, B, T):
        KVCache(m)                       # same model-level option checks
        self.m, self.B, self.T = m, B, T
        dev = m.emb.weight.device
        H = m.fc1.weight.shape[0]
        self.tok = torch.zeros(B, T, dtype=torch.long, device=dev)
        self.k, self.v, self.cin = [], [], []
        for b in m.blocks:
            self.k.append(torch.zeros(B, b.h, T, b.dq, device=dev))
            self.v.append(torch.zeros(B, b.h, T, H // b.h, device=dev))
            self.cin.append(torch.zeros(B, T, H, device=dev))
        self.ar = torch.arange(B, device=dev)

    def _block(self, i, b, x, pos, n, v1):
        """kv_cache.block_rows for B rows at positions pos[r] .. pos[r]+n-1.
        Prefill: n > 1 with pos = 0 for every row. Decode: n = 1."""
        KVCache_check(b)
        B, _, H = x.shape
        dev = x.device
        x_in = x
        idx = pos[:, None] + torch.arange(n, device=dev)            # (B, n)
        if hasattr(b, "cv"):
            k = b.cv.kernel_size[0]
            pidx = pos[:, None] + torch.arange(-(k - 1), 0, device=dev)
            prev = self.cin[i][self.ar[:, None], pidx.clamp(min=0)]
            prev = prev * (pidx >= 0)[..., None]       # zeros before position 0
            xs = torch.cat([prev, x], 1)
            x = x + b.cv(xs.transpose(1, 2)).transpose(1, 2)
        hn = b.n1(x)
        qkv = b.Wqkv(hn)
        sp = lambda z, w: z.view(B, n, b.h, w).transpose(1, 2)
        q = sp(qkv[..., :b.qk // 2], b.dq)
        kk = sp(qkv[..., b.qk // 2:b.qk], b.dq)
        v = sp(qkv[..., b.qk:], H // b.h)
        v_own = v
        if b.qk_norm:
            q, kk = b.qn(q), b.kn(kk)
        if b.vres and v1 is not None:
            v = 0.5 * (v + v1)
        top = int(idx.max()) + 1
        if b.rope_cos.shape[0] < top:
            b.rope_cos, b.rope_sin = rope_tables(b.dq, top + 512, dev)
        cos, sin = b.rope_cos[idx], b.rope_sin[idx]
        r = b.nope
        q = torch.cat([q[:, :r], _rope(q[:, r:], cos, sin)], 1)
        kk = torch.cat([kk[:, :r], _rope(kk[:, r:], cos, sin)], 1)
        rows = self.ar[:, None].expand(B, n)
        self.k[i][rows, :, idx] = kk.transpose(1, 2)
        self.v[i][rows, :, idx] = v.transpose(1, 2)
        self.cin[i][rows, idx] = x_in
        # key j is visible to the query at position idx iff j <= idx
        mask = (torch.arange(top, device=dev)[None, None, :]
                <= idx[:, :, None])[:, None]                       # (B,1,n,top)
        out = F.scaled_dot_product_attention(
            q, self.k[i][:, :, :top], self.v[i][:, :, :top], attn_mask=mask)
        x = x + out.transpose(1, 2).flatten(2)
        x = x + b.mlp(b.n2(x))
        return x, v_own

    def step(self, toks, pos):
        """toks (B, n) at positions pos .. pos+n-1 -> trunk rows (B, n, H)."""
        m = self.m
        B, n = toks.shape
        dev = toks.device
        idx = pos[:, None] + torch.arange(n, device=dev)
        self.tok[self.ar[:, None].expand(B, n), idx] = toks
        sidx = idx[:, :, None] + torch.arange(-(m.K - 1), 1, device=dev)
        e = m.emb(self.tok[self.ar[:, None, None], sidx.clamp(min=0)])
        e = e * (sidx >= 0)[..., None]                 # zeros before position 0
        h = m.fc1(m.lnorm(e.flatten(2)))               # (B, n, K*E) -> H
        v1 = None
        for i, b in enumerate(m.blocks):
            h, vown = self._block(i, b, h, pos, n, v1)
            if v1 is None:
                v1 = vown
        return h


def KVCache_check(b):
    """the block options kv_cache.block_rows supports (it asserts the same)"""
    assert not (b.parallel or b.no_attn or b.no_mlp or hasattr(b, "vmix")
                or hasattr(b, "n3") or hasattr(b, "n4") or hasattr(b, "gate")
                or hasattr(b, "rz") or hasattr(b, "router")
                or hasattr(b, "cvabc"))


@torch.no_grad()
def greedy_batch(m, prompts, n_new, stop=None, doc_end=None, batch=32):
    """Greedy head-A continuations of every prompt (lists of token ids).
    Returns a list of token lists in the prompts' order."""
    dev = m.emb.weight.device
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    for c in range(0, len(order), batch):
        ids = order[c:c + batch]
        ps = [prompts[i] for i in ids]
        B, L = len(ps), max(len(p) for p in ps)
        cache = BatchCache(m, B, L + n_new + 1)
        toks = torch.tensor([p + [0] * (L - len(p)) for p in ps], device=dev)
        lens = torch.tensor([len(p) for p in ps], device=dev)
        h = cache.step(toks, torch.zeros(B, dtype=torch.long, device=dev))
        h = h[torch.arange(B, device=dev), lens - 1]     # last prompt row
        nxt = m.head(m.fnorm(h)).float().argmax(-1)
        gen = [[] for _ in range(B)]
        live = [not (stop and stop([])) for _ in range(B)]
        pos = lens.clone()
        while any(live):
            nx = nxt.tolist()
            for r in range(B):
                if not live[r]:
                    continue
                if doc_end is not None and nx[r] == doc_end:
                    live[r] = False
                    continue
                gen[r].append(nx[r])
                if len(gen[r]) >= n_new or (stop and stop(gen[r])):
                    live[r] = False
            if not any(live):
                break
            # finished rows keep stepping (their outputs are ignored), so
            # the batch shape stays fixed
            h = cache.step(nxt[:, None], pos)
            pos = pos + 1
            nxt = m.head(m.fnorm(h[:, 0])).float().argmax(-1)
        for r, i in enumerate(ids):
            out[i] = gen[r]
    return out
