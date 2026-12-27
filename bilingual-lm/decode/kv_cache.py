"""#5 KV cache for checked decoding (2026-10-11).

Without a cache every pass recomputes the whole sequence. With it, a pass
computes only the rows that are new: the token committed last pass plus the
drafts being checked (trunk), and a few rows per branch.

What each block keeps per position (everything later rows read):
  - the block's INPUT row, for the short causal mixing over 3 positions
    (canon conv),
  - its B row (after the score norm and the position rotation) and its C
    row (after the value-residual mix with block 0), for attention,
  - block 0's own C rows (every later block and every branch mixes them in),
  - the trunk's raw output rows (branch B's input).

Rollback: trunk rows computed for drafts that head A rejected are cut off
(truncate). Branch rows never need cutting: a branch's row is stored only
once the token fed to it is committed. Branch k (0-based) at position i is
fed token i+k+1, so with committed tokens 0..p+1 its rows i <= p-k are final
and rows p-k+1..p are recomputed next pass.

Only the options this model family uses are implemented; anything else
asserts, so a different model fails loudly instead of decoding wrongly.
"""
import torch
import torch.nn.functional as F

from build_token_model import apply_rope, rope_tables


def _cat(a, b, dim):
    return b if a is None else torch.cat([a, b], dim)


def block_rows(b, x, start, kc, vc, cin, v1):
    """New rows x (1, n, H) at positions start..start+n-1 through Block b.
    kc / vc: cached B / C rows (1, heads, start, w) or None; cin: cached
    input rows (1, start, H) or None; v1: block 0's C rows for the NEW
    positions (None in block 0). Returns (out rows, new B rows, new mixed C
    rows, new own C rows, the input rows to cache)."""
    assert not (b.parallel or b.no_attn or b.no_mlp or hasattr(b, "vmix")
                or hasattr(b, "n3") or hasattr(b, "n4")
                or hasattr(b, "gate")     # attention gates: not cached here
                # 2026-10-12 screen arms, not cached here: an inserted
                # block's rz scale (--grow-blocks), routed experts
                # (--moe-upcycle), the A/B/C conv (it would need 2 cached
                # pre-conv A/B/C rows per block, --conv-abc)
                or hasattr(b, "rz") or hasattr(b, "router")
                or hasattr(b, "cvabc"))
    _, n, H = x.shape
    x_in = x
    if hasattr(b, "cv"):
        k = b.cv.kernel_size[0]
        prev = cin[:, -(k - 1):] if cin is not None else x[:, :0]
        pad = (k - 1) - prev.shape[1]                    # sequence start
        xs = torch.cat([x.new_zeros(1, pad, H), prev, x], 1) if pad else \
            torch.cat([prev, x], 1)
        # one conv call over the k-1 cached rows + the new rows = n outputs
        # (fewer GPU launches than a tap-by-tap loop; launches, not
        # arithmetic, set the speed at batch 1)
        x = x + b.cv(xs.transpose(1, 2)).transpose(1, 2)
    hn = b.n1(x)
    qkv = b.Wqkv(hn)
    sp = lambda z, w: z.view(1, n, b.h, w).transpose(1, 2)
    q = sp(qkv[..., :b.qk // 2], b.dq)
    kk = sp(qkv[..., b.qk // 2:b.qk], b.dq)
    v = sp(qkv[..., b.qk:], H // b.h)
    v_own = v
    if b.qk_norm:
        q, kk = b.qn(q), b.kn(kk)
    if b.vres and v1 is not None:
        v = 0.5 * (v + v1)
    if b.rope_cos.shape[0] < start + n:                  # past the window
        c, s = rope_tables(b.dq, start + n + 512, x.device)
        b.rope_cos, b.rope_sin = c, s
    cos, sin = b.rope_cos[start:start + n], b.rope_sin[start:start + n]
    r = b.nope
    q = torch.cat([q[:, :r], apply_rope(q[:, r:], cos, sin)], 1)
    kk = torch.cat([kk[:, :r], apply_rope(kk[:, r:], cos, sin)], 1)
    K, V = _cat(kc, kk, 2), _cat(vc, v, 2)
    # row i (position start+i) sees every position <= start+i; one new row
    # (the common case) sees everything, so it needs no mask
    mask = None if n == 1 else torch.ones(
        n, start + n, dtype=torch.bool, device=x.device).tril(diagonal=start)
    out = F.scaled_dot_product_attention(q, K, V, attn_mask=mask)
    out = out.transpose(1, 2).flatten(2)
    if hasattr(b, "gate"):
        out = out * (getattr(b, "gate_mult", 1.0) * torch.sigmoid(b.gate(hn)))
    x = x + out
    x = x + b.mlp(b.n2(x))
    return x, kk, v, v_own, x_in


class KVCache:
    """Decoding state of one sequence for a TokenModel with chained
    branches (m.mtp). Batch 1."""

    def __init__(self, m):
        # --char-emb: the lookups here read m.emb, not E + gate * CharCNN
        assert not (m.doc_mask or hasattr(m, "hash") or hasattr(m, "vemb")
                    or hasattr(m, "qkemb") or hasattr(m, "eskip")
                    or hasattr(m, "hgate") or hasattr(m, "lgate")
                    or hasattr(m, "charcnn"))
        self.m = m
        nb, nm = len(m.blocks), len(getattr(m, "mtp", []))
        self.tok = []                        # tokens with cached trunk rows
        self.k, self.v, self.cin = [None] * nb, [None] * nb, [None] * nb
        self.v1 = None                       # block 0's own C rows
        self.h = None                        # trunk raw output rows
        # per branch: finalized row count, its B/C/input rows, its outputs
        self.bn = [0] * nm
        self.bk, self.bv = [None] * nm, [None] * nm
        self.bcin, self.bg = [None] * nm, [None] * nm

    def __len__(self):
        return len(self.tok)

    def extend(self, new):
        """Run the trunk on new tokens appended after the cached ones;
        returns their raw output rows (1, n, H)."""
        m, start = self.m, len(self.tok)
        toks, n, K = self.tok + list(new), len(new), m.K
        lo = max(0, start - (K - 1))
        e = m.emb(torch.tensor([toks[lo:start + n]],
                               device=m.emb.weight.device))
        e = F.pad(e, (0, 0, (K - 1) - (start - lo), 0))  # zeros before 0
        rec = e.unfold(1, K, 1).permute(0, 1, 3, 2).flatten(2)   # (1,n,K*E)
        h = m.fc1(m.lnorm(rec))
        v1 = None
        for i, b in enumerate(m.blocks):
            h, kk, vv, vown, xin = block_rows(b, h, start, self.k[i],
                                              self.v[i], self.cin[i], v1)
            if v1 is None:
                v1 = vown
            self.k[i] = _cat(self.k[i], kk, 2)
            self.v[i] = _cat(self.v[i], vv, 2)
            self.cin[i] = _cat(self.cin[i], xin, 1)
        self.v1 = _cat(self.v1, v1, 2)
        self.h = _cat(self.h, h, 1)
        self.tok = toks
        return h

    def truncate(self, L):
        """Keep the trunk rows of positions 0..L-1 (drop rejected drafts)."""
        self.tok = self.tok[:L]
        self.k = [t[:, :, :L] for t in self.k]
        self.v = [t[:, :, :L] for t in self.v]
        self.cin = [t[:, :L] for t in self.cin]
        self.v1, self.h = self.v1[:, :, :L], self.h[:, :L]
        assert all(n <= L for n in self.bn)

    def branch(self, k, p, feeds, g_prev):
        """Branch k's rows for positions bn[k]..p. feeds[i] = the token fed
        at position i (committed or drafted); g_prev = the previous stream's
        rows for positions bn[k]..p (trunk rows for k = 0). Stores the rows
        whose feed tokens are committed (positions <= p-k) and returns all
        computed rows (1, p - bn[k] + 1, H)."""
        m, b, s = self.m, self.m.mtp[k], self.bn[k]
        fd = torch.tensor([feeds[s:p + 1]], device=m.emb.weight.device)
        x = g_prev + b.nxt(m.emb(fd))
        g, kk, vv, _, xin = block_rows(b, x, s, self.bk[k], self.bv[k],
                                       self.bcin[k], self.v1[:, :, s:p + 1])
        keep = (p - k) - s + 1                   # rows with committed feeds
        if keep > 0:
            self.bk[k] = _cat(self.bk[k], kk[:, :, :keep], 2)
            self.bv[k] = _cat(self.bv[k], vv[:, :, :keep], 2)
            self.bcin[k] = _cat(self.bcin[k], xin[:, :keep], 1)
            self.bg[k] = _cat(self.bg[k], g[:, :keep], 1)
            self.bn[k] = s + keep
        return g

    def draft(self, seq, p, n_br, temp, gen, gate=0.0):
        """spec_decode.draft with cached rows: same drafts, same
        distributions, same gate rule. seq = committed tokens (length p+2)."""
        m = self.m
        toks, qs, rows = [], [], {}
        for k in range(n_br):
            s = self.bn[k]
            full = seq + toks
            feeds = [None] * s + [full[i + k + 1] for i in range(s, p + 1)]
            if k == 0:
                g_prev = self.h[:, s:p + 1]
            else:
                # previous branch: stored rows up to its bn, then the rows
                # it computed this pass (which start at its old bn)
                c0, got = rows[k - 1]
                stored = self.bg[k - 1][:, s:c0] if s < c0 else None
                g_prev = _cat(stored, got[:, max(0, s - c0):], 1)
            c0 = self.bn[k]
            g = self.branch(k, p, feeds, g_prev)
            rows[k] = (c0, g)
            lg = m.head(m.mtp[k].fnorm(g[:, -1]))[0].float()
            if temp == 0:
                q, d = None, int(lg.argmax())
                conf = F.softmax(lg, -1)[d].item() if gate else 1.0
            else:
                q = F.softmax(lg / temp, -1)
                d = int(torch.multinomial(q.cpu(), 1, generator=gen))
                conf = q[d].item() if gate else 1.0
            toks.append(d)
            qs.append(q)
            if conf < gate:
                break
        return toks, qs
