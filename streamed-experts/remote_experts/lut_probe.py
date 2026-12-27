"""Lookup tables in place of the attention input projections, layers 0-3
of the released Qwen3.5-35B-A3B (2026-10-20: a hash from
the hidden state to precomputed projections).

Each layer's attention reads u = norm(x) (2048 numbers) and multiplies it
by its input projections P (linear attention: 12,352 rows; full
attention: 9,216). A lookup replaces u by a stored stand-in u' and so
P·u by a stored row P·u':
  tok   u' = mean u of the same token id over the fitting tokens (exact at
        layer 0, where u depends on the token id alone; Graef 2024,
        "Transformer tricks: Precomputing the first layer"). Ids never
        seen in the fitting tokens keep the exact u (share reported).
  vqK   u' = nearest of K centers (k-means on the fitting tokens).
  pqK   u split into chunks of 8 numbers, each replaced by the nearest of
        K centers for that chunk (product quantization, Jegou et al.
        2011; a learned hash as in MADDNESS, Blalock & Guttag 2021, can
        only be as close as the nearest center).
Per layer and method: relative error |P(u - u')| / |P u| on held-out
tokens, table MB (4-bit) and MB of rows a 1,024-token document touches,
and the end effect: held-out KL / top-1 against the exact model with that
layer (and all four together) fed from the lookup.
"""
import argparse
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import qwen_pieces as qp        # noqa: E402
import qwen_stage_a as qa       # noqa: E402

T0 = time.time()


def log(*x):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *x, flush=True)


def mb4(n):
    """MB of n weights at 4 bits with one 2-byte scale per 128."""
    return (n * 0.5 + n / 128 * 2) / 1e6


class Stop(Exception):
    pass


def attn_mod(ly):
    return getattr(ly, "self_attn", None) or ly.linear_attn


def projections(ly):
    m = attn_mod(ly)
    names = (("q_proj", "k_proj", "v_proj") if hasattr(m, "q_proj") else
             ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"))
    return [getattr(m, n).weight for n in names]


def rel_err(Ps, U, V, block=4096):
    """mean over tokens of |P(u - u')| / |P u| (in blocks)."""
    tot = 0.0
    for i in range(0, U.shape[0], block):
        y = proj(Ps, U[i:i + block])
        d = proj(Ps, V[i:i + block]) - y
        tot += float((d.norm(dim=-1) / y.norm(dim=-1)).sum())
    return tot / U.shape[0]


def proj(Ps, u):
    import torch.nn.functional as F
    import torch
    return torch.cat([F.linear(u.to(P.dtype), P).float() for P in Ps], -1)


def capture(model, rows, L, dev):
    """Attention inputs u of layers 0..L-1 for each row (stops the forward
    after layer L-1) -> per layer (N, H) bf16, and the token ids (N,)."""
    import torch
    lys = qa.layers(model)
    got = {i: [] for i in range(L)}
    hs = []
    for i in range(L):
        def pre(m, args, kwargs, i=i):
            u = kwargs.get("hidden_states", args[0] if args else None)
            got[i].append(u.reshape(-1, u.shape[-1]).to(torch.bfloat16))
        hs.append(attn_mod(lys[i]).register_forward_pre_hook(
            pre, with_kwargs=True))

    def stop(m, i, o):
        raise Stop
    hs.append(lys[L - 1].register_forward_hook(stop))
    ids = []
    try:
        with torch.no_grad():
            for x in rows:
                x = x.to(dev).long()
                ids.append(x.reshape(-1))
                try:
                    model(input_ids=x)
                except Stop:
                    pass
    finally:
        for h in hs:
            h.remove()
    return {i: torch.cat(v) for i, v in got.items()}, torch.cat(ids)


def kmeans(X, K, iters, gen, block=8192):
    """X (N, d) -> centers (K, d) fp32 (Lloyd, random start, empty clusters
    keep their old center)."""
    import torch
    N = X.shape[0]
    K = min(K, N)
    C = X[torch.randperm(N, generator=gen, device="cpu")[:K].to(X.device)
          ].float().clone()
    for _ in range(iters):
        a = assign(X, C, block)
        S = torch.zeros_like(C).index_add_(0, a, X.float())
        n = torch.zeros(K, device=X.device).index_add_(
            0, a, torch.ones(N, device=X.device))
        ok = n > 0
        C[ok] = S[ok] / n[ok, None]
    return C


def assign(X, C, block=8192):
    import torch
    cn = (C * C).sum(-1)
    out = []
    for i in range(0, X.shape[0], block):
        x = X[i:i + block].float()
        out.append((cn[None] - 2 * x @ C.T).argmin(-1))
    return torch.cat(out)


def pq_fit(X, K, iters, gen, chunk=8, group=32, block=16384):
    """Per chunk of `chunk` numbers: K centers -> (C, K, chunk)."""
    import torch
    N, H = X.shape
    nc = H // chunk
    Xc = X.view(N, nc, chunk)
    cents = []
    for g in range(0, nc, group):
        xs = Xc[:, g:g + group].transpose(0, 1).float()       # (G, N, c)
        G = xs.shape[0]
        Kk = min(K, N)
        idx = torch.randperm(N, generator=gen)[:Kk].to(X.device)
        C = xs[:, idx].clone()                                 # (G, K, c)
        for _ in range(iters):
            S = torch.zeros_like(C)
            n = torch.zeros(G, Kk, device=X.device)
            for i in range(0, N, block):
                xb = xs[:, i:i + block]
                a = torch.cdist(xb, C).argmin(-1)              # (G, b)
                S.scatter_add_(1, a[..., None].expand(-1, -1, chunk), xb)
                n.scatter_add_(1, a, torch.ones_like(a, dtype=n.dtype))
            ok = n > 0
            C[ok] = S[ok] / n[ok][:, None]
        cents.append(C)
    return torch.cat(cents)                                    # (nc, K, c)


def pq_apply(X, cents, block=16384):
    """-> (u' (N, H) fp32, codes (N, nc))."""
    import torch
    N, H = X.shape
    nc, K, c = cents.shape
    outs, codes = [], []
    for i in range(0, N, block):
        xb = X[i:i + block].float().view(-1, nc, c).transpose(0, 1)
        a = torch.cdist(xb, cents).argmin(-1)                  # (nc, b)
        outs.append(cents.gather(1, a[..., None].expand(-1, -1, c))
                    .transpose(0, 1).reshape(-1, H))
        codes.append(a.T)
    return torch.cat(outs), torch.cat(codes)


class Method:
    """Fitted stand-in for one layer: u -> u' and the row ids it reads."""

    def __init__(self, kind, K=None):
        self.kind, self.K = kind, K
        self.name = kind if K is None else f"{kind}{K}"

    def fit(self, U, ids, V, gen, iters):
        import torch
        if self.kind == "tok":
            S = torch.zeros(V, U.shape[1], device=U.device)
            S.index_add_(0, ids, U.float())
            n = torch.zeros(V, device=U.device).index_add_(
                0, ids, torch.ones_like(ids, dtype=torch.float))
            self.seen = n > 0
            self.table = (S / n.clamp_min(1)[:, None]).to(torch.bfloat16)
        elif self.kind == "vq":
            self.C = kmeans(U, self.K, iters, gen)
        else:
            self.cents = pq_fit(U, self.K, iters, gen)
        return self

    def apply(self, U, ids):
        """-> (u' fp32, row keys per token (N, r) long, share exact)."""
        import torch
        if self.kind == "tok":
            ok = self.seen[ids]
            out = torch.where(ok[:, None], self.table[ids].float(),
                              U.float())
            return out, ids[:, None], float((~ok).float().mean())
        if self.kind == "vq":
            a = assign(U, self.C)
            return self.C[a], a[:, None], 0.0
        out, codes = pq_apply(U, self.cents)
        nc = codes.shape[1]
        keys = codes + torch.arange(nc, device=U.device) * self.K
        return out, keys, 0.0

    def rows_total(self, V):
        if self.kind == "tok":
            return V
        if self.kind == "vq":
            return self.K
        return self.cents.shape[0] * self.K


def held_kl(model, held, dev, swap_layers, methods, batch):
    """KL(exact || lookup) and top-1 agreement over all held-out tokens,
    with the listed layers fed from their methods."""
    import torch
    import torch.nn.functional as F
    lys = qa.layers(model)
    R = {"ids": None, "on": False}

    def make(meth):
        def pre(m, args, kwargs):
            if not R["on"]:
                return None
            u = kwargs.get("hidden_states", args[0] if args else None)
            B, T, H = u.shape
            v, _, _ = meth.apply(u.reshape(-1, H), R["ids"])
            kwargs["hidden_states"] = v.to(u.dtype).view(B, T, H)
            return args, kwargs
        return pre
    hs = [attn_mod(lys[li]).register_forward_pre_hook(
        make(methods[li]), with_kwargs=True) for li in swap_layers]
    kl = agree = n = 0.0
    try:
        with torch.no_grad():
            for i in range(0, held.shape[0], batch):
                x = held[i:i + batch].to(dev).long()
                R["on"] = False
                ref = model(input_ids=x).logits.float()
                R["on"], R["ids"] = True, x.reshape(-1)
                out = model(input_ids=x).logits.float()
                lp, lq = F.log_softmax(ref, -1), F.log_softmax(out, -1)
                kl += float((lp.exp() * (lp - lq)).sum())
                agree += float((ref.argmax(-1) == out.argmax(-1)).sum())
                n += x.numel()
    finally:
        for h in hs:
            h.remove()
    return kl / n, agree / n


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--fit-rows", type=int, default=128)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--vq", default="1024,4096,16384")
    ap.add_argument("--pq", default="16,256")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--eval-docs", type=int, default=32)
    ap.add_argument("--held-t", type=int, default=qp.HELD_T)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cpu" if a.tiny else "cuda"
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    model, tok = qa.load(a, dev)
    V = model.lm_head.weight.shape[0]
    H = model.config.hidden_size
    L = a.layers
    lys = qa.layers(model)
    kinds = [type(attn_mod(lys[i])).__name__ for i in range(L)]
    log(f"layers 0-{L - 1}: {kinds}")

    held, held_hash = qp.held_out(tok, a)
    held = held[:a.eval_docs]
    mix = qp.Mix(tok, 4242, 8, a.seq, a.tiny, exclude=held_hash)
    rows = [mix.next("cpu")[0] for _ in range(max(1, a.fit_rows // 8))]
    del mix
    U, ids = capture(model, rows, L, dev)
    Uh, ids_h = capture(model, [held[i:i + a.batch] for i in
                                range(0, held.shape[0], a.batch)], L, dev)
    log(f"fit tokens {ids.numel():,}, held-out tokens {ids_h.numel():,} "
        f"({held.shape[0]} documents of {held.shape[1]})")

    plan = [Method("tok")]
    plan += [Method("vq", int(k)) for k in a.vq.split(",") if k]
    plan += [Method("pq", int(k)) for k in a.pq.split(",") if k]
    gen = torch.Generator().manual_seed(0)
    res = {"args": vars(a), "kinds": kinds, "layers": {}, "end": {}}
    fitted = {m.name: {} for m in plan}
    nd, T = held.shape
    for li in range(L):
        Ps = projections(lys[li])
        rows_out = sum(P.shape[0] for P in Ps)
        r = {"proj_rows": rows_out, "matrix_MB": mb4(rows_out * H)}
        for m in plan:
            t = time.time()
            m2 = Method(m.kind, m.K).fit(U[li], ids, V, gen, a.iters)
            fitted[m.name][li] = m2
            v, keys, exact = m2.apply(Uh[li], ids_h)
            err = rel_err(Ps, Uh[li], v)
            del v
            kd = keys.view(nd, T, -1)
            touched = sum(len(torch.unique(kd[d])) for d in range(nd)) / nd
            r[m.name] = {"rel_err": err, "exact_share": exact,
                         "table_MB": mb4(m2.rows_total(V) * rows_out),
                         "doc_rows": touched,
                         "doc_MB": mb4(touched * rows_out),
                         "fit_s": round(time.time() - t, 1)}
            q = r[m.name]
            log(f"layer {li} {m.name}: rel err {err:.4f} (exact for "
                f"{exact:.3f}), table {q['table_MB']:.1f} MB vs matrix "
                f"{r['matrix_MB']:.1f} MB, per document {touched:.0f} rows "
                f"= {q['doc_MB']:.2f} MB")
        res["layers"][li] = r
    del U
    gc_free(dev)
    for m in plan:
        for swap in [[li] for li in range(L)] + [list(range(L))]:
            kl, ag = held_kl(model, held, dev, swap, fitted[m.name], a.batch)
            key = f"{m.name} layers {','.join(map(str, swap))}"
            res["end"][key] = {"kl": kl, "top1": ag}
            log(f"end effect {key}: held KL {kl:.4f}, top-1 {ag:.4f}")
    torch.save(res, a.out)
    print(f"done: lut probe -> {a.out}", flush=True)


def gc_free(dev):
    import gc
    import torch
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
