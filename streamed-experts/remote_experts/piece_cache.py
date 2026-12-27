"""Usage statistics -> browser cache (2026-10-21): if the
pieces most documents use were already cached in the browser, how much of
a new document's piece download would they cover?

Uses the routing records the QWEN_WS end evals saved (64 held-out
documents x 1,024 tokens x 16 pieces, every layer). Half the documents
(even) stand in for the usage statistics: pieces ranked by how many of
them used each piece (all layers in one ranking). The other half (odd)
are the new documents: share of their unique pieces, and MB, already in
the top-N cached pieces. Light CPU.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PIECE_B = 104_448               # one 32-unit piece, 4-bit (qwen_ws.piece_bytes)
CACHE_MB = (128, 256, 512, 1024, 2048, 4096)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(
        HERE, "..", "results", "remote_experts", "qwen_ws", "qwen_ws_s0.pt"))
    ap.add_argument("--configs", default="target,heads100,w256,free")
    ap.add_argument("--out", default=os.path.join(
        HERE, "..", "results", "remote_experts", "piece_cache.json"))
    a = ap.parse_args()
    import torch
    r = torch.load(a.ckpt, mmap=True, weights_only=False,
                   map_location="cpu")
    ev = r["evals"][sorted(r["evals"], key=int)[-1]]["configs"]
    res = {}
    for cfg in a.configs.split(","):
        picks = ev[cfg]["log"]["picks"]
        L = len(picks)
        n_pieces = 0
        docs = None
        for li in sorted(picks):
            p = picks[li].long()                       # (docs, T, 16)
            nd = p.shape[0]
            if docs is None:
                docs = [[] for _ in range(nd)]
            P = int(p.max()) + 1
            for d in range(nd):
                u = torch.unique(p[d][p[d] >= 0])
                docs[d].append(u + n_pieces)            # global piece id
            n_pieces += P
        docs = [torch.cat(x) for x in docs]
        fit, test = docs[0::2], docs[1::2]
        freq = torch.zeros(n_pieces)
        for u in fit:
            freq[u] += 1
        order = torch.argsort(freq, descending=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(n_pieces)
        per_doc = sum(len(u) for u in test) / len(test)
        out = {"layers": L, "pieces_total": n_pieces,
               "bank_MB": n_pieces * PIECE_B / 1e6,
               "pieces_per_doc": per_doc,
               "doc_MB": per_doc * PIECE_B / 1e6,
               "used_by_any_fit_doc": int((freq > 0).sum()), "cache": {}}
        for mb in CACHE_MB:
            N = int(mb * 1e6 // PIECE_B)
            hit = sum(int((rank[u] < N).sum()) for u in test)
            tot = sum(len(u) for u in test)
            out["cache"][mb] = {"pieces": N, "hit_share": hit / tot,
                                "MB_left_per_doc": (tot - hit) / len(test)
                                * PIECE_B / 1e6}
        res[cfg] = out
        print(f"{cfg}: {per_doc:.0f} pieces = {out['doc_MB']:.0f} MB per "
              f"document; bank {n_pieces:,} pieces = {out['bank_MB']:,.0f}"
              f" MB; used by any of {len(fit)} ranking documents: "
              f"{out['used_by_any_fit_doc']:,}")
        for mb, c in out["cache"].items():
            print(f"   cache {mb:>5} MB: covers {c['hit_share']:.3f} of a "
                  f"new document's pieces, {c['MB_left_per_doc']:.0f} MB "
                  f"left to download")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
