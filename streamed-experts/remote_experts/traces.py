"""Routing measurements on Granite 3.0 1B-A400M (whole model local, no network).

Per text domain (corpus3's ten domain cards + fresh Wikipedia EN/TR), the
first half of the windows is the calibration half, the second the test half:
  1. trace: the top-8 experts of every layer for every token (saved for
     replay.py)
  2. working set: experts per layer needed to cover 90/95/99% of the
     selections on the calibration half
  3. restriction: test-half loss when every layer may only pick from the N
     experts used most on this domain's calibration half (router logits of
     the others set to -inf before the top-8), against two controls: the N
     used most on ANOTHER domain, and the N used most over all domains
  4. lookahead: share of layer l+k's real top-8 found in the top-8 / top-16
     that layer l+k's router gives when applied to layer l's router input
  5. column skipping: test-half loss when each expert keeps only a share f
     of its 512 hidden outputs (silu(gate) * up) per token, chosen by the
     true size (oracle: bounds any predictor), by |silu(gate)| alone (what a
     device holding the gate matrices can compute before downloading), or
     by |silu(gate)| summed over groups of 16 or 64 columns
  6. fewer experts per token: top 2/4/6 instead of 8, and top_p (the fewest
     top experts whose router weights reach 0.8 / 0.9)
  7. (--depth only) skipping a block's experts for a token
     a. per-block importance: loss with one block's experts removed for
        every token (static, the same blocks always skipped)
     b. oracle dynamic skip: drop a block's expert output for a token when it
        is small relative to the residual stream (known only after
        computing it, so an upper bound), and how well cheap signals (the
        router's top probability, the previous token's size) predict it
     c. early exit: stop at the first block whose logit lens (final norm +
        output head applied to that block's output) is confident; later
        blocks' experts are not needed for that token (teacher-forced, so
        later tokens still see full-depth attention keys of earlier ones)

    .venv/bin/python remote_experts/traces.py
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from compare_hf import domain_texts  # noqa: E402


class State:
    mask = None        # (layers, experts) additive, or None
    keep_frac = 1.0
    select = "oracle"  # oracle |silu(g)*u|, gate |silu(g)|, groupG (gate, G-col groups)
    k = None           # experts per token (None = the model's 8)
    top_p = None       # keep the fewest top experts whose weight sum reaches top_p
    kept = [0, 0]      # [experts kept, router calls] under top_p
    skip_layer = None  # drop this block's expert output for every token
    depth_thr = None   # drop expert outputs smaller than this x residual
    skipped = [0, 0]   # [dropped, total] under depth_thr
    res_norm = {}      # layer -> |residual| entering the MoE, current batch
    rel = {}           # layer -> |0.22 x MoE output| / |residual|
    rmax = {}          # layer -> router's top probability over all 32
    record = False
    ids = {}           # layer -> top-8 ids of the current batch
    h = {}             # layer -> router input of the current batch


def patch(model, S):
    mult = model.config.residual_multiplier
    for li, layer in enumerate(model.model.layers):
        moe = layer.block_sparse_moe
        r, ex = moe.router, moe.experts

        def res_hook(m, inp, li=li):
            S.res_norm[li] = inp[0].norm(dim=-1)

        layer.post_attention_layernorm.register_forward_pre_hook(res_hook)

        def moe_fwd(x, li=li, orig=moe.forward):
            if S.skip_layer == li:
                return torch.zeros_like(x)
            out = orig(x)
            if S.record or S.depth_thr is not None:
                rel = mult * out.norm(dim=-1) / S.res_norm[li].clamp_min(1e-6)
                if S.record:
                    S.rel[li] = rel.reshape(-1)
                if S.depth_thr is not None:
                    keep = rel >= S.depth_thr
                    S.skipped[0] += (~keep).sum().item()
                    S.skipped[1] += keep.numel()
                    out = out * keep[..., None]
            return out

        moe.forward = moe_fwd

        def router_fwd(h, li=li, r=r):
            logits = F.linear(h, r.weight).float()
            if S.record:
                S.ids[li] = logits.topk(r.top_k, -1).indices
                S.h[li] = h
                S.rmax[li] = torch.softmax(logits, -1).max(-1).values
            if S.mask is not None:
                logits = logits + S.mask[li]
            tl, ti = logits.topk(S.k or r.top_k, -1)
            w = torch.softmax(tl, -1)
            if S.top_p is not None:
                # weights are sorted high to low; keep an expert while the
                # sum of the ones above it is still below top_p
                keep = (w.cumsum(-1) - w) < S.top_p
                w = w * keep
                w = w / w.sum(-1, keepdim=True)
                S.kept[0] += keep.sum().item()
                S.kept[1] += keep.shape[0]
            return ti, w.type_as(h), logits

        def experts_fwd(h, idx, w, ex=ex):
            out = torch.zeros_like(h)
            for e in idx.unique().tolist():
                tok, pos = torch.where(idx == e)
                gate, up = F.linear(h[tok], ex.gate_up_proj[e]).chunk(2, dim=-1)
                a = F.silu(gate) * up
                if S.keep_frac < 1:
                    n = a.shape[-1]
                    if S.select.startswith("group"):
                        G = int(S.select[5:])
                        sc = F.silu(gate).abs().view(-1, n // G, G).sum(-1)
                        kg = max(1, round(n // G * S.keep_frac))
                        keep = torch.zeros_like(sc).scatter_(
                            1, sc.topk(kg, -1).indices, 1.0)
                        keep = keep.repeat_interleave(G, 1) > 0
                    else:
                        sc = (a if S.select == "oracle" else F.silu(gate)).abs()
                        k = max(1, round(n * S.keep_frac))
                        keep = sc >= sc.topk(k, -1).values[:, -1:]
                    a = torch.where(keep, a, torch.zeros_like(a))
                y = F.linear(a, ex.down_proj[e]) * w[tok, pos, None]
                out.index_add_(0, tok, y.to(out.dtype))
            return out

        r.forward = router_fwd
        ex.forward = experts_fwd


@torch.no_grad()
def run(model, wins, S, dev, skip, batch, lookahead=0, routers=None):
    """Loss (nats/token over positions skip..T-1) and, when S.record, the
    traces [n_tok, layers, 8] and lookahead hit counts."""
    nats = toks = 0.0
    traces, rels, rmaxs = [], [], []
    L = len(model.model.layers)
    la_hits = np.zeros((lookahead + 1, 2))      # k -> [hits@8, hits@16]
    la_n = np.zeros(lookahead + 1)
    for b in range(0, len(wins), batch):
        x = torch.tensor(np.stack(wins[b:b + batch]), device=dev)
        lg = model(input_ids=x).logits[:, skip:-1].float()
        y = x[:, skip + 1:]
        nats += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1),
                                reduction="sum").item()
        toks += y.numel()
        if S.record:
            ids = torch.stack([S.ids[li] for li in range(L)], 1)   # [N, L, 8]
            traces.append(ids.to(torch.int8).cpu().numpy())
            rels.append(torch.stack([S.rel[li] for li in range(L)], 1).cpu().numpy())
            rmaxs.append(torch.stack([S.rmax[li] for li in range(L)], 1).cpu().numpy())
            for li in range(L):
                for k in range(1, lookahead + 1):
                    if li + k >= L:
                        continue
                    pred = F.linear(S.h[li], routers[li + k].weight).topk(16, -1).indices
                    real = S.ids[li + k]
                    for j, top in enumerate((8, 16)):
                        m = (pred[:, :top, None] == real[:, None, :]).any(1)
                        la_hits[k, j] += m.sum().item()
                    la_n[k] += real.numel()
    out = {"nats_per_tok": nats / toks}
    if S.record:
        out["trace"] = np.concatenate(traces)
        out["rel"] = np.concatenate(rels)        # [n_tok, L]
        out["rmax"] = np.concatenate(rmaxs)
        out["lookahead"] = {k: [la_hits[k, 0] / la_n[k], la_hits[k, 1] / la_n[k]]
                            for k in range(1, lookahead + 1)}
    return out


@torch.no_grad()
def lens_run(model, wins, dev, skip, batch):
    """Per block and scored token: cross-entropy and top probability of the
    logit lens (final norm + output head on that block's output)."""
    L = len(model.model.layers)
    scale = model.config.logits_scaling
    hs = {}
    hooks = [layer.register_forward_hook(
        lambda m, i, o, li=li: hs.__setitem__(li, o[0] if isinstance(o, tuple) else o))
        for li, layer in enumerate(model.model.layers)]
    ce, mp, final = [[] for _ in range(L)], [[] for _ in range(L)], []
    for b in range(0, len(wins), batch):
        x = torch.tensor(np.stack(wins[b:b + batch]), device=dev)
        lg = model(input_ids=x).logits[:, skip:-1].float()
        y = x[:, skip + 1:]
        final.append(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1),
                                     reduction="none").cpu())
        for li in range(L):
            lp = (model.lm_head(model.model.norm(hs[li][:, skip:-1])).float()
                  / scale).log_softmax(-1)
            ce[li].append(-lp.gather(-1, y[..., None]).reshape(-1).cpu())
            mp[li].append(lp.max(-1).values.exp().reshape(-1).cpu())
    for h in hooks:
        h.remove()
    return (np.stack([torch.cat(c).numpy() for c in ce]),
            np.stack([torch.cat(m).numpy() for m in mp]),
            torch.cat(final).numpy())


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def mask_from(counts, n, E, dev):
    """counts [L, E] -> additive mask allowing the n most used per layer."""
    m = torch.full((counts.shape[0], E), float("-inf"), device=dev)
    for li in range(counts.shape[0]):
        m[li, np.argsort(-counts[li], kind="stable")[:n]] = 0
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/granite-3.0-1b-a400m-base")
    ap.add_argument("--chars", type=int, default=120_000)
    ap.add_argument("--win", type=int, default=512)
    ap.add_argument("--wins", type=int, default=24, help="per domain")
    ap.add_argument("--skip", type=int, default=64)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", default="results/remote_experts/traces_summary.json")
    ap.add_argument("--trace-out", default="models/granite_bank/traces.npz")
    ap.add_argument("--depth", action="store_true",
                    help="also run section 7 (block skipping); off by default")
    a = ap.parse_args()
    dev = a.device
    os.chdir(ROOT)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    model.to(dev).eval()
    S = State()
    routers = [l.block_sparse_moe.router for l in model.model.layers]
    L, E = len(routers), routers[0].weight.shape[0]

    texts = domain_texts("corpus3_data", a.chars)
    # invariant: the patched forward must equal transformers' own forward
    probe = [np.array(tok(texts["wiki"], add_special_tokens=False)
                      .input_ids[:a.win])]
    before = run(model, probe, S, dev, a.skip, 1)["nats_per_tok"]
    patch(model, S)
    after = run(model, probe, S, dev, a.skip, 1)["nats_per_tok"]
    print(f"patch check: transformers {before:.6f} patched {after:.6f}", flush=True)
    assert abs(before - after) < 1e-4, (before, after)
    base = json.load(open("corpus3_fresh/char_meta.json"))["itos"]
    for name in ("freshen", "freshtr"):
        ids = np.load(f"corpus3_fresh/{name}_val.npy")[:a.chars]
        texts[name] = "".join(base[i] for i in ids).replace("\x00", "\n\n")
    doms = {}
    for d, t in texts.items():
        ids = tok(t, add_special_tokens=False).input_ids
        n = min(a.wins, len(ids) // a.win)
        w = [np.array(ids[i * a.win:(i + 1) * a.win]) for i in range(n)]
        doms[d] = {"cal": w[:n // 2], "test": w[n // 2:],
                   "chars_per_tok": len(t) / len(ids)}
        print(f"{d:<9} {len(ids):>7} tokens, {n} windows, "
              f"{len(t) / len(ids):.2f} chars/tok", flush=True)

    res = {"domains": {}, "config": vars(a)}
    traces = {}
    t0 = time.time()
    # 1, 2, 4: full model, record everything
    S.record = True
    for d, D in doms.items():
        cal = run(model, D["cal"], S, dev, a.skip, a.batch, 4, routers)
        test = run(model, D["test"], S, dev, a.skip, a.batch, 4, routers)
        counts = np.zeros((L, E))
        for li in range(L):
            counts[li] = np.bincount(cal["trace"][:, li].reshape(-1).astype(np.int64),
                                     minlength=E)
        cover = {}
        for p in (0.90, 0.95, 0.99):
            need = [int(np.searchsorted(np.cumsum(np.sort(c)[::-1]) / c.sum(), p) + 1)
                    for c in counts]
            cover[str(p)] = float(np.mean(need))
        distinct = [len(np.unique(test["trace"][i * a.win:(i + 1) * a.win, li]))
                    for i in range(len(D["test"])) for li in range(L)]
        D["counts"] = counts
        traces[d + "_cal"] = cal["trace"]
        traces[d + "_test"] = test["trace"]
        D["rel"], D["rmax"] = test["rel"], test["rmax"]
        res["domains"][d] = {
            "chars_per_tok": D["chars_per_tok"],
            "full_test_nats_per_tok": test["nats_per_tok"],
            "experts_to_cover": cover,
            "distinct_per_window_layer": float(np.mean(distinct)),
            "lookahead_test": test["lookahead"],
        }
        print(f"{d:<9} full {test['nats_per_tok']:.4f} cover {cover} "
              f"distinct/512 {np.mean(distinct):.1f} "
              f"look {test['lookahead']}  ({time.time() - t0:.0f}s)", flush=True)
    S.record = False
    np.savez_compressed(a.trace_out, **traces)

    # overlap of the 16 most used experts between domains, mean over layers
    names = list(doms)
    top16 = {d: [set(np.argsort(-doms[d]["counts"][li], kind="stable")[:16])
                 for li in range(L)] for d in names}
    res["top16_overlap"] = {
        f"{x}|{y}": float(np.mean([len(top16[x][li] & top16[y][li]) / 16
                                   for li in range(L)]))
        for i, x in enumerate(names) for y in names[i + 1:]}
    all_counts = sum(doms[d]["counts"] for d in names)

    # 3: restriction to N experts per layer
    for i, d in enumerate(names):
        other = names[(i + 1) % len(names)]
        r = res["domains"][d]
        r["restricted"] = {}
        for n in (8, 12, 16, 24):
            S.mask = mask_from(doms[d]["counts"], n, E, dev)
            own = run(model, doms[d]["test"], S, dev, a.skip, a.batch)["nats_per_tok"]
            S.mask = mask_from(all_counts, n, E, dev)
            glob = run(model, doms[d]["test"], S, dev, a.skip, a.batch)["nats_per_tok"]
            r["restricted"][n] = {"own": own, "all_domains": glob}
            if n == 16:
                S.mask = mask_from(doms[other]["counts"], n, E, dev)
                r["restricted"][n]["other_domain"] = other
                r["restricted"][n]["other"] = run(
                    model, doms[d]["test"], S, dev, a.skip, a.batch)["nats_per_tok"]
        S.mask = None
        print(f"{d:<9} restricted {r['restricted']}  ({time.time() - t0:.0f}s)",
              flush=True)

    # 5: column skipping, three ways of choosing the kept columns
    for d in names:
        r = res["domains"][d]
        r["columns_kept"] = {}
        for sel in ("oracle", "gate", "group16", "group64"):
            S.select = sel
            r["columns_kept"][sel] = {}
            for f in (0.5, 0.25, 0.1):
                S.keep_frac = f
                r["columns_kept"][sel][f] = run(model, doms[d]["test"], S, dev,
                                                a.skip, a.batch)["nats_per_tok"]
        S.keep_frac, S.select = 1.0, "oracle"
        print(f"{d:<9} columns {r['columns_kept']}  ({time.time() - t0:.0f}s)",
              flush=True)

    # 6: fewer experts per token: fixed k, and top_p (k varies per token)
    for d in names:
        r = res["domains"][d]
        r["experts_per_token"] = {}
        for k in (2, 4, 6):
            S.k = k
            r["experts_per_token"][f"k{k}"] = run(
                model, doms[d]["test"], S, dev, a.skip, a.batch)["nats_per_tok"]
        S.k = None
        for p in (0.8, 0.9):
            S.top_p, S.kept = p, [0, 0]
            loss = run(model, doms[d]["test"], S, dev, a.skip, a.batch)["nats_per_tok"]
            r["experts_per_token"][f"p{p}"] = {"loss": loss,
                                               "mean_k": S.kept[0] / S.kept[1]}
        S.top_p = None
        print(f"{d:<9} experts/token {r['experts_per_token']}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    if a.depth:
        # 7a: static per-block importance on 2 test windows per domain
        sub = [w for d in names for w in doms[d]["test"][:2]]
        base_sub = run(model, sub, S, dev, a.skip, a.batch)["nats_per_tok"]
        res["depth"] = {"subset_full": base_sub, "drop_one_block": {}}
        for li in range(L):
            S.skip_layer = li
            res["depth"]["drop_one_block"][li] = run(
                model, sub, S, dev, a.skip, a.batch)["nats_per_tok"] - base_sub
        S.skip_layer = None
        print(f"drop one block (loss increase): {res['depth']['drop_one_block']}  "
              f"({time.time() - t0:.0f}s)", flush=True)

        # 7b: oracle dynamic skip + how well cheap signals predict the size
        rel = np.concatenate([doms[d]["rel"] for d in names])
        rmax = np.concatenate([doms[d]["rmax"] for d in names])
        prev = np.concatenate([doms[d]["rel"].reshape(-1, a.win, L)[:, :-1].reshape(-1, L)
                               for d in names])
        cur = np.concatenate([doms[d]["rel"].reshape(-1, a.win, L)[:, 1:].reshape(-1, L)
                              for d in names])
        res["depth"]["rel_quantiles_per_block"] = {
            li: np.quantile(rel[:, li], [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()
            for li in range(L)}
        res["depth"]["spearman_rel_vs_router_top_prob"] = float(np.mean(
            [spearman(rel[:, li], rmax[:, li]) for li in range(L)]))
        res["depth"]["spearman_rel_vs_previous_token"] = float(np.mean(
            [spearman(cur[:, li], prev[:, li]) for li in range(L)]))
        res["depth"]["oracle_skip"] = {}
        for q in (0.25, 0.5, 0.75):
            S.depth_thr = float(np.quantile(rel, q))
            S.skipped = [0, 0]
            per = {d: run(model, doms[d]["test"], S, dev, a.skip, a.batch)["nats_per_tok"]
                   for d in names}
            res["depth"]["oracle_skip"][q] = {"threshold": S.depth_thr,
                                              "skipped_share": S.skipped[0] / S.skipped[1],
                                              "loss": per}
        S.depth_thr = None
        print(f"oracle skip {res['depth']['oracle_skip']}  "
              f"spearman router {res['depth']['spearman_rel_vs_router_top_prob']:.3f} "
              f"prev {res['depth']['spearman_rel_vs_previous_token']:.3f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

        # 7c: early exit by logit-lens confidence
        res["depth"]["early_exit"] = {}
        for d in names:
            ce, mp, final = lens_run(model, doms[d]["test"], dev, a.skip, a.batch)
            assert abs(ce[-1].mean() - final.mean()) < 1e-3, (ce[-1].mean(), final.mean())
            rows = {"full": float(final.mean()),
                    "lens_loss_per_block": ce.mean(1).tolist()}
            for c in (0.5, 0.7, 0.8, 0.9, 0.95):
                ok = mp >= c
                ok[-1] = True
                ex = ok.argmax(0)
                rows[c] = {"loss": float(ce[ex, np.arange(ce.shape[1])].mean()),
                           "blocks_skipped_share": float((L - 1 - ex).mean() / L)}
            res["depth"]["early_exit"][d] = rows
            print(f"{d:<9} early exit {[(c, round(rows[c]['loss'], 4), round(rows[c]['blocks_skipped_share'], 3)) for c in (0.5, 0.7, 0.8, 0.9, 0.95)]} "
                  f"full {rows['full']:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("saved", a.out, a.trace_out)


if __name__ == "__main__":
    main()
