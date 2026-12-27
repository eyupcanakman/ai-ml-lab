"""Checked multi-head decoding with 1, 2, 3 or 4 heads (2026-10-11). Head A alone = plain decoding. With n heads, branches B.. draft
n-1 more tokens per pass and the NEXT pass checks them with head A:

    pass: input = committed tokens + pending drafts
          trunk once -> head A at the last committed position and at
          every draft position -> accept drafts while A agrees, then A's
          own token at the first disagreement (or after the last draft)
          -> branches at the new last position draft the next n-1 tokens

Every pass emits accepted drafts + 1 token, so 1..n tokens per pass.

Greedy check: a draft is kept iff it equals A's most likely token, so the
output is exactly head-A greedy text (verified token by token below).
Sampled check (temperature): speculative sampling (Leviathan et al. 2023,
Chen et al. 2023): keep draft d with probability min(1, pA(d)/q(d)), where
q is the branch distribution it was drawn from; on a rejection draw from
max(0, pA - q) normalized. The output distribution is exactly head-A
sampling.

No KV cache (the model has none): every pass recomputes the whole
sequence, as plain decoding does here, so the comparison is like for like.

    .venv/bin/python spec_decode.py models/c5_4ep/final/c5_4ep_s0.pt
"""
import argparse
import json
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from build_tok4 import Fold
from build_tokenizer import make_encoder
from test_token_model import load_model

SEP = "\x00"
CARDS = ["en_wiki", "en_web", "en_textbooks", "en_news", "tr_wiki",
         "tr_fw2hq", "tr_news", "tr_akademik"]


def trunk(m, x):
    """TokenModel.forward up to the heads: the raw stream h (B,T,H) and
    block 0's V (for the branch blocks). Only the options this checkpoint
    uses; asserted so a different model fails loudly."""
    assert not (m.doc_mask or hasattr(m, "hash") or hasattr(m, "vemb")
                or hasattr(m, "qkemb") or hasattr(m, "eskip")
                or hasattr(m, "hgate") or hasattr(m, "lgate"))
    e = m.emb(x)
    pad = F.pad(e, (0, 0, m.K - 1, 0))
    rec = pad.unfold(1, m.K, 1).permute(0, 1, 3, 2).flatten(2)
    h = m.fc1(m.lnorm(rec))
    v1 = None
    for b in m.blocks:
        h, v = b(h, v1, None, None, None, None)
        if v1 is None and v is not None:
            v1 = v
    return h, v1


def logits_A(m, h, pos):
    return m.head(m.fnorm(h[:, pos]))[0].float()                  # (len, V)


def draft(m, h, v1, seq, p, n_br, temp, gen, gate=0.0):
    """Branches 0..n_br-1 at position p, where seq (committed, ending with
    A's new token) has length p+2. Branch k is fed token i+k+1 at every
    position i <= p: committed tokens, then the drafts made so far.
    h, v1 come from this pass's trunk run; positions <= p are committed
    tokens (causal), so they are valid. Returns drafts and the
    distributions they were drawn from.

    gate (#4, 2026-10-11): when a branch's own probability of the token it
    drafted is below gate, the later branches are not run this pass (the
    low-confidence draft itself is still checked: that is nearly free).
    The decision uses only branch outputs, never head A's, so checked
    decoding stays exact in both modes."""
    L = p + 1
    g, vv = h[:, :L], v1[:, :, :L]
    toks, qs = [], []
    for k in range(n_br):
        b = m.mtp[k]
        full = seq + toks
        fd = torch.tensor([full[k + 1:k + 1 + L]], device=h.device)
        g, _ = b(g + b.nxt(m.emb(fd)), vv, None, None)
        lg = m.head(b.fnorm(g[:, -1]))[0].float()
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


def decode(m, prompt, n_new, heads, temp, seed, dev, stop=None,
           doc_end=None, gate=0.0, kv=False):
    """stop(new_tokens) -> True ends generation early (checked per pass).
    doc_end: token id that closes a document ("\\x00"); generation stops
    there and the output ends before it, because anything the model writes
    after it starts an unrelated new document (2026-10-11).
    gate: see draft(). kv (#5): keep a KV cache (kv_cache.py) so each pass
    computes only new rows instead of the whole sequence; same tokens.
    Returns (tokens, passes, accepted, proposed, reach, keep, hist,
    branch_calls)."""
    assert heads - 1 <= len(getattr(m, "mtp", [])), \
        f"{heads} heads asked, the model has {1 + len(getattr(m, 'mtp', []))}"
    gen = torch.Generator().manual_seed(seed)
    seq, drafts, qs = list(prompt), [], []
    passes = accepted = proposed = 0
    reach = np.zeros(4)            # draft slot i was checked (earlier kept)
    keep = np.zeros(4)             # ... and kept
    hist = np.zeros(5)             # tokens emitted per pass
    calls = 0                      # branch blocks run (the drafting cost)
    cache = None
    if kv:
        from kv_cache import KVCache
        cache = KVCache(m)
    while len(seq) - len(prompt) < n_new:
        if stop and stop(seq[len(prompt):]):
            break
        L = len(seq)
        if cache is not None:
            # only the rows not cached yet: last pass's committed token +
            # this pass's drafts (the whole prompt on the first pass)
            hn = cache.extend((seq + drafts)[len(cache):])
            lg = m.head(m.fnorm(hn[:, -(1 + len(drafts)):]))[0].float()
        else:
            x = torch.tensor([seq + drafts], device=dev)
            h, v1 = trunk(m, x)
            lg = logits_A(m, h, slice(L - 1, L + len(drafts)))  # A at L-1..
        passes += 1
        n = 0                                            # drafts kept
        new = None
        for i, d in enumerate(drafts):
            if temp == 0:
                if int(lg[i].argmax()) == d:
                    n += 1
                    continue
                new = int(lg[i].argmax())
            else:
                p = F.softmax(lg[i] / temp, -1).cpu()
                q = qs[i].cpu()
                if torch.rand(1, generator=gen).item() < min(
                        1.0, (p[d] / q[d]).item()):
                    n += 1
                    continue
                r = (p - q).clamp(min=0)
                new = int(torch.multinomial(r / r.sum(), 1, generator=gen))
            break
        if new is None:                                  # all kept: A's own
            if temp == 0:
                new = int(lg[n].argmax())
            else:
                new = int(torch.multinomial(
                    F.softmax(lg[n] / temp, -1).cpu(), 1, generator=gen))
        proposed += len(drafts)
        accepted += n
        reach[:min(n + 1, len(drafts))] += 1
        keep[:n] += 1
        hist[n + 1] += 1
        seq += drafts[:n] + [new]
        if doc_end is not None and doc_end in seq[L:]:
            del seq[L + seq[L:].index(doc_end):]           # drop it and after
            break
        p = L - 1 + n                     # position whose next token is new
        assert len(seq) == p + 2
        if cache is not None:
            cache.truncate(L + n)        # drop trunk rows of rejected drafts
        if heads > 1:
            if cache is not None:
                drafts, qs = cache.draft(seq, p, heads - 1, temp, gen, gate)
            else:
                drafts, qs = draft(m, h, v1, seq, p, heads - 1, temp, gen,
                                   gate)
            calls += len(drafts)
        else:
            drafts, qs = [], []
    return (seq[len(prompt):len(prompt) + n_new], passes, accepted, proposed,
            reach, keep, hist, calls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--prompts", type=int, default=16)
    ap.add_argument("--prompt-tokens", type=int, default=96)
    ap.add_argument("--temps", default="0,0.8")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    meta = json.load(open("corpus5_data/tok32000_meta.json"))
    itos = meta["itos"]
    word_re = re.compile(meta["word_re"])
    enc = make_encoder([(tuple(p), n) for p, n in meta["merges"]],
                       {c: i for i, c in enumerate(meta["alphabet"])})
    fold = Fold(set(meta["alphabet"]))

    def encode(t):
        t = t.translate(fold)
        return np.frombuffer(b"".join(enc(w) for w in word_re.findall(t)),
                             dtype=np.uint16).astype(np.int64).tolist()

    dev = a.device
    m, ck = load_model(a.ckpt, dev)
    m.eval()
    K = ck["mtp"]

    # the trunk + branch path must reproduce the model's own forward
    x = torch.randint(0, 32000, (1, 200), device=dev)
    fd = [torch.randint(0, 32000, (1, 200), device=dev) for _ in range(K)]
    with torch.no_grad():
        ref = m(x, fd)
        h, v1 = trunk(m, x)
        g, mine = h, [m.fnorm(h)]
        for b, f in zip(m.mtp, fd):
            g, _ = b(g + b.nxt(m.emb(f)), v1, None, None)
            mine.append(b.fnorm(g))
    err = max((r - q).abs().max().item() for r, q in zip(ref, mine))
    print(f"trunk/branch path vs model forward: max abs diff {err:.2e}")
    assert err < 1e-4

    prompts = []
    per_card = max(1, a.prompts // len(CARDS))
    for c in CARDS:
        docs = [d for d in open(f"corpus5_txt/{c}_val.txt",
                                encoding="utf-8").read().split(SEP)
                if len(d) > 2000]
        for d in docs[:per_card]:
            prompts.append((c, encode(d)[:a.prompt_tokens]))

    def sync():
        if dev == "mps":
            torch.mps.synchronize()

    with torch.no_grad():
        decode(m, prompts[0][1], 16, K + 1, 0, 0, dev)          # warm-up
        for temp in [float(t) for t in a.temps.split(",")]:
            print(f"\n=== temperature {temp} "
                  f"({'greedy' if temp == 0 else 'sampled'} check), "
                  f"{len(prompts)} prompts x {a.n} tokens, device {dev}")
            print(f"{'heads':>5} {'tok/pass':>9} {'EN':>6} {'TR':>6} "
                  f"{'draft kept':>11} {'ms/pass':>8} {'ms/tok':>7} "
                  f"{'tok/s':>6} {'speed-up':>9} {'same as 1 head':>15}")
            base, ref_out = None, {}
            for heads in range(1, K + 2):
                tpp, lang, kept, prop, ms_pass, ms_tok = [], {}, 0, 0, 0, 0
                tot_pass, same = 0, 0
                reach, keep, hist = np.zeros(4), np.zeros(4), np.zeros(5)
                for j, (c, p) in enumerate(prompts):
                    sync()
                    t0 = time.time()
                    out, passes, acc, pr, rc, kp, hs, _ = decode(
                        m, p, a.n, heads, temp, j, dev)
                    reach += rc
                    keep += kp
                    hist += hs
                    sync()
                    dt = (time.time() - t0) * 1000
                    tot_pass += passes
                    ms_pass += dt
                    tpp.append(a.n / passes)
                    lang.setdefault(c[:2], []).append(a.n / passes)
                    kept += acc
                    prop += pr
                    if temp == 0:
                        if heads == 1:
                            ref_out[j] = out
                        same += out == ref_out[j]
                n_tok = a.n * len(prompts)
                ms_t = ms_pass / n_tok
                base = base or ms_t
                print(f"{heads:>5} {np.mean(tpp):>9.3f} "
                      f"{np.mean(lang['en']):>6.3f} {np.mean(lang['tr']):>6.3f}"
                      f" {(kept / prop if prop else float('nan')):>11.3f}"
                      f" {ms_pass / tot_pass:>8.1f} {ms_t:>7.2f} "
                      f"{1000 / ms_t:>6.1f} {base / ms_t:>8.2f}x "
                      + (f"{same:>9}/{len(prompts)}" if temp == 0
                         else f"{'exact by rule':>15}"), flush=True)
                if heads > 1:
                    print("      kept when checked: " + "  ".join(
                        f"{'BCD'[i]} {keep[i] / reach[i]:.3f}"
                        for i in range(heads - 1))
                        + " | kept per pass: " + "  ".join(
                        f"{'BCD'[i]} {keep[i] / tot_pass:.3f}"
                        for i in range(heads - 1))
                        + " | tokens per pass 1..{}: ".format(heads)
                        + " ".join(f"{hist[i] / tot_pass:.0%}"
                                   for i in range(1, heads + 1)))


if __name__ == "__main__":
    main()
