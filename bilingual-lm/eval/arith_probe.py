"""Why the corpus6 model lost arithmetic (subtraction 94% -> 83%, division
55% -> 47% on the 400 held-out problems): a light CPU probe of the weights.

1. greedy answers on the 400 eval problems (gen_spec.py's prompts and
   scoring; must reproduce 91.2% / 87.2%), saved per item for an error
   taxonomy
2. teacher-forced loss on the gold working of held-out problems, split by
   token role: the digits the model must COMPUTE (subtraction: the answer in
   "b + ans = a"; division: the quotient in "b x q" and the remainder) vs
   every other solution token
3. transplants: the corpus6 model with one part put back from the 4-epoch
   model (embedding/head, one block, all attention, all MLPs), the new MLP
   neurons switched off, and straight-line blends of the two weight sets
4. weight statistics: relative change per tensor, the new neurons' share,
   digit-embedding geometry (period-10 / period-5 / parity structure)

    nice -n 10 .venv/bin/python arith_probe.py --threads 4
      -> results/arith_probe_2026-10-14/
"""
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from batch_decode import greedy_batch
from build_tok4 import Fold
from build_tokenizer import make_encoder
from gen_phase2 import add_steps
from test_token_model import load_model

SEP = "\x00"
M4 = "models/c5_4ep/final/c5_4ep_s0.pt"
MMAIN = "models/c6_run/c6_main_s0.pt"
MCOOL = "models/c6_run/c6_cool_s1.pt"
OUT = Path("results/arith_probe_2026-10-14")


def gold(q):
    """(prompt, solution, [(char start, char end, role)]) in the training
    format (gen_phase2.problem, worked form). Roles mark the digits the
    model computes: 'sub' answer, 'quot' / 'rem', 'add' column sums,
    'mul' partial products and total, 'word' sum."""
    tr, op, ans = q["lang"] == "tr", q["op"], q["answer"]
    if op == "word":
        n1, n2 = (int(x) for x in re.findall(r"\d+", q["q"])[:2])
        pr = f"Soru: {q['q']}\nÇözüm:" if tr else f"Question: {q['q']}\nSolution:"
        sol = f" {n1} + {n2} = {ans}\n" + ("Cevap: " if tr else "Answer: ") + ans
        i = sol.index(f"= {ans}") + 2
        return pr, sol, [(i, i + len(ans), "word")]
    pr = (f"Soru: {q['q']} kaçtır?\nÇözüm:\n" if tr
          else f"Question: What is {q['q']}?\nSolution:\n")
    a, b = (int(x) for x in re.findall(r"\d+", q["q"]))
    spans, lines = [], []
    if op == "-":
        lines = [f"{a} - {b} işleminde {b} sayısına ne eklersek {a} olur? "
                 f"{b} + {ans} = {a}." if tr else
                 f"In {a} - {b}, what do we add to {b} to get {a}? "
                 f"{b} + {ans} = {a}."]
        i = lines[0].index(f"{b} + {ans} = ") + len(f"{b} + ")
        spans = [(i, i + len(ans), "sub")]
    elif op == "/":
        qq, rr = divmod(a, b)
        lines = [f"{b} × {qq} = {b * qq}", f"{a} - {b * qq} = {rr}"]
        i = len(f"{b} × ")
        j = len(lines[0]) + 1 + len(f"{a} - {b * qq} = ")
        spans = [(i, i + len(str(qq)), "quot"), (j, j + len(str(rr)), "rem")]
    elif op == "*":
        parts = [(int(d) * 10 ** k) for k, d in enumerate(str(b)[::-1]) if d != "0"]
        lines = [f"{a} × {p} = {a * p}" for p in parts]
        if len(parts) > 1:
            lines.append(" + ".join(str(a * p) for p in parts) + f" = {ans}")
        off = 0
        for ln in lines:
            v = ln.rsplit("= ", 1)[1]
            spans.append((off + len(ln) - len(v), off + len(ln), "mul"))
            off += len(ln) + 1
    else:
        lines = add_steps(a, b, tr)
        off = 0
        for ln in lines:
            m = re.search(r"= (\d+)", ln)
            if m:
                spans.append((off + m.start(1), off + m.end(1), "add"))
            off += len(ln) + 1
    body = "\n".join(lines)
    sol = body + "\n" + ("Cevap: " if tr else "Answer: ") + ans
    return pr, sol, spans


class Tok:
    def __init__(self):
        meta = json.load(open("corpus5_data/tok32000_meta.json"))
        self.itos = meta["itos"]
        self.word_re = re.compile(meta["word_re"])
        self.enc = make_encoder([(tuple(p), n) for p, n in meta["merges"]],
                                {c: i for i, c in enumerate(meta["alphabet"])})
        self.fold = Fold(set(meta["alphabet"]))

    def __call__(self, t):
        t = t.translate(self.fold)
        return np.frombuffer(b"".join(self.enc(w) for w in self.word_re.findall(t)),
                             dtype=np.uint16).astype(np.int64).tolist()

    def text(self, ids):
        return "".join(self.itos[t] for t in ids)


def build_items(tok, probs):
    """token ids, the solution's first token index and a role per token
    ('' = not a computed digit; every solution token is scored)."""
    items = []
    for q in probs:
        pr, sol, spans = gold(q)
        ids_p = tok(pr)
        # cut the solution before every computed digit run so a span maps to
        # whole tokens (digits are always single tokens: word_re [0-9])
        cuts = sorted({0, len(sol)} | {s for s, _, _ in spans} | {e for _, e, _ in spans})
        ids_s, roles = [], []
        for c0, c1 in zip(cuts, cuts[1:]):
            piece = tok(sol[c0:c1])
            role = next((r for s, e, r in spans if s == c0 and e == c1), "")
            if role:
                assert len(piece) == c1 - c0, (sol[c0:c1], piece)
            ids_s += piece
            roles += [(role, k) for k in range(len(piece))] if role else [("", 0)] * len(piece)
        assert tok(pr + sol) == ids_p + ids_s, q
        items.append({"q": q, "ids": ids_p + ids_s, "start": len(ids_p),
                      "roles": roles})
    return items


@torch.no_grad()
def score(m, items, bs=32):
    """per item: NLL and argmax-correct per solution token (teacher forced)"""
    res = []
    order = sorted(range(len(items)), key=lambda i: len(items[i]["ids"]))
    out = [None] * len(items)
    for c in range(0, len(order), bs):
        idx = order[c:c + bs]
        L = max(len(items[i]["ids"]) for i in idx)
        x = torch.tensor([items[i]["ids"] + [0] * (L - len(items[i]["ids"]))
                          for i in idx])
        lg = m(x).float()
        lp = F.log_softmax(lg[:, :-1], -1)
        y = x[:, 1:]
        nll = -lp.gather(-1, y[..., None])[..., 0]
        top = lg[:, :-1].argmax(-1) == y
        for r, i in enumerate(idx):
            s, n = items[i]["start"], len(items[i]["ids"])
            out[i] = (nll[r, s - 1:n - 1].numpy(), top[r, s - 1:n - 1].numpy())
    return out


def summarize(items, sc):
    """mean NLL / teacher-forced digit accuracy per op and role; for the
    computed digits also per digit position from the left"""
    agg = {}
    for it, (nll, top) in zip(items, sc):
        op = it["q"]["op"]
        for (role, k), v, t in zip(it["roles"], nll, top):
            key = (op, role or "other")
            a = agg.setdefault(key, [0.0, 0, 0])
            a[0] += float(v); a[1] += int(t); a[2] += 1
            if role:
                a = agg.setdefault((op, f"{role}@{min(k, 4)}"), [0.0, 0, 0])
                a[0] += float(v); a[1] += int(t); a[2] += 1
    return {f"{o} {r}": (s / n, c / n, n) for (o, r), (s, c, n) in sorted(agg.items())}


def item_ok(items, sc, role):
    """per item: every computed digit of this role argmax-correct"""
    return np.array([all(t for (r, _), t in zip(it["roles"], top) if r == role)
                     for it, (_, top) in zip(items, sc)])


def padded_4ep(sd4, sd6):
    """the 4-epoch weights in the corpus6 shape: new MLP neurons get the
    corpus6 input rows and ZERO output columns (exactly the 4-epoch
    function, like --grow-ff at step 0)"""
    out = {}
    for k, v6 in sd6.items():
        v4 = sd4[k]
        if v4.shape == v6.shape:
            out[k] = v4.clone()
        elif ".ff2.weight" in k:
            w = torch.zeros_like(v6); w[:, :v4.shape[1]] = v4; out[k] = w
        else:
            w = v6.clone(); w[:v4.shape[0]] = v4; out[k] = w
    return out


def weight_stats(sd4p, sdm, sdc, n_old):
    rows = []
    for k in sdc:
        if sdc[k].ndim < 2 and not k.endswith("norm.weight"):
            continue
        a = sd4p[k].float()
        if ".ff2.weight" in k:
            sl = (slice(None), slice(0, n_old))
        elif k.split(".")[-2] in ("ff1", "ffg") and k.endswith("weight"):
            sl = (slice(0, n_old),)
        else:
            sl = (Ellipsis,)
        base = a[sl].norm().item()
        rows.append((k, base, (sdm[k].float()[sl] - a[sl]).norm().item() / base,
                     (sdc[k].float()[sl] - a[sl]).norm().item() / base))
    return rows


def digit_geometry(emb, digit_ids):
    """10 digit rows of the tied matrix (input embedding AND output head).
    Centre over digits, Fourier transform along the digit axis: share of
    the variance at frequency f (f=1: one circle of period 10, f=2:
    period 5, f=5: parity), and the R^2 of a straight line in the digit
    value (a 'number line' direction)."""
    D = emb[digit_ids].float().numpy()                      # (10, E)
    Dc = D - D.mean(0)
    Fd = np.fft.rfft(Dc, axis=0)                            # (6, E)
    pw = (np.abs(Fd) ** 2).sum(1)
    pw[1:5] *= 2                                            # conjugate pairs
    share = pw[1:] / pw[1:].sum()
    v = np.arange(10) - 4.5
    beta = v @ Dc / (v @ v)
    r2 = (np.outer(v, beta) ** 2).sum() / (Dc ** 2).sum()
    nrm = np.linalg.norm(D, axis=1)
    return share, r2, nrm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-sub", type=int, default=200)
    ap.add_argument("--n-div", type=int, default=200)
    ap.add_argument("--n-ctrl", type=int, default=50)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    tok = Tok()
    doc_end = tok.itos.index(SEP)

    probs = [json.loads(l) for l in open("corpus4_txt/arith_test.jsonl")]
    random.Random(0).shuffle(probs)
    evalset = probs[:400]                                   # gen_spec.py's 400
    want = {"-": a.n_sub, "/": a.n_div, "+": a.n_ctrl, "*": a.n_ctrl,
            "word": a.n_ctrl}
    tf = []
    for q in probs:                                         # eval set first
        if want[q["op"]] > 0:
            tf.append(q); want[q["op"]] -= 1
    items = build_items(tok, tf)
    print(f"teacher-forced set: {len(items)} problems "
          + str({o: sum(q['op'] == o for q in tf) for o in "-/+*"} | {"word": sum(q['op'] == 'word' for q in tf)}),
          flush=True)

    def stop(ids):
        t = tok.text(ids)
        return "\n\n" in t or SEP in t or bool(re.search(r"(Answer|Cevap):[^\n]*\n", t))

    prs = [(f"Question: {q['q']}\nSolution:" if q["lang"] == "en"
            else f"Soru: {q['q']}\nÇözüm:") if q["op"] == "word" else
           (f"Question: What is {q['q']}?\nSolution:\n"
            if q["lang"] == "en" else f"Soru: {q['q']} kaçtır?\nÇözüm:\n")
           for q in evalset]

    report = {}
    models = {}
    for name, path in (("4ep", M4), ("main", MMAIN), ("cool", MCOOL)):
        m, ck = load_model(path, "cpu")
        m.eval()
        models[name] = (m, ck)
        # 1. greedy, the eval's exact scoring
        outs = greedy_batch(m, [tok(p) for p in prs], 160, stop=stop,
                            doc_end=doc_end, batch=32)
        rows = []
        for q, o in zip(evalset, outs):
            t = tok.text(o)
            g = re.search(r"(?:Answer|Cevap):[ \t]*([^\n\x00]*)", t)
            got = g.group(1).strip().rstrip(".") if g else None
            rows.append({**q, "out": t, "got": got, "right": got == q["answer"]})
        with open(OUT / f"greedy_{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        acc = np.mean([r["right"] for r in rows])
        by = {o: np.mean([r["right"] for r in rows if r["op"] == o])
              for o in ("+", "-", "*", "/", "word")}
        print(f"{name}: greedy {acc:.1%}  " + "  ".join(f"{o} {v:.0%}" for o, v in by.items()),
              flush=True)
        # 2. teacher forced
        sc = score(m, items)
        report[name] = {"greedy": acc, "greedy_by": by, "tf": summarize(items, sc),
                        "ok_sub": item_ok(items, sc, "sub").tolist(),
                        "ok_quot": item_ok(items, sc, "quot").tolist()}

    sd4 = models["4ep"][0].state_dict()
    mc, ckc = models["cool"]
    sdc = {k: v.clone() for k, v in mc.state_dict().items()}
    sdm = models["main"][0].state_dict()
    n_old = sd4["blocks.0.ff2.weight"].shape[1]
    sd4p = padded_4ep(sd4, sdc)
    del models

    # 4. weight statistics (before the transplants reuse mc)
    ws = weight_stats(sd4p, sdm, sdc, n_old)
    newshare = []
    for b in range(ckc["blocks"]):
        w = sdc[f"blocks.{b}.ff2.weight"]
        newshare.append((w[:, n_old:].norm() / w.norm()).item())
    dig = [tok.itos.index(str(d)) for d in range(10)]
    geo = {n: digit_geometry(sd["emb.weight"], dig)
           for n, sd in (("4ep", sd4p), ("main", sdm), ("cool", sdc))}
    cosd = (F.cosine_similarity(sd4p["emb.weight"][dig], sdc["emb.weight"][dig], -1)).tolist()
    allcos = F.cosine_similarity(sd4p["emb.weight"], sdc["emb.weight"], -1)

    # 3. transplants into the corpus6 cooldown model
    sub_items = [it for it in items if it["q"]["op"] in "-/"]

    def run(sd):
        mc.load_state_dict(sd)
        return summarize(sub_items, score(mc, sub_items))

    def with_parts(pred):
        sd = {k: (sd4p[k] if pred(k) else sdc[k]) for k in sdc}
        return run(sd)

    trans = {"cool (none)": run(sdc), "4ep (all)": run(sd4p)}
    print("transplants ...", flush=True)
    trans["emb+head+fnorm+fc1"] = with_parts(
        lambda k: not k.startswith("blocks."))
    for b in range(ckc["blocks"]):
        trans[f"block {b}"] = with_parts(lambda k, b=b: k.startswith(f"blocks.{b}."))
    trans["all attention"] = with_parts(
        lambda k: k.startswith("blocks.") and k.split(".")[2] in ("n1", "qn", "kn", "Wqkv", "cv"))
    trans["all MLPs"] = with_parts(
        lambda k: k.startswith("blocks.") and k.split(".")[2] in ("n2", "ff1", "ffg", "ff2"))
    sd = {k: v.clone() for k, v in sdc.items()}
    for b in range(ckc["blocks"]):
        sd[f"blocks.{b}.ff2.weight"][:, n_old:] = 0
    trans["cool, new neurons off"] = run(sd)
    for al in (0.25, 0.5, 0.75):
        trans[f"blend {al:.2f} of 4ep"] = run(
            {k: (1 - al) * sdc[k].float() + al * sd4p[k].float() for k in sdc})
    print("done", flush=True)

    rep = {"models": report, "transplants": trans,
           "weights": [dict(zip(("tensor", "norm4", "rel_main", "rel_cool"), r)) for r in ws],
           "new_neuron_share_ff2": newshare,
           "digit_geometry": {n: {"fourier_share_f1..f5": g[0].tolist(), "line_r2": g[1],
                                  "norms": g[2].tolist()} for n, g in geo.items()},
           "digit_cos_4ep_cool": cosd,
           "all_rows_cos_4ep_cool_pct": np.percentile(allcos.numpy(), [5, 25, 50, 75, 95]).tolist(),
           "items": [{"q": it["q"]} for it in items]}
    (OUT / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1,
                                                default=float))
    print(f"wrote {OUT}/report.json")


if __name__ == "__main__":
    main()
