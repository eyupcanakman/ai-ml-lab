"""Held-out Wikidata facts for the corpus6 eval suite (logs/corpus6_plan.md
"expanded fact test"): 390 (subject, relation, object) facts, 30 per
relation, that gen_wikidata_facts.py and gen_kelm.py kept OUT of the
templated training facts (eval_data/wikidata/heldout_facts.jsonl). The
subject's other facts were trained on; this one was not, so a hit means
the model learned it from ordinary text (Wikipedia, web) or not at all.

Each fact is written as a sentence with the training templates
(gen_wikidata_facts.T), once in English and once in Turkish, with the true
object and with 9 wrong objects of the same relation (other held-out
facts' objects). The template is the same for all 10 sentences (Turkish:
the first one every candidate can fill, since suffixed forms need a
readable name). Score = head A's total log probability of the whole
sentence after a document separator; only the object differs, so this
ranks the objects. Accuracy = the true sentence ranks first; chance 10%.

    .venv/bin/python eval_facts_heldout.py ckpt1.pt [ckpt2.pt ...]
"""
import argparse
import json
import random
import re
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

import gen_wikidata_facts as g
from build_tok4 import Fold
from build_tokenizer import make_encoder
from test_token_model import load_model

FACTS = "eval_data/wikidata/heldout_facts.jsonl"


def fill(lang, p, t, s, o):
    if lang == "en":
        o_the = ("the " + o) if (p in g.THE_RELS and o[:1].islower()) else o
        return t.format(s=s, o=o_the, a_o=g.a_an(o), y="", n="")
    kw = dict(s=s, o=o, y="", n_tr="")
    if "{s_gen}" in t:
        kw["s_gen"] = g.suffix(s, "gen")
    for k in ("gen", "loc", "abl", "dat", "dir"):
        if "{o_" + k + "}" in t:
            kw["o_" + k] = g.suffix(o, k)
    return t.format(**kw)


def usable(lang, t, s, objs):
    """the Turkish rules of gen_wikidata_facts.render, for every candidate"""
    if lang == "en":
        return True
    if "{s_gen}" in t and not g.readable(s):
        return False
    for o in objs:
        if re.search(r"\{o_(gen|loc|abl|dat|dir)\}", t) and not g.readable(o):
            return False
        if not o[:1].isupper() and re.search(r"\{o_(gen|dat)\}", t):
            return False
    return True


def items(k):
    rows = [json.loads(l) for l in open(FACTS)]
    by_rel = defaultdict(list)
    for r in rows:
        by_rel[r["p"]].append(r)
    out = []                    # (rel, lang, [sentences], gold index 0)
    for i, r in enumerate(rows):
        for lang in ("en", "tr"):
            rng = random.Random(f"{i}-{lang}")
            s, o = r[f"s_{lang}"], r[f"o_{lang}"]
            pool = sorted({x[f"o_{lang}"] for x in by_rel[r["p"]]} - {o})
            objs = [o] + rng.sample(pool, min(k - 1, len(pool)))
            en_t, tr_t = g.T[r["p"]]
            ts = [t for t in (en_t if lang == "en" else tr_t)
                  if usable(lang, t, s, objs)]
            if not ts:
                continue
            out.append((r["p_en"], lang, [fill(lang, r["p"], ts[0], s, x)
                                          for x in objs], 0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--k", type=int, default=10, help="choices per fact")
    a = ap.parse_args()
    meta = json.load(open("corpus5_data/tok32000_meta.json"))
    word_re = re.compile(meta["word_re"])
    enc = make_encoder([(tuple(p), n) for p, n in meta["merges"]],
                       {c: i for i, c in enumerate(meta["alphabet"])})
    fold = Fold(set(meta["alphabet"]))
    sep = meta["itos"].index("\x00")

    def encode(t):
        t = t.translate(fold)
        return [sep] + np.frombuffer(b"".join(enc(w) for w in word_re.findall(t)),
                                     dtype=np.uint16).astype(np.int64).tolist()

    its = items(a.k)
    print(f"{len(its)} fact sentences x {a.k} choices "
          f"(EN {sum(i[1] == 'en' for i in its)}, TR {sum(i[1] == 'tr' for i in its)})")
    for rel, lang, sents, _ in its[:2] + [x for x in its if x[1] == "tr"][:2]:
        print(f"  [{lang}] {sents[0]}   (wrong e.g. {sents[1]})")

    for path in a.ckpts:
        m, _ = load_model(path, a.device)
        m.eval()
        hit = defaultdict(list)
        with torch.no_grad():
            for rel, lang, sents, gi in its:
                seqs = [encode(s) for s in sents]
                L = max(len(s) for s in seqs)
                x = torch.tensor([s + [0] * (L - len(s)) for s in seqs],
                                 device=a.device)
                lp = F.log_softmax(m(x).float(), -1)
                sc = []
                for j, s in enumerate(seqs):
                    idx = torch.arange(0, len(s) - 1, device=a.device)
                    tgt = torch.tensor(s[1:], device=a.device)
                    sc.append(lp[j, idx, tgt].sum().item())
                hit[rel, lang].append(int(np.argmax(sc)) == gi)
        print(f"\n===== {path}")
        row = {"model": path}
        for rel in sorted({r for r, _ in hit}):
            print(f"{rel:<24} " + "  ".join(
                f"{lang} {np.mean(hit[rel, lang]):6.1%} (n={len(hit[rel, lang])})"
                for lang in ("en", "tr") if hit[rel, lang]))
        for lang in ("en", "tr"):
            v = [x for (r, l), h in hit.items() if l == lang for x in h]
            row[lang] = round(float(np.mean(v)), 4)
            row[f"{lang}_n"] = len(v)
        allh = [x for h in hit.values() for x in h]
        row["all"] = round(float(np.mean(allh)), 4)
        print(f"ALL accuracy {row['all']:.1%} (EN {row['en']:.1%}, "
              f"TR {row['tr']:.1%}); chance {1 / a.k:.0%}")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
