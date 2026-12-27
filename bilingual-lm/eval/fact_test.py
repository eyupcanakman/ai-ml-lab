"""Expanded fact test for the corpus6 eval suite (2026-10-11; the
15-fact facts_probe.py is too small to separate screen arms).

Facts: Wikidata countries (instance of sovereign state, not dissolved) with
capital (P36), continent (P30), official language (P37), currency (P38),
labels in English and Turkish (eval_data/wikidata/*.json, fetched with the
SPARQL queries in the docstring of fetch() below). Countries with several
true answers (e.g. three capitals) count any of them.

Each fact is asked in both languages as a completion, e.g.
    The capital of France is | Paris
    Fransa'nın başkenti | Paris
and scored as a 10-way choice: the right answer against 9 wrong answers of
the same kind (other countries' capitals, ...), by head A's total log
probability of each completion. Accuracy = the right answer ranks first;
chance = 10%. Also reported: mean log P of the right answer.

Every prompt starts with the document separator and a space, so its first
word gets the ordinary mid-text token (2026-10-14). Before, the prompt
started at position 0 with neither; the Turkish templates begin with the
country name, which then split into start-of-text pieces ("Av", "ust",
"ral", "ya'nın" instead of " Avustral", "ya'nın") and lost Turkish ~9
points: corpus6 cooldown model TR 44.0% -> 52.8%, EN 59.0% -> 60.4%.

    .venv/bin/python fact_test.py ckpt1.pt [ckpt2.pt ...]
"""
import argparse
import json
import re
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from build_tok4 import Fold
from build_tokenizer import make_encoder
from test_token_model import load_model

D = "eval_data/wikidata"
BACK, FRONT = set("aıouAIOU"), set("eiöüEİÖÜ")


def genitive(name):
    """Turkish genitive of a proper name: Türkiye'nin, Fransa'nın,
    Tunus'un, Ürdün'ün (vowel harmony on the last vowel; a buffer n after
    a final vowel)."""
    vow = [c for c in name if c.lower() in "aeıioöuü"]
    last = vow[-1].lower() if vow else "e"
    suf = {"a": "ın", "ı": "ın", "e": "in", "i": "in", "o": "un", "u": "un",
           "ö": "ün", "ü": "ün"}[last]
    return f"{name}'{'n' if name[-1].lower() in 'aeıioöuü' else ''}{suf}"


TEMPLATES = {
    "capital": ("The capital of {c} is", "{g} başkenti"),
    "continent": ("{c} is a country in", "{g} bulunduğu kıta"),
    "language": ("The official language of {c} is", "{g} resmî dili"),
    "currency": ("The currency of {c} is the", "{g} para birimi"),
}


def load_facts():
    """-> {relation: {country_en: (country_tr, {lang: set(answers)})}}"""
    v = lambda r, k: r[k]["value"] if k in r else None
    rows = json.load(open(f"{D}/countries.json"))["results"]["bindings"]
    rows2 = json.load(open(f"{D}/lang_cur.json"))["results"]["bindings"]
    names = {}
    facts = defaultdict(lambda: defaultdict(lambda: {"en": set(), "tr": set()}))
    for r in rows:
        c = v(r, "cEn")
        names[c] = v(r, "cTr")
        facts["capital"][c]["en"].add(v(r, "capEn"))
        facts["capital"][c]["tr"].add(v(r, "capTr"))
        facts["continent"][c]["en"].add(v(r, "contEn"))
        facts["continent"][c]["tr"].add(v(r, "contTr"))
    for r in rows2:
        c = v(r, "cEn")
        if c not in names:
            continue
        for rel, ke, kt in (("language", "langEn", "langTr"),
                            ("currency", "curEn", "curTr")):
            if v(r, ke) and v(r, kt):
                facts[rel][c]["en"].add(v(r, ke))
                facts[rel][c]["tr"].add(v(r, kt))
    return names, facts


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
        return np.frombuffer(b"".join(enc(w) for w in word_re.findall(t)),
                             dtype=np.uint16).astype(np.int64).tolist()

    def encode_doc(t):
        """separator + space: the first word in its mid-text form"""
        return [sep] + encode(" " + t)

    names, facts = load_facts()
    rng = np.random.default_rng(0)
    items = []                  # (rel, lang, prompt, [choices], gold index)
    for rel, per in facts.items():
        for lang in ("en", "tr"):
            pool = sorted({x for c in per for x in per[c][lang]})
            for c in sorted(per):
                true = per[c][lang]
                if not true:
                    continue
                gold = sorted(true)[0]
                wrong = [x for x in pool if x not in true]
                k = min(a.k, len(wrong) + 1)     # continents: ~8 in total
                if k < 3:
                    continue
                pick = list(rng.choice(wrong, k - 1, replace=False))
                t_en, t_tr = TEMPLATES[rel]
                prompt = (t_en.format(c=c) if lang == "en"
                          else t_tr.format(g=genitive(names[c])))
                items.append((rel, lang, prompt, [gold] + pick, 0))
    print(f"{len(items)} facts x {a.k} choices "
          f"({', '.join(f'{r} {sum(i[0] == r for i in items)}' for r in facts)})")

    for path in a.ckpts:
        m, _ = load_model(path, a.device)
        m.eval()
        hit, lpg, nch = defaultdict(list), defaultdict(list), defaultdict(list)
        with torch.no_grad():
            for rel, lang, prompt, choices, g in items:
                p = encode_doc(prompt)
                seqs = [encode_doc(prompt + " " + ch) for ch in choices]
                # the prompt's tokens must survive appending the answer
                seqs = [s if s[:len(p)] == p else p + encode(" " + ch)
                        for s, ch in zip(seqs, choices)]
                L = max(len(s) for s in seqs)
                x = torch.tensor([s + [0] * (L - len(s)) for s in seqs],
                                 device=a.device)
                lp = F.log_softmax(m(x).float(), -1)
                scores = []
                for j, s in enumerate(seqs):
                    idx = torch.arange(len(p) - 1, len(s) - 1, device=a.device)
                    tgt = torch.tensor(s[len(p):], device=a.device)
                    scores.append(lp[j, idx, tgt].sum().item())
                hit[rel, lang].append(int(np.argmax(scores)) == g)
                nch[rel, lang].append(len(choices))
                lpg[rel, lang].append(scores[g])
        row = {"model": path}
        print(f"\n===== {path}")
        for rel in facts:
            for lang in ("en", "tr"):
                h = hit[rel, lang]
                row[f"{rel}_{lang}"] = round(float(np.mean(h)), 4)
                print(f"{rel:<10} {lang}  accuracy {np.mean(h):6.1%} "
                      f"(n={len(h)}, chance {np.mean([1 / k for k in nch[rel, lang]]):.0%})"
                      f"  mean log P(right) {np.mean(lpg[rel, lang]):7.3f}")
        allh = [x for v in hit.values() for x in v]
        row["all"] = round(float(np.mean(allh)), 4)
        row["en"] = round(float(np.mean([x for (r, l), v in hit.items()
                                         if l == "en" for x in v])), 4)
        row["tr"] = round(float(np.mean([x for (r, l), v in hit.items()
                                         if l == "tr" for x in v])), 4)
        ch = np.mean([1 / k for v in nch.values() for k in v])
        print(f"ALL accuracy {row['all']:.1%} (EN {row['en']:.1%}, "
              f"TR {row['tr']:.1%}); chance {ch:.1%}")
        print(json.dumps(row))


if __name__ == "__main__":
    main()
