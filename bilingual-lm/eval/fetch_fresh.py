"""Fresh, uncontaminated eval text: Wikipedia articles CREATED in the last
30 days (the window recentchanges keeps), English and Turkish.

Why: the size-quality comparison had two caveats that point in opposite
directions. Our val cards come from the same sources as our train set
(in-distribution for us), and the public models may have trained on those
exact documents (contamination for them). Articles created after our corpus
was built (2026-08-25) and after every reference model's cutoff fix both:
nobody has seen them, and Wikipedia's format is in everyone's training data.

Cleaned exactly like corpus3 (NFC, html unescape, FIXTAB, non-alphabet
chars deleted, docs < 200 chars dropped), saved as uint8 char arrays in
corpus3_fresh/ so test_token_model.py --domains and compare_hf.py read them
like any other val card.

    .venv/bin/python fetch_fresh.py --chars 200000
"""
import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import requests

import prep_corpus3 as p3

UA = {"User-Agent": "blocklm-eval/1.0 (offline research eval script)"}
OUT = Path("corpus3_fresh")
# section scaffolding that the API leaves behind as bare lines
STRIP = re.compile(r"^=+ .* =+$", re.M)


def get(api, params):
    """Wikimedia throttles anonymous clients hard (a 0.05 s loop was refused
    on 2026-10-05): one request per 3 s (1/s still drew 429s), and on a refusal (non-JSON
    body) back off and retry instead of crashing."""
    for wait in (30, 60, 120, 240):
        time.sleep(3.0)
        r = requests.get(api, params=params, headers=UA, timeout=30)
        try:
            return r.json()
        except ValueError:
            print(f"  throttled ({r.status_code}), waiting {wait}s", flush=True)
            time.sleep(wait)
    raise SystemExit("Wikipedia API keeps refusing; try later")


def new_titles(lang, since):
    api = f"https://{lang}.wikipedia.org/w/api.php"
    params = {"action": "query", "list": "recentchanges", "rctype": "new",
              "rcnamespace": 0, "rcshow": "!redirect,!bot", "rclimit": 500,
              "rcend": since, "rcprop": "title|timestamp", "format": "json"}
    while True:
        r = get(api, params)
        for c in r["query"]["recentchanges"]:
            yield c["title"], c["timestamp"]
        if "continue" not in r:
            return
        params.update(r["continue"])


def extract(lang, title):
    api = f"https://{lang}.wikipedia.org/w/api.php"
    r = get(api, {"action": "query", "prop": "extracts|pageprops",
                  "explaintext": 1, "titles": title, "redirects": 1,
                  "format": "json"})
    page = next(iter(r["query"]["pages"].values()))
    if "disambiguation" in page.get("pageprops", {}):
        return ""
    return page.get("extract", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chars", type=int, default=200_000)
    ap.add_argument("--since", default="2026-09-05T00:00:00Z",
                    help="only articles created after this (recentchanges "
                         "keeps 30 days)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    for f in ("char_meta.json", "tok32000_meta.json"):
        shutil.copy(f"corpus3_data/{f}", OUT / f)
    itos = json.load(open("corpus3_data/char_meta.json"))["itos"]
    stoi = {c: i for i, c in enumerate(itos)}

    class Drop(dict):
        def __missing__(self, cp):
            self[cp] = cp if chr(cp) in stoi else None
            return self[cp]
    p3.DROP_UNKNOWN = Drop()

    for lang, name in (("en", "freshen"), ("tr", "freshtr")):
        docs, total, seen, first = [], 0, set(), None
        for title, ts in new_titles(lang, args.since):
            if title in seen:
                continue
            seen.add(title)
            doc = p3.clean(STRIP.sub("", extract(lang, title)))
            doc = re.sub(r"\n{3,}", "\n\n", doc)
            if len(doc) < 200:
                continue
            docs.append(doc)
            total += len(doc) + 1
            first = first or ts
            if total >= args.chars:
                break
        text = p3.SEP.join(docs)[:args.chars]
        arr = np.array([stoi[c] for c in text], dtype=np.uint8)
        np.save(OUT / f"{name}_val.npy", arr)
        (OUT / f"{name}_titles.txt").write_text(
            "\n".join(sorted(seen)), encoding="utf-8")
        print(f"{name}: {len(docs)} articles, {len(arr):,} chars "
              f"(newest created {first})", flush=True)


if __name__ == "__main__":
    main()
