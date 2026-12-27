"""TinyStories (V1, GPT-3.5 + GPT-4 stories) -> byte arrays for te_train.py.

Stories are separated by a single 0 byte (the "<|endoftext|>" lines are
removed, each story stripped of surrounding whitespace). Train = the first
--train-bytes bytes of TinyStories-train.txt, cut back to the last whole
story; val = all of TinyStories-valid.txt. Same output from a local copy
(--src DIR) or straight from Hugging Face (default), so the G4 sessions
never need the arrays on Kaggle.

    python te_prep.py --out /content/te
    python te_prep.py --src stories_data --out /tmp/te_local
"""
import argparse
import os
import subprocess

import numpy as np

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"


def read(src, name, nbytes):
    if src:
        with open(os.path.join(src, name), "rb") as f:
            return f.read(nbytes) if nbytes else f.read()
    rng = ["-r", f"0-{nbytes - 1}"] if nbytes else []
    return subprocess.run(["curl", "-sSfL", *rng, URL + name],
                          capture_output=True, check=True).stdout


def to_bytes(raw, whole_only):
    parts = raw.split(b"<|endoftext|>")
    if whole_only and len(parts) > 1:
        parts = parts[:-1]                      # drop the cut-off story
    stories = [s.strip() for s in parts]
    stories = [s for s in stories if s]
    return np.frombuffer(b"\x00".join(stories) + b"\x00", dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-bytes", type=int, default=300_000_000,
                    help="0 = the whole training file")
    ap.add_argument("--select-stories", type=int, default=0,
                    help="hold the last N training stories out as a "
                         "selection set (choosing among models), never "
                         "trained on and separate from val (reporting)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr = to_bytes(read(a.src, "TinyStories-train.txt", a.train_bytes),
                  a.train_bytes > 0)
    assert len(tr) > 0.9 * a.train_bytes
    if a.select_stories:
        ends = np.flatnonzero(tr == 0)
        cut = ends[-a.select_stories - 1] + 1
        np.save(f"{a.out}/bytes_select.npy", tr[cut:])
        print(f"te_prep: select {len(tr) - cut:,} bytes "
              f"({a.select_stories:,} stories)", flush=True)
        tr = tr[:cut]
    va = to_bytes(read(a.src, "TinyStories-valid.txt", 0), False)
    np.save(f"{a.out}/bytes_train.npy", tr)
    np.save(f"{a.out}/bytes_val.npy", va)
    print(f"te_prep: train {len(tr):,} bytes ({int((tr == 0).sum()):,} "
          f"stories), val {len(va):,} bytes ({int((va == 0).sum()):,} "
          f"stories) -> {a.out}", flush=True)
    assert (va == 0).sum() > 20_000
    assert not a.select_stories or (np.load(f"{a.out}/bytes_select.npy")
                                    == 0).sum() == a.select_stories


if __name__ == "__main__":
    main()
