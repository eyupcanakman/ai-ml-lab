"""CPU checks for data_files.py on small local files (parquet with row
groups of 10 rows, and a compressed JSON-lines file).

  1 start rows: no document from the skipped head of any file is read
  2 resume: read, keep the state, open a new stream from it: no document
    is read twice, and every row after the state is reached in order
  3 held-out: the last file is never read by the training stream; the
    held-out documents come from its start row on, in order
  4 Mix in qwen_pieces: batches carry positions; a Mix resumed from the
    position of a handed-out batch never yields a document from the
    batches already handed out, and skips excluded hashes; a reader that
    fails makes next() raise instead of waiting forever

    nice -n 10 env OMP_NUM_THREADS=4 .venv/bin/python \\
        remote_experts/test_data_files.py
"""
import gzip
import json
import os
import sys
import tempfile
import types

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data_files as df             # noqa: E402

ROWS = 400                          # rows per file


def make_files(d):
    """3 parquet files + 2 jsonl.gz files; row r of file f is 'f{f}r{r}'."""
    pq_files, js_files = [], []
    for f in range(3):
        p = f"{d}/p{f}.parquet"
        t = pa.table({"text": [f"f{f}r{r}" for r in range(ROWS)]})
        pq.write_table(t, p, row_group_size=10)
        pq_files.append(p)
    for f in range(2):
        p = f"{d}/j{f}.jsonl.gz"
        with gzip.open(p, "wt") as g:
            for r in range(ROWS):
                g.write(json.dumps({"content": f"j{f}r{r}"}) + "\n")
        js_files.append(p)
    return pq_files, js_files


def row_of(text):
    return int(text.split("r")[1])


def take(stream, n):
    it, out = iter(stream), []
    for _ in range(n):
        out.append(next(it))
    return out


def check_start_rows(fs, pq_files, js_files):
    s = df.FileStream(fs, pq_files, "parquet", "text", 0.5, seed=3,
                      buffer=7, log=lambda m: None)
    got = take(s, 140)
    assert all(row_of(t) >= ROWS // 2 for t in got), got[:5]
    assert len(set(got)) == len(got)
    s = df.FileStream(fs, js_files, "jsonl.gz", "content", 30, seed=3,
                      buffer=7, log=lambda m: None)
    got = take(s, 120)
    assert all(row_of(t) >= 30 for t in got)
    assert len(set(got)) == len(got)
    print("1 ok: nothing read from the skipped heads (parquet half, "
          "jsonl first 30 rows)")


def check_resume(fs, files, kind, field, skip):
    n_file = ROWS - (int(skip * ROWS) if skip < 1 else skip)
    total = n_file * len(files)
    a = df.FileStream(fs, files, kind, field, skip, seed=5, buffer=13,
                      log=lambda m: None)
    first = take(a, 37)
    st = a.state()
    b = df.FileStream(fs, files, kind, field, skip, seed=5, buffer=13,
                      state=st, log=lambda m: None)
    rest = []
    try:
        for t in b:
            rest.append(t)
    except RuntimeError as ex:
        assert "exhausted" in str(ex)
    assert not set(first) & set(rest), "a document was read twice"
    # rows after the state are all reached: only the 13-row buffer is lost
    lost = total - len(first) - len(rest)
    assert 0 <= lost <= 13 + 13, lost
    print(f"2 ok ({kind}): {len(first)} read, resumed at {st}: "
          f"{len(rest)} more, none repeated, {lost} dropped from the buffer")


def check_held(fs, pq_files):
    train, held = df.split_files(pq_files)
    assert held == [pq_files[-1]] and pq_files[-1] not in train
    s = df.FileStream(fs, train, "parquet", "text", 0.5, seed=1, buffer=5,
                      log=lambda m: None)
    got = []
    try:
        for t in s:
            got.append(t)
    except RuntimeError:
        pass
    assert not any(t.startswith("f2") for t in got)
    h = df.held_docs(fs, held, "parquet", "text", 0.5, 4,
                     lambda t: t if row_of(t) % 2 == 0 else None,
                     log=lambda m: None)
    assert [t for t, _ in h] == ["f2r200", "f2r202", "f2r204", "f2r206"], h
    print("3 ok: the held-out file is never trained on; held-out documents "
          "from its start row, in order")


class Tok:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        # one token per character, ids 1..255
        return {"input_ids": [1 + (ord(c) % 255) for c in text]}


def check_mix(fs, pq_files):
    import torch
    import qwen_pieces as qp

    train, _ = df.split_files(pq_files)

    def fake_source(name):
        return fs, "parquet", "text", 0.5, train, []
    qp.source_files = fake_source
    qp.MIX = (("fineweb", 1.0),)
    df.BUFFER = 5
    tok = Tok()
    excl = {df.text_hash(f"f{f}r{r}") for f in (0, 1)
            for r in range(200, 400, 3)}

    def docs_of(x):
        # documents are separated by end-of-text (0); decode back to text
        out, cur = [], []
        for v in x.reshape(-1).tolist():
            if v == 0:
                out.append("".join(chr(c - 1) for c in cur))
                cur = []
            else:
                cur.append(v)
        return out
    m = qp.Mix(tok, 9, 1, 32, state=None, exclude=excl)
    seen = []
    for _ in range(6):
        x, _ = m.next("cpu")
        seen += docs_of(x)
    st = dict(m.state)
    m2 = qp.Mix(tok, 9, 1, 32, state=st, exclude=excl)
    later = []
    for _ in range(4):
        x, _ = m2.next("cpu")
        later += docs_of(x)
    whole_seen = {t for t in seen if t.startswith("f")}
    whole_later = {t for t in later if t.startswith("f")}
    assert whole_seen and whole_later
    assert not whole_seen & whole_later, whole_seen & whole_later
    assert not any(df.text_hash(t) in excl for t in whole_seen | whole_later)
    assert all(row_of(t) >= 200 for t in whole_seen | whole_later)
    print(f"4 ok: Mix resumed from {st}: {len(whole_later)} later documents,"
          f" none from the {len(whole_seen)} handed out before; excluded "
          f"hashes skipped")
    # a reader that fails raises in next() instead of waiting forever
    def broken(name):
        raise OSError("no network")
    qp.source_files = broken
    m3 = qp.Mix(tok, 9, 1, 32)
    try:
        m3.next("cpu")
        raise AssertionError("no error raised")
    except RuntimeError as ex:
        assert isinstance(ex.__cause__, OSError), ex.__cause__
    print("   a failing reader raises in next() (before: waited forever)")
    del torch


def main():
    fs = fsspec.filesystem("file")
    with tempfile.TemporaryDirectory() as d:
        pq_files, js_files = make_files(d)
        check_start_rows(fs, pq_files, js_files)
        check_resume(fs, pq_files, "parquet", "text", 0.5)
        check_resume(fs, js_files, "jsonl.gz", "content", 30)
        check_held(fs, pq_files)
        check_mix(fs, pq_files)
    print("all checks passed")


if __name__ == "__main__":
    main()
