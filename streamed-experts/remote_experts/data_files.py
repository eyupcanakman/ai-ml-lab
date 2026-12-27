"""Training text read from fixed file positions, so a run never repeats a
document and never reads what an earlier run or the held-out set used
(2026-10-19).

Why not HF streaming with shuffle(seed): it starts at the head of the files
and fills its buffer from up to 10 of them at once (datasets 5.1,
max_buffer_input_shards=10). A new seed therefore replays most of the same
documents: on fineweb-edu, 1,651 of the first 3,000 documents of seed 2001
were also in the first 3,000 of seed 2000. Its state_dict resume rewinds to
the start of an arrow batch: 223 of the next 3,000 documents were repeats.
The QWEN_PIECES run (seed 1001 for training, seed 777 for its held-out set)
read only from those file heads.

Here a source is a fixed list of files read one after another in a seeded
order, each file from its start row on. The position, (file number, row),
is the whole state. Start rows skip the head of every file (half of the
rows of a parquet file, the first 20,000 lines of a compressed JSON-lines
file), which is more than everything the QWEN_PIECES run took from a source
even if it had all come from one file. The last file of each source (sorted
by name) is kept for the held-out set and never trained on.

Documents pass a local shuffle buffer. After a resume the buffer starts
empty: documents that were in it are skipped, never repeated.
"""
import gzip
import hashlib
import json
import random
import time

# name -> (dataset repo, file prefix, kind, text field, skip)
#   skip < 1: share of each file's rows; skip >= 1: rows
SOURCES = {
    "fineweb": ("HuggingFaceFW/fineweb-edu", "sample/10BT/", "parquet",
                "text", 0.5),
    "finemath": ("HuggingFaceTB/finemath", "finemath-4plus/", "parquet",
                 "text", 0.5),
    # 20,000 files ~ 60M tokens, 6x what QWEN_PIECES read from code; 60,000
    # was more than the held-out file has (file 54: ~47k lines; 2026-10-19
    # the bench crashed with "source exhausted" building the held-out set)
    "code": ("codeparrot/codeparrot-clean", "file-", "jsonl.gz", "content",
             20000),
    "wiki": ("wikimedia/wikipedia", "20231101.en/", "parquet", "text", 0.5),
}


BUFFER = 2000                   # documents in the local shuffle buffer


def text_hash(t):
    return hashlib.sha1(t.encode("utf-8", "replace")).hexdigest()


SUFFIX = {"parquet": ".parquet", "jsonl.gz": ".json.gz"}


def hf_files(repo, prefix, kind):
    """-> (filesystem, sorted file paths) of one dataset source. Raises if
    there are none (2026-10-19: a ".jsonl.gz" filter matched none of
    codeparrot's ".json.gz" files)."""
    from huggingface_hub import HfApi, HfFileSystem
    files = sorted(f for f in HfApi().list_repo_files(repo,
                                                      repo_type="dataset")
                   if f.startswith(prefix) and f.endswith(SUFFIX[kind]))
    if len(files) < 2:
        raise RuntimeError(f"data: {repo} {prefix}*{SUFFIX[kind]}: "
                           f"{len(files)} files")
    return HfFileSystem(), [f"datasets/{repo}/{f}" for f in files]


def split_files(files):
    """-> (training files, held-out files): the last file is held out."""
    return files[:-1], files[-1:]


class FileStream:
    """Documents of one source from fixed positions.

    fs: an fsspec filesystem; files: paths in fixed order (the training
    files); kind: "parquet" | "jsonl.gz". The files are visited in an order
    drawn from `seed`; each from start_row(file) on. state: {"file", "row"}
    = the next unread row of the file at that place in the order."""

    def __init__(self, fs, files, kind, field, skip, seed, state=None,
                 buffer=None, log=print):
        self.fs, self.kind, self.field, self.skip = fs, kind, field, skip
        self.order = list(files)
        random.Random(seed).shuffle(self.order)
        self.buffer = BUFFER if buffer is None else buffer
        self.log = log
        self.rng = random.Random(seed * 1000003 + 17)
        if state is None:
            self.pos = {"file": 0, "row": None}       # row None = start row
        else:
            self.pos = dict(state)
        self.rows_seen = 0

    def state(self):
        """Position of the next unread row (documents in the buffer are
        before it and are dropped on resume)."""
        return dict(self.pos)

    def start_row(self, n_rows):
        return int(self.skip * n_rows) if self.skip < 1 else int(self.skip)

    def _parquet(self, path, row):
        import pyarrow.parquet as pq
        with self.fs.open(path, "rb") as f:
            pf = pq.ParquetFile(f)
            md = pf.metadata
            if row is None:
                row = self.start_row(md.num_rows)
            base = 0
            for g in range(md.num_row_groups):
                n = md.row_group(g).num_rows
                if base + n <= row:
                    base += n
                    continue
                col = pf.read_row_group(g, columns=[self.field]).column(0)
                for i in range(max(0, row - base), n):
                    yield base + i, col[i].as_py()
                base += n

    def _jsonl_gz(self, path, row):
        if row is None:
            row = self.start_row(0)
        with self.fs.open(path, "rb") as f, gzip.open(f, "rt") as g:
            for i, line in enumerate(g):
                if i < row:
                    continue
                yield i, json.loads(line).get(self.field)

    def _rows(self):
        """(text) for every row from the position on, the position kept
        current; a read error reopens the file at the same row."""
        read = self._parquet if self.kind == "parquet" else self._jsonl_gz
        while self.pos["file"] < len(self.order):
            path = self.order[self.pos["file"]]
            for attempt in range(20):
                try:
                    for i, text in read(path, self.pos["row"]):
                        self.pos["row"] = i + 1
                        self.rows_seen += 1
                        yield text
                    break
                except Exception as ex:                   # noqa: BLE001
                    self.log(f"data: {path} row {self.pos['row']} "
                             f"{type(ex).__name__}: {str(ex)[:100]}; "
                             f"reopening")
                    time.sleep(min(300, 10 * (attempt + 1)))
            else:
                raise RuntimeError(f"data: {path} failed 20 times")
            self.pos = {"file": self.pos["file"] + 1, "row": None}
        raise RuntimeError("data: source exhausted")

    def __iter__(self):
        buf = []
        for text in self._rows():
            if not text:
                continue
            buf.append(text)
            if len(buf) >= self.buffer:
                j = self.rng.randrange(len(buf))
                buf[j], buf[-1] = buf[-1], buf[j]
                yield buf.pop()


def held_docs(fs, files, kind, field, skip, need, keep, log=print):
    """The first `need` documents of the held-out files (from their start
    rows, in file order) for which keep(text) is not None.
    -> [(text, keep(text))]"""
    st = FileStream(fs, files, kind, field, skip, seed=0, buffer=1, log=log)
    st.order = list(files)                      # file order, no shuffle
    out = []
    for text in st:
        k = keep(text)
        if k is not None:
            out.append((text, k))
            if len(out) == need:
                break
    return out
