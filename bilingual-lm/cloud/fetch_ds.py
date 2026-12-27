"""Download a Kaggle dataset FILE BY FILE, verify every size, fail loudly.

Why (2026-10-07): the whole-dataset download endpoint returns 404 for
multi-GB datasets (<private-dataset>; earlier a checkpoint dataset),
while single-file downloads work. The 404 silently stopped every session's
setup chain, so 67 sessions sat idle overnight.

    python fetch_ds.py <owner/dataset> <dest_dir>      # exit 1 on any failure
"""
import csv
import io
import os
import random
import subprocess
import sys
import time
import zipfile


def main():
    ds, dest = sys.argv[1], sys.argv[2]
    os.makedirs(dest, exist_ok=True)
    for attempt in range(6):
        if attempt:
            time.sleep(30 * attempt + random.uniform(0, 20))
        out = subprocess.run(["kaggle", "datasets", "files", ds, "--csv",
                              "--page-size", "200"],
                             capture_output=True, text=True).stdout
        rows = [r for r in csv.DictReader(io.StringIO(out[out.find("name,"):]))]
        if rows:
            break
    if not rows:
        sys.exit(f"FETCH_FAIL no file list for {ds}: {out[-300:]}")
    for r in rows:
        name, size = r["name"], int(r["size"])
        path = os.path.join(dest, name)
        if os.path.exists(path) and os.path.getsize(path) == size:
            continue
        # a wrong-size file left by an EARLIER version must go first: the
        # kaggle CLI treats a shorter file as a partial download and resumes
        # it, appending the new version's bytes from the old file's length
        # on. 2026-10-15 a reused session got old trainer + new tail, the
        # right total size, and a SyntaxError mid-word ("nd loss.item()").
        if os.path.exists(path):
            os.remove(path)
        for attempt in range(8):
            if attempt:
                # 429 Too Many Requests when several sessions fetch at once
                # (2026-10-08): back off instead of burning the retries
                time.sleep(min(30 * attempt, 180) + random.uniform(0, 20))
            subprocess.run(["kaggle", "datasets", "download", "-d", ds, "-f", name,
                            "-p", dest, "-q"])
            z = path + ".zip"
            if os.path.exists(z):                   # Kaggle zips some files
                zipfile.ZipFile(z).extractall(dest)
                os.remove(z)
            if os.path.exists(path) and os.path.getsize(path) == size:
                print(f"ok {name} {size:,}", flush=True)
                break
        else:
            sys.exit(f"FETCH_FAIL {name}: expected {size:,} bytes")
    print(f"FETCH_OK {ds} ({len(rows)} files)")


if __name__ == "__main__":
    main()
