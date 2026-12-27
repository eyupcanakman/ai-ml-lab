"""leak_check flags a val document that also sits in train, and only it."""
import json
import sys
import tempfile
from pathlib import Path

import leak_check as lc


def test_planted_leak():
    d = Path(tempfile.mkdtemp())
    leak = " ".join(f"word{i}" for i in range(60))
    clean_val = " ".join(f"other{i}" for i in range(60))
    train = ["unrelated text " * 20, "prefix " + leak + " suffix"]
    (d / "x_train.txt").write_text("".join(t + lc.SEP for t in train))
    (d / "x_val.txt").write_text(lc.SEP.join([leak, clean_val]))
    lc.TXT = d
    sys.argv = ["leak_check.py", "--procs", "2"]
    lc.main()
    r = json.load(open(d / "leak_report.json"))["x"]
    assert r["docs"] == 2 and r["flagged"] == 1 and r["items"][0]["doc"] == 0


if __name__ == "__main__":
    test_planted_leak()
    print("ok")
