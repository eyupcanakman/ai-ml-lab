"""build_tok5: the held tail is whole documents, nothing lost or doubled."""
import json
import multiprocessing as mp
import tempfile
from pathlib import Path

from build_tok4 import Fold, _init
from build_tok5 import SEP, TOK, enc_file, split_at


def test_split_at():
    t = "aaa" + SEP + "bbbb" + SEP + "cc" + SEP
    assert split_at(t, 0) == ("", t)
    assert split_at(t, 2) == ("aaa" + SEP, "bbbb" + SEP + "cc" + SEP)
    assert split_at(t, 5) == ("aaa" + SEP + "bbbb" + SEP, "cc" + SEP)
    assert split_at(t, 99) == (t, "")


def test_enc_file_hold():
    meta = json.load(open(TOK))
    a, itos = meta["alphabet"], meta["itos"]
    merges = [(tuple(p), n) for p, n in meta["merges"]]
    stoi = {c: i for i, c in enumerate(a)}
    docs = [f"document number {i} about the sea" for i in range(200)]
    text = "".join(d + SEP for d in docs)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x_train.txt"
        p.write_text(text, encoding="utf-8")
        with mp.Pool(2, _init, (merges, stoi)) as pool:
            # tiny blocks so the split falls inside a later block
            m, h, nm, nh = enc_file(p, Fold(set(a)), pool, hold=1000.0,
                                    total=len(text), block=700)
    dm = "".join(itos[i] for i in m)
    dh = "".join(itos[i] for i in h)
    assert dm + dh == text and nm + nh == len(text)
    assert dm.endswith(SEP) and 1000 - 40 < nh <= 1000
    assert dh.startswith("document number")




def test_unmoji():
    from build_tok5 import unmoji
    bad = "nightâ€™s â€œyesâ€\x9d aâ€“b aâ€”b â€‹x Park.Â\xa0Here"
    assert unmoji(bad) == "night’s “yes” a–b a—b x Park.\xa0Here"
    assert unmoji("Âme plain text") == "Âme plain text"


if __name__ == "__main__":
    test_split_at()
    test_enc_file_hold()
    test_unmoji()
    print("ok")
