"""build_corpus5 cleaning rules on synthetic text (no real personal data)."""
from build_corpus5 import (Boilerplate, QUOTE_HDR, clean, drop_lines, fix_pdf,
                           tckn_ok)


def make_tckn(first9):
    d = [int(c) for c in first9]
    d10 = (sum(d[0:9:2]) * 7 - sum(d[1:8:2])) % 10
    d11 = (sum(d) + d10) % 10
    return first9 + str(d10) + str(d11)


def test_personal_data():
    t = clean("yazın: ali.veli @ ornek.edu.tr ya da a@b.co\n"
              "IBAN TR12 0006 1005 1978 6457 8413 26 hesabına\n"
              "cep: 532 123 45 67 arayın")
    assert "@" not in t and "ornek" not in t
    assert "TR12" not in t and "6457" not in t
    assert "532" not in t and "cep" in t
    good = make_tckn("123456789")
    assert tckn_ok(good)
    assert good not in clean(f"TC kimlik {good} olan")
    bad = good[:-1] + str((int(good[-1]) + 1) % 10)
    assert bad in clean(f"sipariş no {bad}")          # not a valid ID: kept
    assert "protected" not in clean("mail [email protected] now")


def test_pdf_fix():
    legacy = " ".join(["dayan›yor do¤ru yaklaﬂ›k"] * 12)
    out = fix_pdf(legacy)
    assert "dayanıyor" in out and "doğru" in out and "yaklaşık" in out
    prose = "Bu bölümde konunun ayrıntıları uzun bir paragrafla anlatılıyor. " * 3
    t = (f"Giriş\n{prose}\n| a | b |\n|---|---|\nİçindekiler ........ 12\n"
         "Ad: ________\nmetin  burada")
    out = fix_pdf(t)
    assert "|---|" not in out and "....." not in out and "____" not in out
    assert "metin burada" in out
    assert fix_pdf("| x | y |\n" * 20 + "kısa") == ""      # >30% table
    # Cyrillic look-alikes inside Latin words map to the Latin letter they
    # LOOK like (е->e, о->o, а->a); pure Cyrillic words are left alone
    assert fix_pdf("bеlgе ve okul") == "belge ve okul"
    assert fix_pdf("слово ve kitap") == "слово ve kitap"


def test_forum_quote():
    t = drop_lines("ahmet123' Alıntı:\nmerhaba\nAlıntı:\nselam", QUOTE_HDR)
    assert t == "merhaba\nselam"


def test_boilerplate():
    docs = [f"doc {i} body text here\nFollow us on social media for more news"
            for i in range(50)]
    out = list(Boilerplate(n=20, frac=0.1)(iter(docs)))
    assert len(out) == 50 and all("Follow us" not in d for d in out)
    assert out[30].startswith("doc 30")


if __name__ == "__main__":
    test_personal_data(); test_pdf_fix(); test_forum_quote()
    test_boilerplate()
    print("all corpus5 cleaning tests passed")


def test_val_head():
    from build_corpus5 import val_head
    assert val_head("short", 100) == "short"
    doc = "\n".join(["x" * 40] * 10)          # 10 lines of 41 chars
    out = val_head(doc, 100)
    assert out == "x" * 40 + "\n" + "x" * 40    # cut at a line end
    assert val_head("y" * 500, 100) == "y" * 100   # no line end: hard cut


def test_phrase_refusal():
    from build_corpus5 import REFUSAL
    for t in ("No answer", "No table\nNo question-answer pair", "  no math problem"):
        assert REFUSAL.match(t), t
    for t in ("Table:\n- **Bede:** monk", "Q: What is ...", "Nobody knows"):
        assert not REFUSAL.match(t), t
