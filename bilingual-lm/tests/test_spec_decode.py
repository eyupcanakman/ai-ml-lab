"""spec_decode.decode: checked decoding with 1-4 heads reproduces 1-head
greedy text exactly, doc_end stops at the end-of-document token without
changing anything before it (greedy and sampled), the confidence gate
only changes how many drafts are made, never the greedy text, and the KV
cache (kv=True) reproduces the uncached decoder token for token."""
import torch

from build_token_model import TokenModel
from spec_decode import decode


def make():
    torch.manual_seed(0)
    m = TokenModel(64, 32, 32, 64, slots=2, blocks=2, block_heads=4, dq=8,
                   ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                   tie=True, qk_norm=True, vres=True, final_norm=True,
                   mtp=3, init_scale=0.02)
    for b in m.mtp:                     # branches that disagree with A
        torch.nn.init.normal_(b.nxt.weight, std=0.3)
    return m.eval()


PROMPT = [5, 17, 3, 42, 8, 8, 30, 1, 11, 60]


def test_greedy_matches_one_head():
    m = make()
    with torch.no_grad():
        ref = decode(m, PROMPT, 40, 1, 0, 0, "cpu")[0]
        for heads in (2, 3, 4):
            out, passes, acc, prop, *_ = decode(m, PROMPT, 40, heads, 0, 0,
                                                "cpu")
            assert out == ref, heads
            assert prop > acc               # some drafts were rejected


def test_doc_end_truncates():
    m = make()
    with torch.no_grad():
        for heads in (1, 4):
            for temp in (0, 0.8):
                full = decode(m, PROMPT, 40, heads, temp, 3, "cpu")[0]
                # any token can play the end-of-document token: take one
                # that first appears mid-output
                end = next(t for t in full[5:] if t not in full[:5])
                cut = full[:full.index(end)]
                out = decode(m, PROMPT, 40, heads, temp, 3, "cpu",
                             doc_end=end)[0]
                assert out == cut, (heads, temp)
                assert end not in out


def test_gate():
    m = make()
    with torch.no_grad():
        ref = decode(m, PROMPT, 40, 1, 0, 0, "cpu")[0]
        for gate in (0.05, 0.3, 0.9):
            r = decode(m, PROMPT, 40, 4, 0, 0, "cpu", gate=gate)
            assert r[0] == ref, gate                    # greedy text
        for temp in (0, 0.8):
            # gate 0 = no gate
            a = decode(m, PROMPT, 40, 4, temp, 5, "cpu")
            b = decode(m, PROMPT, 40, 4, temp, 5, "cpu", gate=0.0)
            assert a[0] == b[0] and a[-1] == b[-1]
            # a gate above every probability: only branch B ever runs,
            # which is exactly 2-head decoding (same random draws)
            two = decode(m, PROMPT, 40, 2, temp, 5, "cpu")
            g = decode(m, PROMPT, 40, 4, temp, 5, "cpu", gate=1.01)
            assert g[0] == two[0], temp
            assert g[-1] == two[-1]                     # branch calls
        # a real gate runs fewer branches than no gate
        full = decode(m, PROMPT, 40, 4, 0.8, 5, "cpu")
        gated = decode(m, PROMPT, 40, 4, 0.8, 5, "cpu", gate=0.3)
        assert gated[-1] < full[-1]


def test_kv_trunk_rows_match_full_forward():
    from kv_cache import KVCache
    m = make()
    seq = PROMPT + [7, 3, 9, 50, 2, 2, 41, 13, 6, 27, 33]
    with torch.no_grad():
        full = m(torch.tensor([seq]))[0]                 # head A logits
        c = KVCache(m)
        rows = [c.extend(seq[:7]), c.extend(seq[7:8]), c.extend(seq[8:])]
        h = torch.cat(rows, 1)
        got = m.head(m.fnorm(h))[0]
        assert torch.allclose(got, full, atol=1e-5), (got - full).abs().max()
        c.truncate(9)                                    # rollback + redo
        again = m.head(m.fnorm(c.extend(seq[9:])))[0]
        assert torch.allclose(again, full[9:], atol=1e-5)


def test_kv_decode_matches_uncached():
    m = make()
    with torch.no_grad():
        for heads in (1, 2, 3, 4):
            for temp in (0, 0.8):
                for gate in (0.0, 0.3):
                    a = decode(m, PROMPT, 40, heads, temp, 7, "cpu",
                               gate=gate)
                    b = decode(m, PROMPT, 40, heads, temp, 7, "cpu",
                               gate=gate, kv=True)
                    assert a[0] == b[0], (heads, temp, gate)
                    assert a[1:4] == b[1:4] and a[-1] == b[-1]
        full = decode(m, PROMPT, 40, 4, 0.8, 3, "cpu")[0]
        end = next(t for t in full[5:] if t not in full[:5])
        out = decode(m, PROMPT, 40, 4, 0.8, 3, "cpu", doc_end=end, kv=True)
        assert out[0] == full[:full.index(end)]


if __name__ == "__main__":
    test_greedy_matches_one_head()
    test_doc_end_truncates()
    test_gate()
    test_kv_trunk_rows_match_full_forward()
    test_kv_decode_matches_uncached()
    print("ok")
