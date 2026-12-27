"""build_bit_model: both codes are prefix-free and complete, expand() packs
bits in order and decode() inverts it, and each character's bits carry
weights summing to exactly 1 (so summed bit losses = per-character loss)."""
import numpy as np
import torch

from build_bit_model import Coder, build_codes

COUNTS = np.array([5, 1000, 700, 600, 3, 1, 0, 40, 40, 2])


def prefix_free(codes):
    return not any(a != b and b[:len(a)] == a for a in codes for b in codes)


def test_codes():
    f = build_codes("fixed", COUNTS)
    assert all(len(c) == 4 for c in f) and len(set(f)) == len(f)
    h = build_codes("huffman", COUNTS)
    assert prefix_free(h) and len(set(h)) == len(h)
    # frequent chars never longer than rare ones
    eff = np.maximum(COUNTS, 1)                 # unseen ids are counted once
    for i in range(len(eff)):
        for j in range(len(eff)):
            if eff[i] > eff[j]:
                assert len(h[i]) <= len(h[j]), (i, j)
    # Kraft equality: a complete binary code
    assert abs(sum(2.0 ** -len(c) for c in h) - 1.0) < 1e-12


def test_expand_decode_roundtrip():
    for kind in ("fixed", "huffman"):
        cd = Coder(build_codes(kind, COUNTS), "cpu")
        g = torch.Generator().manual_seed(0)
        ch = torch.randint(0, len(COUNTS), (3, 50), generator=g)
        bits, w, n = cd.expand(ch)
        for r in range(3):
            want = [b for c in ch[r].tolist() for b in cd.codes[c]]
            got = bits[r, :int(n[r])].tolist()
            assert got == want, kind
            assert cd.decode(got) == ch[r].tolist(), kind
            # weights: one full character per character
            assert abs(w[r, :int(n[r])].sum().item() - 50) < 1e-4
            assert (w[r, int(n[r]):] == 0).all()


def test_unused_pattern_decodes_to_marker():
    cd = Coder(build_codes("fixed", COUNTS), "cpu")      # 10 chars, 4 bits
    bits = list(cd.codes[3]) + [1, 1, 1, 1] + list(cd.codes[1])
    assert cd.decode(bits) == [3, -1, 1]


if __name__ == "__main__":
    test_codes(); test_expand_decode_roundtrip()
    test_unused_pattern_decodes_to_marker()
    print("all bit-model tests passed")
