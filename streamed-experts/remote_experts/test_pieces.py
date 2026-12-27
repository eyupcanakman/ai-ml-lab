"""Checks for pieces.py (checks run before any G4 spend). CPU, fp32, a tiny randomly
initialized SmallThinker built from the model's own code. Needs .venv-st
(transformers 4.53.3):

    nice -n 10 env OMP_NUM_THREADS=4 .venv-st/bin/python remote_experts/test_pieces.py [N ...]
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pieces  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TINY = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, moe_ffn_hidden_size=48,
            moe_num_primary_experts=8, moe_num_active_primary_experts=2,
            vocab_size=200, rope_layout=[1, 1], sliding_window_layout=[0, 0])


def tiny_model(seed=0):
    """The real config.json with small shapes; random weights."""
    Config, LM = pieces.smallthinker_classes()
    c = json.load(open(os.path.join(HERE, "smallthinker", "config_4b.json")))
    c = {k: v for k, v in c.items() if k not in ("architectures", "auto_map")}
    c.update(TINY)
    torch.manual_seed(seed)
    return LM(Config(**c)).eval()


def tokens(seed=1):
    torch.manual_seed(seed)
    return torch.randint(0, TINY["vocab_size"], (2, 24))


def logits(m, x):
    with torch.no_grad():
        return m(x).logits


def test_1_patch_equals_transformers():
    """All pieces kept: the patched MoE forward gives their logits."""
    m, x = tiny_model(), tokens()
    ref = logits(m, x)
    pieces.patch(m, pieces.State())
    out = logits(m, x)
    d = (ref - out).abs().max().item()
    print(f"  max |transformers - patched| = {d:.2e} "
          f"(bit-identical: {torch.equal(ref, out)})")
    assert d < 1e-6, d


def test_2_oracle_mask_bit_identical():
    """Keep only the NEEDED pieces (a column with gate > 0): the output does
    not change by a single bit, at every piece size."""
    m, x = tiny_model(), tokens()
    S = pieces.State()
    pieces.patch(m, S)
    ref = logits(m, x)
    for P in (8, 16, 48):
        kept, total = [0], [0]

        def keep(li, e, rows, xr, ur, g, P=P):
            k = pieces.needed(g, P)
            kept[0] += int(k.sum())
            total[0] += k.numel()
            return k
        S.keep = keep
        S.record = True
        out = logits(m, x)
        # the recorded gate signs give the same needed pieces the mask used
        rec = sum(int(pieces.labels_from(S.rec[li]["pos"], P).sum())
                  for li in S.rec)
        print(f"  P={P:>2} ({48 // P:>2} columns): needed {kept[0] / total[0]:.1%}"
              f" of pieces, bit-identical: {torch.equal(ref, out)}, "
              f"recorded labels agree: {rec == kept[0]}")
        assert torch.equal(ref, out), P
        assert rec == kept[0], (rec, kept[0])
    S.keep, S.record = None, False


def test_3_drop_one_piece():
    """Dropping one NEEDED piece of one token changes the output; dropping
    one unneeded piece changes nothing."""
    m, x = tiny_model(), tokens()
    S = pieces.State()
    pieces.patch(m, S)
    ref = logits(m, x)
    P = 48                                   # single columns: both kinds exist
    for want in (True, False):
        hit = []

        def keep(li, e, rows, xr, ur, g):
            k = torch.ones(len(rows), P, dtype=torch.bool)
            if li == 0 and not hit:
                n = pieces.needed(g, P)
                r, p = torch.nonzero(n == want)[0].tolist()
                k[r, p] = False
                hit.append((e, int(rows[r]), p))
            return k
        S.keep = keep
        out = logits(m, x)
        same = torch.equal(ref, out)
        d = (ref - out).abs().max().item()
        print(f"  drop a {'needed' if want else 'unneeded'} column "
              f"(expert, row, column) {hit[0]}: max change {d:.2e}")
        assert same != want, (want, d)
    S.keep = None


def test_4_bytes():
    """Byte formulas on the real shapes, by hand: 1536 wide, 768 columns,
    4 experts per token, 16 pieces of 48 columns, bf16."""
    H, F, k, P = 1536, 768, 4, 16
    assert pieces.bytes_whole(H, F, k, 2) == 4 * 3 * 1536 * 768 * 2 == 28_311_552
    assert pieces.bytes_pieces(H, F, P, 10, 2) == 10 * 3 * 1536 * 48 * 2 == 4_423_680
    assert (pieces.bytes_gate_first(H, F, P, k, 10, 2)
            == (4 * 1536 * 768 + 10 * 2 * 1536 * 48) * 2 == 12_386_304)
    assert pieces.bytes_whole(H, F, k, 0.5) * 4 == pieces.bytes_whole(H, F, k, 2)
    print("  whole 28,311,552 B; 10 pieces 4,423,680 B; gate-first with 10 "
          "needed 12,386,304 B (bf16); 4-bit = bf16 / 4")


def test_5_predictor_learns_planted_pattern():
    """A predictor learns piece labels that depend on the input: piece p of
    every expert is needed when h[:, p] > 0 (half the labels positive)."""
    torch.manual_seed(0)
    H, E, P, N, k = 16, 4, 8, 512, 2
    h = torch.randn(N, H)
    idx = torch.stack([torch.randperm(E)[:k] for _ in range(N)])
    lab = (h[:, :P] > 0)[:, None, :].expand(N, k, P)
    pred = pieces.Predictor(H, E, P, r=32)
    opt = torch.optim.Adam(pred.parameters(), lr=1e-2)
    for s in range(301):
        loss = pieces.predictor_loss(pred, h, idx, lab)
        if s == 0:
            first = loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        sc = pieces.chosen_scores(pred, h, idx)
    thr = pieces.threshold_for_recall(sc, lab, 0.99)
    rec = pieces.recall(sc, lab, thr)
    share = (sc > thr).float().mean().item()
    print(f"  loss {first:.3f} -> {loss.item():.3f}; threshold for 99% recall "
          f"{thr:.3f}: recall {rec:.4f}, fetched {share:.1%} of pieces "
          f"(needed {lab.float().mean().item():.1%})")
    assert first > 0.6 and loss.item() < 0.2 and rec >= 0.99 and share < 0.75


def test_6_histogram_threshold():
    """The pooled histogram threshold (G4: too many scores to sort) gives
    recall >= target, within one bin of the exact sorted threshold, also
    when the scores are added in several parts and some fall outside the
    histogram's range; and expert_scores equals the full forward's slice."""
    torch.manual_seed(0)
    sc = torch.randn(200_000) * 3 + 1
    sc[:50] = 100.0                              # beyond hi: clamped
    lab = torch.rand(200_000) < 0.4
    H = pieces.ScoreHist()
    for part in torch.arange(200_000).chunk(7):
        H.add(sc[part], lab[part])
    for target in (0.99, 0.999, 0.9999):
        t = H.threshold(target)
        exact = pieces.threshold_for_recall(sc, lab, target)
        rec = pieces.recall(sc, lab, t)
        print(f"  target {target}: histogram {t:.4f}, exact {exact:.4f}, "
              f"recall {rec:.5f}")
        assert rec >= target and exact - 2e-3 <= t <= exact + 1e-6, \
            (t, exact, rec)
    pred = pieces.Predictor(16, 4, 8, r=32)
    h = torch.randn(10, 16)
    with torch.no_grad():
        assert torch.allclose(pred.expert_scores(h, 2), pred(h)[:, 2],
                              atol=1e-6)


TESTS = [test_1_patch_equals_transformers, test_2_oracle_mask_bit_identical,
         test_3_drop_one_piece, test_4_bytes,
         test_5_predictor_learns_planted_pattern, test_6_histogram_threshold]

if __name__ == "__main__":
    pick = [int(a) for a in sys.argv[1:]] or range(1, len(TESTS) + 1)
    for i in pick:
        t = TESTS[i - 1]
        print(f"check {i}: {t.__name__}")
        t()
        print(f"check {i} passed")
