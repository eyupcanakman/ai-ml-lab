"""--stochastok-input: the map splits exactly what stochastok() splits, every
slot points back to its original token, targets are original tokens (none
at non-final pieces), p=0 reduces to the plain shifted targets, and the
split-input eval equals plain val/char when nothing splits."""
import json

import torch

import build_token_model as btm
from build_token_model import split_input_targets, stochastok, stochastok_map

meta = json.load(open("corpus4_data/tok32000_meta.json"))
V = len(meta["itos"])
L_, R_ = torch.full((V,), -1), torch.full((V,), -1)
for (a, b), nid in meta["merges"]:
    L_[nid], R_[nid] = a, b


def test_map_matches_stochastok_and_points_back():
    full = torch.randint(0, V, (4, 300), generator=torch.Generator().manual_seed(0))
    for p in (0.0, 0.1, 0.5, 1.0):
        pieces, src, last = stochastok_map(full, L_, R_, p,
                                           torch.Generator().manual_seed(1))
        ref = stochastok(full, L_, R_, p, torch.Generator().manual_seed(1))
        assert torch.equal(pieces, ref), p
        for r in range(4):
            for s in range(300):
                o = full[r, src[r, s]].item()
                pc = pieces[r, s].item()
                if pc == o:                      # unsplit: one slot, last
                    assert last[r, s]
                elif last[r, s]:                 # second piece
                    assert pc == R_[o] and pieces[r, s - 1] == L_[o]
                else:                            # first piece
                    assert pc == L_[o]
        # src never decreases and advances by at most one per slot
        d = src[:, 1:] - src[:, :-1]
        assert ((d == 0) | (d == 1)).all()


def test_targets():
    T, K = 100, 3
    full = torch.randint(0, V, (2, 2 * T + 1),
                         generator=torch.Generator().manual_seed(2))
    x, tg, lab = split_input_targets(full, L_, R_, 0.0,
                                     torch.Generator().manual_seed(3), T, K)
    assert torch.equal(x, full[:, :T])
    for j in range(K + 1):
        assert torch.equal(tg[j], full[:, j + 1:j + 1 + T])
        assert torch.equal(lab[j], tg[j])
    x, tg, lab = split_input_targets(full, L_, R_, 0.5,
                                     torch.Generator().manual_seed(3), T, K)
    pieces, src, last = stochastok_map(full, L_, R_, 0.5,
                                       torch.Generator().manual_seed(3))
    assert (~last[:, :T]).any()                  # something did split
    for j in range(K + 1):
        want = full.gather(1, src[:, :T] + 1 + j)
        assert torch.equal(tg[j], want)          # feeds: real ids everywhere
        assert (lab[j][~last[:, :T]] == -100).all()
        assert torch.equal(lab[j][last[:, :T]], want[last[:, :T]])


def test_eval_equals_plain_at_p0():
    torch.manual_seed(0)
    m = btm.TokenModel(V, 32, 32, 64, slots=2, blocks=2, block_heads=4, dq=8,
                       ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                       tie=True, qk_norm=True, vres=True, final_norm=True)
    ids = torch.randint(0, V, (700,), generator=torch.Generator().manual_seed(4))
    lens = torch.randint(1, 6, (V,), generator=torch.Generator().manual_seed(5))
    plain, _ = btm.evaluate(m, ids, lens, "cpu", 128)
    si = btm.evaluate_split_input(m, ids, lens, "cpu", 128, L_, R_, 0.0)
    assert abs(plain - si) < 1e-4, (plain, si)


if __name__ == "__main__":
    test_map_matches_stochastok_and_points_back()
    test_targets()
    test_eval_equals_plain_at_p0()
    print("all stochastok-input tests passed")
