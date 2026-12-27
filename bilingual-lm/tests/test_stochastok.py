"""StochasTok: split tokens decode to EXACTLY the same text, p=0 changes
nothing, p=1 splits every splittable token, alphabet tokens never split,
and the output keeps the input's length after the crop."""
import json

import torch

from build_token_model import stochastok

meta = json.load(open("corpus4_data/tok32000_meta.json"))
ITOS = meta["itos"]
V = len(ITOS)
L_, R_ = torch.full((V,), -1), torch.full((V,), -1)
for (a, b), nid in meta["merges"]:
    L_[nid], R_[nid] = a, b


def text(ids):
    return "".join(ITOS[i] for i in ids if i >= 0)


def test_same_text_and_shapes():
    g = torch.Generator().manual_seed(0)
    full = torch.randint(0, V, (4, 200), generator=g)
    for p in (0.0, 0.1, 0.5, 1.0):
        out = stochastok(full, L_, R_, p, torch.Generator().manual_seed(1))
        assert out.shape == full.shape
        for r in range(4):
            a, b = text(full[r].tolist()), text(out[r].tolist())
            assert a.startswith(b), (p, r)        # a cropped prefix of it
            assert (out[r] >= 0).all()
    assert torch.equal(stochastok(full, L_, R_, 0.0), full)


def test_split_all_and_alphabet():
    alpha = torch.tensor([[5, 6, 7]])                   # alphabet ids
    assert torch.equal(stochastok(alpha, L_, R_, 1.0), alpha)
    t = torch.tensor([[491, 491]])                      # merged from (2, 87)
    assert stochastok(t, L_, R_, 1.0).tolist() == [[2, 87]]


if __name__ == "__main__":
    test_same_text_and_shapes(); test_split_all_and_alphabet()
    print("all stochastok tests passed")
