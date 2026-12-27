"""ruler10() must be exactly the equal-weight mean of evaluate() per domain,
and the saved card must be the first 200k chars of each val card."""
import numpy as np
import torch

from build_token_model import TokenModel, evaluate, ruler10


def test_ruler10_is_mean_of_domains():
    torch.manual_seed(0)
    V, T = 50, 96
    model = TokenModel(V, 16, 16, T, slots=2, blocks=1, block_heads=2, dq=8)
    lens_t = torch.randint(1, 5, (V,))
    doms = {d: torch.randint(0, V, (n,), dtype=torch.int16)
            for d, n in (("a", 400), ("b", 700), ("c", 1200))}
    m, per = ruler10(model, doms, lens_t, "cpu", T)
    want = {d: evaluate(model, ids, lens_t, "cpu", T)[0] for d, ids in doms.items()}
    assert per == want
    assert abs(m - sum(want.values()) / 3) < 1e-12


def test_card_matches_val_prefix():
    import json
    from build_tokenizer import ids_to_text
    z = np.load("corpus3_data/ruler10.npz")
    assert sorted(z.files) == sorted(["stories", "books", "code", "dialogue",
                                      "math", "news", "qa", "turkish", "web",
                                      "wiki"])
    itos = json.load(open("corpus3_data/tok32000_meta.json"))["itos"]
    base = json.load(open("corpus3_data/char_meta.json"))["itos"]
    text = "".join(itos[i] for i in z["turkish"])
    assert text == ids_to_text(np.load("corpus3_data/turkish_val.npy")[:200_000], base)


if __name__ == "__main__":
    test_ruler10_is_mean_of_domains()
    test_card_matches_val_prefix()
    print("all ruler10 tests passed")
