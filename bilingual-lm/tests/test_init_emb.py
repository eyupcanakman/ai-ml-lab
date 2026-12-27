"""Tests for --init-emb: seed a run's vocabulary matrix from a converged
checkpoint, then train normally (2026-08-30).

Two properties have to hold or the experiment measures the wrong thing.

1. The copy must NOT disturb the random stream. Model construction is what
   consumes the CPU generator, so the copy has to happen afterwards --
   otherwise the arm sees a different window sequence than the ruler at the
   same seed and the comparison is confounded by data order, exactly the
   bug that voided three arms on 2026-08-29.
2. Under --tie the head and the embedding are ONE tensor, so seeding the
   embedding must seed the head too. If a copy accidentally rebound the
   parameter instead of writing into it, the tie would break silently --
   the same failure the XLA device move produced (a 51.3M-param model
   under a 40M cap).

3. The seed's MAGNITUDE is a separate question from its direction. The
   first run of this experiment copied a converged table at native scale --
   row norm 10.74 against a fresh init's 0.4231, 25x larger -- and under
   --tie that put the head into confidently wrong territory at step 0
   (loss 5.41 vs 2.23). The arm finished at 0.4646, inside the
   early-instability band, so it measured the oversized copy rather than
   the question asked. --init-emb-scale match removes that confound.

Run directly: .venv/bin/python test_init_emb.py
"""
import torch

from build_token_model import TokenModel, emb_seed_scale, mean_row_norm


def build(seed=0):
    torch.manual_seed(seed)
    return TokenModel(64, 32, 32, 16, slots=4, blocks=2, block_heads=2,
                      dq=8, ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                      tie=True, qk_norm=True, vres=True)


def test_copy_does_not_consume_the_rng():
    """After building, an in-place copy_ must leave the generator exactly
    where it was, so the training loop draws identical windows."""
    m = build()
    torch.manual_seed(1234)
    before = torch.randint(0, 1000, (8,)).tolist()

    m2 = build()
    torch.manual_seed(1234)
    with torch.no_grad():
        m2.emb.weight.copy_(torch.ones_like(m2.emb.weight))
    after = torch.randint(0, 1000, (8,)).tolist()

    assert before == after, (before, after)
    print("ok: seeding the embedding leaves the window RNG untouched")


def test_tie_survives_the_copy():
    """copy_ writes THROUGH the tie; assignment would break it."""
    m = build()
    assert m.fc2.weight is m.emb.weight
    src = torch.full_like(m.emb.weight, 0.5)
    with torch.no_grad():
        m.emb.weight.copy_(src)
    assert m.fc2.weight is m.emb.weight, "copy_ must not rebind the parameter"
    assert torch.equal(m.fc2.weight, src), "the head must see the new values"
    print("ok: the tie survives, and the head sees the seeded table")


def test_seeded_values_actually_land():
    m = build()
    src = torch.randn_like(m.emb.weight)
    with torch.no_grad():
        m.emb.weight.copy_(src)
    assert torch.equal(m.emb.weight, src)
    print("ok: the seeded values are exactly what was copied")


def test_shape_mismatch_is_rejected_not_broadcast():
    """A wrong-vocabulary checkpoint must fail loudly. Silently broadcasting
    or truncating would train a model whose head does not match its
    tokenizer, and it would still produce a plausible-looking loss."""
    m = build()
    wrong = torch.randn(32, 32)          # half the vocabulary
    try:
        with torch.no_grad():
            m.emb.weight.copy_(wrong)
    except RuntimeError:
        print("ok: a mismatched vocabulary raises instead of silently fitting")
        return
    raise AssertionError("shape mismatch was silently accepted")


def test_match_brings_the_seed_to_the_fresh_norm():
    """The whole point of the fix: after scaling, the seeded table must have
    the same magnitude as the init it replaces, so the tied head starts from
    ordinary logits and only the DIRECTIONS are inherited."""
    m = build()
    fresh = mean_row_norm(m.emb.weight)
    src = torch.randn_like(m.emb.weight) * 25.0     # a converged-size table
    scale = emb_seed_scale(mean_row_norm(src), fresh, "match")
    with torch.no_grad():
        m.emb.weight.copy_(src * scale)
    after = mean_row_norm(m.emb.weight)
    assert abs(after - fresh) < 1e-4 * max(fresh, 1.0), (after, fresh)
    print(f"ok: match rescales {mean_row_norm(src):.4f} -> {after:.4f} "
          f"(fresh init {fresh:.4f})")


def test_match_preserves_direction():
    """Scaling is a pure magnitude change: every row must keep its cosine
    similarity to the original, or the concept structure we are trying to
    inherit is gone."""
    src = torch.randn(64, 32) * 25.0
    scaled = src * emb_seed_scale(mean_row_norm(src), 0.42, "match")
    cos = torch.nn.functional.cosine_similarity(src, scaled, dim=1)
    assert torch.allclose(cos, torch.ones_like(cos), atol=1e-5), cos.min()
    print("ok: rescaling leaves every row's direction untouched")


def test_native_is_the_identity_and_floats_pass_through():
    assert emb_seed_scale(10.74, 0.4231, "native") == 1.0
    assert emb_seed_scale(10.74, 0.4231, "0.0394") == 0.0394
    print("ok: native copies as-is, an explicit float is used verbatim")


def test_match_on_a_zero_table_fails_loudly():
    """Dividing by a zero norm would give inf and train on NaNs while still
    printing a plausible startup line."""
    try:
        emb_seed_scale(0.0, 0.4231, "match")
    except SystemExit:
        print("ok: matching against a zero-norm seed raises instead of inf")
        return
    raise AssertionError("zero-norm seed was silently accepted")


if __name__ == "__main__":
    test_copy_does_not_consume_the_rng()
    test_tie_survives_the_copy()
    test_seeded_values_actually_land()
    test_shape_mismatch_is_rejected_not_broadcast()
    test_match_brings_the_seed_to_the_fresh_norm()
    test_match_preserves_direction()
    test_native_is_the_identity_and_floats_pass_through()
    test_match_on_a_zero_table_fails_loudly()
    print("all init-emb tests passed")
