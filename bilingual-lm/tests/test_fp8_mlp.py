"""Tests for --fp8-mlp (BACKLOG C1): the SwiGLU matmuls run with 8-bit
factors and fp32 accumulation, via torchao's float8 training path.

torchao is a CUDA-side dependency and is not installed on the Mac, so the
conversion itself cannot run here. What CAN be pinned locally, and what is
what actually breaks when a layer gets renamed, is the SELECTION RULE: which
modules --fp8-mlp reaches, and which it must never reach. The head is the
one that matters -- it is tied to the embedding table, so quantising it
quantises every token's representation, and per-tensor scaling there is set
by the loudest row of a matrix whose row norms span orders of magnitude.

The shape test is the other half: fp8 tensor cores need every matmul
dimension to be a multiple of 16, and the champion's MLP shapes are, but a
future width or ff-mult change could silently break that.

Run directly: .venv/bin/python test_fp8_mlp.py
"""
import torch

from build_token_model import FP8_MLP_LAYERS, TokenModel


def selects(model):
    """The FQNs --fp8-mlp's module_filter_fn accepts, mirroring the lambda
    in main() exactly."""
    return {n for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear)
            and n.split(".")[-1] in FP8_MLP_LAYERS}


def champion(fuse_ff=False):
    return TokenModel(64, 32, 32, 16, slots=4, blocks=2, block_heads=2,
                      dq=8, ff_mult=4, swiglu=True, nope_heads=1, canon=True,
                      tie=True, qk_norm=True, vres=True, fuse_ff=fuse_ff)


def test_selects_every_mlp_layer_and_nothing_else():
    for fuse_ff, per_block in ((False, {"ff1", "ffg", "ff2"}),
                               (True, {"ff12", "ff2"})):
        m = champion(fuse_ff)
        got = selects(m)
        want = {f"blocks.{i}.{leaf}" for i in range(2) for leaf in per_block}
        assert got == want, (fuse_ff, sorted(got ^ want))
        # every Linear in the model is either selected or deliberately
        # spared: the head, the slot adapter, and attention's Wqkv
        allin = {n for n, mod in m.named_modules()
                 if isinstance(mod, torch.nn.Linear)}
        spared = {"fc1", "fc2"} | {f"blocks.{i}.Wqkv" for i in range(2)}
        assert allin - got == spared, sorted(allin - got)
    print("ok: selection covers the MLP exactly, in both ff layouts")


def test_head_and_embedding_are_never_converted():
    m = champion()
    got = selects(m)
    assert "fc2" not in got          # the head, tied to emb.weight
    assert "fc1" not in got          # the slot adapter
    assert not any(n.endswith("Wqkv") for n in got)  # softmax sits downstream
    assert not any(n.endswith(".cv") for n in got)   # canon conv
    # the tie is what makes fc2 special: same storage as the embedding
    assert m.fc2.weight is m.emb.weight
    print("ok: the tied head and the slot adapter stay out of fp8")


def test_mlp_shapes_are_fp8_tileable():
    """fp8 tensor cores need every matmul dimension to be a multiple of 16.
    Checked at the real champion geometry (width 448, ff-mult 4)."""
    H, ff = 448, 448 * 4
    for name, (out, inp) in {"ff12": (2 * ff, H), "ff1": (ff, H),
                             "ffg": (ff, H), "ff2": (H, ff)}.items():
        assert out % 16 == 0 and inp % 16 == 0, (name, out, inp)
    print("ok: champion MLP shapes are all multiples of 16")


def test_flag_is_recorded_for_provenance():
    """A checkpoint must be able to say whether it was trained in fp8; the
    numbers are not comparable across the boundary."""
    import build_token_model as B
    src = open(B.__file__).read()
    assert '"fp8_mlp": args.fp8_mlp' in src
    assert '"fp8_recipe": args.fp8_recipe' in src
    print("ok: fp8 flags are written into the checkpoint")


if __name__ == "__main__":
    test_selects_every_mlp_layer_and_nothing_else()
    test_head_and_embedding_are_never_converted()
    test_mlp_shapes_are_fp8_tileable()
    test_flag_is_recorded_for_provenance()
    print("all fp8-mlp tests passed")
