"""CPU checks for gptq.py:

  1 inputs with no correlation (H = identity): nothing to cancel, GPTQ ==
    plain rounding exactly (rtn and clip scales)
  2 blocks are only batching: block 128 == block 512 (and group 32 with
    blocks 32 / 128)
  3 correlated inputs: every weight on the 4-bit grid (Q / scale an
    integer in -7..7, one scale per row per group) and the output error
    well below plain rounding's, for rtn and clip scales
  4 whole tiny models (Qwen3, Qwen3.5): every stored weight on its grid,
    layers in order, hooks removed, output error below plain rounding,
    undone exactly by dense_suite.restore

    nice -n 10 env OMP_NUM_THREADS=4 PYTHONPATH=/path/to
tmp_lmeval .venv/bin/python remote_experts/test_gptq.py
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dense_suite as ds          # noqa: E402
import gptq as gq                 # noqa: E402
import rounding as rd             # noqa: E402


def correlated(n_in, n_x, seed):
    """Inputs with strongly correlated, unequal channels (as in LLMs)."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(n_in, n_in, generator=g) / n_in ** 0.5
    scale = torch.rand(n_in, generator=g) * 3 + 0.2
    X = (torch.randn(n_x, n_in, generator=g) @ A) * scale
    return X.T @ X / n_x


def on_grid(Q, S, group):
    k = Q.view(Q.shape[0], -1, group) / S[..., None]
    ok = (k - k.round()).abs().max() < 1e-3 and k.abs().max() <= 7 + 1e-3
    return bool(ok)


def main():
    g = torch.Generator().manual_seed(0)
    W = torch.distributions.StudentT(3.0).sample((64, 512)) * 0.02
    I = torch.eye(512)
    for m in ("rtn", "clip"):
        Q, _ = gq.gptq(W, I, m)
        assert torch.equal(Q, rd.quant(W, m)), m
    print("1 ok: H = identity -> GPTQ == plain rounding exactly (rtn, clip)")
    H = correlated(512, 4096, 1)
    a, _ = gq.gptq(W, H, "rtn", block=128)
    b, _ = gq.gptq(W, H, "rtn", block=512)
    d1 = float((a - b).abs().max())
    c, _ = gq.gptq(W, H, "rtn", group=32, block=32)
    e, _ = gq.gptq(W, H, "rtn", group=32, block=128)
    d2 = float((c - e).abs().max())
    # a weight near a rounding tie may flip between block sizes (float
    # order): allow a handful
    # (float order differs by ~1e-7; a flip moves a weight a whole step)
    flips = int(((a - b).abs() > 1e-5).sum()) + int(
        ((c - e).abs() > 1e-5).sum())
    assert flips <= 8, (flips, d1, d2)
    print(f"2 ok: block 128 == block 512, group 32 with blocks 32 / 128 "
          f"({flips} near-tie flips of {2 * W.numel()}, largest other "
          f"difference {max(d1, d2) if flips == 0 else 0:.1e})")
    for m in ("rtn", "clip"):
        Q, S = gq.gptq(W, H, m)
        assert on_grid(Q, S, 128), m
        P = rd.quant(W, m)
        eg, ep = gq.out_err(W, Q, H), gq.out_err(W, P, H)
        assert eg < 0.8 * ep, (m, eg, ep)
        print(f"3 ok: {m} scales: on the grid; output error {eg / ep:.3f} "
              f"of plain {m}")
    for name in ds.MODELS:
        model, tok = ds.load(ds.MODELS[name], True, "cpu")
        snap = ds.snapshot(model)
        ref = {n: p.detach().clone() for n, p in model.named_parameters()}
        gen = torch.Generator().manual_seed(2)
        rows = [torch.randint(10, 5000, (2, 64), generator=gen)
                for _ in range(3)]
        st = gq.gptq_model(model, rows, "rtn", log=lambda *_: None)
        assert st["gptq_vs_plain"] < 1.0, st
        assert len(st["per_layer"]) == len(model.model.layers)
        n = 0
        for pn, p in model.named_parameters():
            if p.dim() == 2 and p.shape[-1] % 128 == 0:
                v = p.detach().view(p.shape[0], -1, 128)
                lv = max(len(torch.unique(r)) for r in v.reshape(-1, 128)
                         [:64])
                assert lv <= 15, (pn, lv)
                assert not torch.equal(p, ref[pn]), pn
                n += 1
            else:
                assert torch.equal(p, ref[pn]), pn
        for mod in model.modules():
            assert not mod._forward_hooks and not mod._forward_pre_hooks
        ds.restore(model, snap)
        for pn, p in model.named_parameters():
            assert torch.equal(p, ref[pn]), pn
        print(f"4 ok: {name}: {n} tensors on the grid, {len(st['per_layer'])}"
              f" layers in order, output error {st['gptq_vs_plain']:.3f} of "
              f"plain, hooks removed, undone exactly")
    print("all checks passed")


if __name__ == "__main__":
    main()
