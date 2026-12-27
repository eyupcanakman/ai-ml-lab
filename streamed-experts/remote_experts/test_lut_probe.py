"""CPU checks for lut_probe.py on the tiny random Qwen3.5-MoE (3 linear +
1 full attention layer, like layers 0-3 of the real model)."""
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch                    # noqa: E402

import lut_probe as lp          # noqa: E402
import qwen_stage_a as qa       # noqa: E402


def main():
    a = types.SimpleNamespace(tiny=True)
    model, tok = qa.load(a, "cpu")
    V = model.lm_head.weight.shape[0]
    g = torch.Generator().manual_seed(1)
    rows = [torch.randint(10, 1000, (2, 48), generator=g) for _ in range(4)]
    held = torch.randint(10, 1000, (4, 48), generator=g)
    U, ids = lp.capture(model, rows, 4, "cpu")
    Uh, ids_h = lp.capture(model, [held[:2], held[2:]], 4, "cpu")
    assert all(U[i].shape == (ids.numel(), 64) for i in range(4))

    # 1. layer 0 reads norm(embedding[id]): the token table is exact
    m0 = lp.Method("tok").fit(U[0], ids, V, g, 1)
    v, _, exact = m0.apply(Uh[0], ids_h)
    d0 = float((v - Uh[0].float()).abs().max())
    assert d0 < 1e-2, d0                   # bf16 capture
    # ... and later layers are not (u depends on earlier tokens)
    m1 = lp.Method("tok").fit(U[1], ids, V, g, 1)
    v1, _, _ = m1.apply(Uh[1], ids_h)
    d1 = float((v1 - Uh[1].float()).abs().max())
    assert d1 > 10 * d0, (d0, d1)
    print(f"1 ok: token table exact at layer 0 (max diff {d0:.1e}), not at "
          f"layer 1 ({d1:.2f})")

    # 2. as many centers as points: k-means and chunked centers reproduce
    # the points
    X = torch.randn(40, 64, generator=g)
    C = lp.kmeans(X, 40, 3, torch.Generator().manual_seed(0))
    e = float((C[lp.assign(X, C)] - X).abs().max())
    cents = lp.pq_fit(X, 40, 3, torch.Generator().manual_seed(0))
    xq, codes = lp.pq_apply(X, cents)
    e2 = float((xq - X).abs().max())
    assert e < 1e-5 and e2 < 1e-5, (e, e2)
    assert codes.shape == (40, 8)
    print(f"2 ok: k-means / chunked centers exact with one center per point "
          f"({e:.1e}, {e2:.1e})")

    # 3. end effect: an identity stand-in gives KL 0 and top-1 1; the exact
    # layer-0 token table gives ~0
    ident = types.SimpleNamespace(apply=lambda u, ids: (u.float(), None, 0))
    kl, ag = lp.held_kl(model, held, "cpu", [0, 3], {0: ident, 3: ident}, 2)
    assert kl < 1e-9 and ag == 1.0, (kl, ag)
    kl0, ag0 = lp.held_kl(model, held, "cpu", [0], {0: m0}, 2)
    kl1, _ = lp.held_kl(model, held, "cpu", [1], {1: m1}, 2)
    assert abs(kl0) < 1e-7 and kl1 > 1e-7 and kl1 > 10 * abs(kl0), (kl0,
                                                                   kl1)
    print(f"3 ok: identity -> KL {kl:.1e}, top-1 {ag:.3f}; layer-0 token "
          f"table KL {kl0:.1e} vs layer-1 {kl1:.1e}")

    # 4. the whole script on the tiny model
    with tempfile.TemporaryDirectory() as d:
        out = f"{d}/lut.pt"
        r = subprocess.run([sys.executable, f"{HERE}/lut_probe.py", "--tiny",
                            "--fit-rows", "16", "--seq", "64", "--held-t",
                            "64", "--vq", "16,64", "--pq", "4,16",
                            "--iters", "3", "--batch", "2", "--out", out],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        assert "done: lut probe" in r.stdout
        res = torch.load(out, weights_only=False)
        assert len(res["end"]) == 5 * 5, list(res["end"])
        l0 = res["layers"][0]
        assert l0["tok"]["rel_err"] < 1e-2, l0["tok"]
        print("4 ok: tiny run, " + "; ".join(
            f"layer {li} vq64 err {res['layers'][li]['vq64']['rel_err']:.3f}"
            for li in range(4)))
    print("all checks passed")


if __name__ == "__main__":
    main()
