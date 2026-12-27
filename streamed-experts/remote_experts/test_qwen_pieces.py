"""CPU checks for qwen_pieces.py on a tiny random Qwen3.5-MoE (4 layers,
8 experts of width 32, top-4; pieces of width 8, student top-8 pieces).

  1 split: teacher mode after the split == the released forward
  2 step 0: the student (piece router = parent rows, factor 4) == top-2
  3 split groups: every expert's units form 4 groups of exactly 8, a
    permutation; k-means similarity >= index order
  4 4-bit: fake_quant == a per-row reference; round + restore from the
    disk copy gives the bf16/fp32 weights back exactly
  5 training: with gradient checkpointing (recompute path), router,
    factor and attention get gradients from KL, contribution and
    mutual-information terms; 30 updates on one fixed batch lower the loss
  6 end to end: main() with evals at 0 / 50% / 100%, stopped after an
    update (.part saved), resumed, finished; the output holds the evals,
    the routing log and the trained weights

    nice -n 10 env OMP_NUM_THREADS=4 .venv/bin/python \\
        remote_experts/test_qwen_pieces.py
"""
import os
import subprocess
import sys
import tempfile
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen_pieces as qp          # noqa: E402
import qwen_stage_a as qa         # noqa: E402

S = qp.S


def tiny():
    torch.manual_seed(0)
    m, tok = qa.load(types.SimpleNamespace(tiny=True), "cpu")
    m.config.use_cache = False
    # random init leaves the router at zero: give it real scores
    with torch.no_grad():
        for b in qp.moe_blocks(m):
            b.gate.weight.normal_(0, 0.5)
            b.experts.gate_up_proj.normal_(0, 0.2)
            b.experts.down_proj.normal_(0, 0.2)
    return m


def batch(T=64, B=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(10, 1000, (B, T), generator=g)


def logits(m, x):
    with torch.no_grad():
        return m(input_ids=x).logits.float()


def setup():
    m = tiny()
    x = batch()
    ref = logits(m, x)
    rows = [batch(seed=s) for s in range(2, 6)]
    perm, sim = qp.cluster(m, rows)
    qp.install(m, perm)
    return m, x, ref, perm, sim


def check_split_and_step0(m, x, ref):
    S.mode = "teacher"
    t8 = logits(m, x)
    d = float((t8 - ref).abs().max())
    assert d < 1e-4, f"split changed the model: {d}"
    k8 = S.k_teacher
    S.k_teacher = qp.PARENTS
    t2 = logits(m, x)
    S.k_teacher = k8
    S.mode = "student"
    s0 = logits(m, x)
    d0 = float((s0 - t2).abs().max())
    assert d0 < 1e-4, f"step-0 student != top-2: {d0}"
    assert float((t8 - t2).abs().max()) > 1e-2, "top-2 == top-8: weak test"
    print(f"1-2 ok: split max diff {d:.2e}, step-0 vs top-2 {d0:.2e}")


def check_buckets():
    """Size-class buckets on skewed picks == a per-pick loop."""
    g = torch.Generator().manual_seed(3)
    n, H, D, k, N = 64, 16, 24, 4, 300
    W = torch.randn(n, D, H, generator=g)
    x = torch.randn(N, H, generator=g)
    # skewed: a few groups take most picks, many groups none
    pool = torch.tensor([0] * 400 + [5] * 200 + [9] * 60 + list(range(20, 60)))
    ids = pool[torch.randint(0, pool.numel(), (N * k,), generator=g)]
    groups, order, buckets = qp.bucket_plan(ids, n)
    Wa = W[groups]
    ys = []
    for a_, b_, cap, p0, p1, slot in buckets:
        X = qp.bucket_rows(x, order[p0:p1] // k, slot, b_ - a_, cap)
        ys.append(torch.bmm(X, Wa[a_:b_].transpose(1, 2)).reshape(-1, D)[slot])
    Y = torch.cat(ys)[torch.argsort(order)]
    ref = torch.stack([W[ids[i]] @ x[i // k] for i in range(N * k)])
    d = float((Y - ref).abs().max())
    caps = [cap for _, _, cap, *_ in buckets]
    assert d < 1e-4, d
    print(f"buckets ok: {len(buckets)} size classes {caps}, max diff {d:.1e}")


def check_groups(perm, sim):
    L, E, I = perm.shape
    for l in range(L):
        for e in range(E):
            assert sorted(perm[l, e].tolist()) == list(range(I))
    print(f"3 ok: {L}x{E} permutations; within-piece similarity "
          f"{sim['within']:.4f} vs index order {sim['within_index_order']:.4f}")
    assert sim["within"] >= sim["within_index_order"] - 1e-6


def check_quant(m, d):
    w = torch.randn(5, 16, 64)
    ref = torch.empty_like(w)
    for i in range(5):
        for r in range(16):
            for c0 in range(0, 64, 64):
                v = w[i, r, c0:c0 + 64]
                s = v.abs().max() / 7
                ref[i, r, c0:c0 + 64] = torch.clamp(torch.round(v / s),
                                                    -7, 7) * s
    assert torch.equal(qp.fake_quant(w), ref)
    assert torch.equal(qp.fq_layer(w, chunk=2), ref)
    ids = torch.tensor([4, 0, 3])
    assert torch.equal(qp.fq_layer(w, chunk=2, ids=ids), ref[ids])
    qp.save_experts(m, d)
    before = [(b.experts.gu.data.clone(), b.experts.dn.data.clone())
              for b in qp.moe_blocks(m)]
    qp.round_experts(m)
    b0 = qp.moe_blocks(m)[0].experts
    vals = b0.dn.data[0, 0, 0]
    assert not torch.equal(b0.gu.data, before[0][0])
    qp.restore_experts(m, d)
    for b, (g, dn) in zip(qp.moe_blocks(m), before):
        assert torch.equal(b.experts.gu.data, g)
        assert torch.equal(b.experts.dn.data, dn)
    print(f"4 ok: rounding == reference, round + restore exact "
          f"(e.g. {len(set(vals.tolist()))} levels in a rounded row of "
          f"{vals.numel()})")


def check_training(m, x_ref):
    params = qp.trainable(m)
    for p in m.parameters():
        p.requires_grad_(False)
    for _, p, _ in params:
        p.requires_grad_(True)
    m.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    swap = qp.Swap(params)
    opt = qp.Adam(params)
    x = batch(T=64, B=2, seed=9)
    docs = torch.tensor([[0] * 20 + [1] * 44, [2] * 64])
    kl, ce, mi = qp.train_step(m, swap, x, docs, 1, 0.01)
    g = {n: (p.grad.abs().sum().item() if p.grad is not None else 0.0)
         for n, p, _ in params}
    for key in ("0.router", "0.scale", "3.router"):
        assert g[key] > 0, f"no gradient on {key}"
    assert any(v > 0 for n, v in g.items() if ".attn." in n)
    for _, p, _ in params:
        p.grad = None
    # the mutual-information term alone reaches the router
    S.docs = docs.reshape(-1)
    first = None
    for u in range(30):
        kl, ce, mi = qp.train_step(m, swap, x, docs, 1, 0.01)
        tot = kl + qp.ALPHA * ce - 0.01 * mi
        first = tot if first is None else first
        qp.LR.update(base=1e-3, router=1e-2, scale=1e-2)
        opt.step(1.0)
    print(f"5 ok: gradients reach router / factor / attention; fixed-batch "
          f"loss {first:.4f} -> {tot:.4f} (kl {kl:.4f} ce {ce:.3f} "
          f"mi {mi:.3f})")
    assert tot < first
    # the teacher is still the released model after training + swaps
    m.eval()
    swap()
    S.mode = "teacher"
    t = logits(m, x_ref)
    swap()
    S.mode = "student"
    return t


def check_end_to_end(d):
    out = f"{d}/run.pt"
    cmd = [sys.executable, f"{HERE}/qwen_pieces.py", "--tiny", "--seq", "64",
           "--rows", "2", "--accum", "2", "--tokens", str(64 * 2 * 2 * 10),
           "--calib-rows", "8", "--held-t", "64",
           "--experts-dir", f"{d}/ex", "--out", out]
    r = subprocess.run(cmd + ["--stop-after", "7"], capture_output=True,
                       text=True)
    assert r.returncode == 3, r.stdout[-2000:] + r.stderr[-3000:]
    assert os.path.exists(out + ".part")
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert "resume 1: " in r.stdout and "done: qwen pieces" in r.stdout
    res = torch.load(out, weights_only=False)
    ev = res["evals"]
    assert sorted(ev, key=int) == ["0", "5", "10"], list(ev)
    lg = ev["10"]["log"]
    assert lg["picks"].shape == (8, 64, 4, 8), lg["picks"].shape
    assert lg["guess"].shape == (8, 64, 3, 8)
    assert res["checks"]["split_max_diff"] < 1e-4
    assert res["checks"]["step0_vs_top2_max_diff"] < 1e-4
    w0 = res["train_weights"]["0.router"]
    assert w0.shape == (32, 64)
    lines = [l for l in r.stdout.splitlines() if "eval update" in l]
    print("6 ok: stopped at update 7, resumed, finished; evals at 0/5/10")
    for l in lines:
        print("   ", l[:300])


def main():
    check_buckets()
    m, x, ref, perm, sim = setup()
    check_split_and_step0(m, x, ref)
    check_groups(perm, sim)
    with tempfile.TemporaryDirectory() as d:
        check_quant(m, d)
        t = check_training(m, x)
        dt = float((t - ref).abs().max())
        print(f"   teacher (swapped in) after training == released: max "
              f"diff {dt:.2e}")
        assert dt < 1e-4
        check_end_to_end(d)
    print("all checks passed")


if __name__ == "__main__":
    main()
