"""CPU checks for qwen_ws.py on a tiny random Qwen3.5-MoE (4 layers, 8
experts of width 32 -> 16 pieces of width 2, 2 new experts).

  1 split: teacher mode after the 16-piece regroup == the released forward
  2 pieces: the bucketed piece compute == a plain per-token loop (old pieces
    and new pieces rounded straight through)
  3 working set: every used piece is in the token's set; a set holds W
    pieces in the prompt and grows by at most `grow` per window; outputs
    before position p do not change when only tokens after p change
  4 heads: a restricted document keeps exactly half of the units for all
    its tokens; changing a dropped unit's weights changes nothing
  5 generation: prefill + one token at a time picks the same pieces and
    writes the same tokens as one full pass with the same prompt length
  6 gradients: with gradient checkpointing == without; router tables,
    head scorer, head tables and new experts get gradients
  7 end to end: main() from a tiny QWEN_PIECES result, stopped after an
    update, resumed, finished; evals at start / middle / end for every
    config, with bytes per document

    nice -n 10 env OMP_NUM_THREADS=4 .venv/bin/python \\
        remote_experts/test_qwen_ws.py
"""
import os
import random
import subprocess
import sys
import tempfile
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen_pieces as qp          # noqa: E402
import qwen_stage_a as qa         # noqa: E402
import qwen_ws as ws              # noqa: E402

R = ws.R


def tiny():
    m, tok = qa.load(types.SimpleNamespace(tiny=True), "cpu")
    return m, tok


def setup():
    ws.NEW = 2
    ws.PIECE_W = 4              # head pieces of the tiny model (main: --tiny)
    torch.manual_seed(0)
    m, tok = tiny()
    g = torch.Generator().manual_seed(3)
    rows = [torch.randint(10, 1000, (2, 64), generator=g) for _ in range(4)]
    x = torch.randint(10, 1000, (2, 64), generator=g)
    with torch.no_grad():
        ref = m(input_ids=x).logits
    G, cnt = ws.activation_stats(m, rows)
    imp = qa.importance(m, rows)
    perm4 = qp.cluster(m, rows)[0]
    perm16 = torch.stack([ws.fine_perm(G[i], perm4[i]) for i in range(4)])
    src = torch.stack([c.topk(ws.NEW).indices for c in cnt])
    ws.install(m, perm16, None, src, imp)
    for p in m.parameters():
        p.requires_grad_(False)
    return m, tok, x, ref, perm16


def check_split(m, x, ref):
    qp.S.mode = "teacher"
    R.tok = None
    with torch.no_grad():
        t = m(input_ids=x).logits
    qp.S.mode = "student"
    d = float((t - ref).abs().max())
    assert d < 1e-4, d
    print(f"1 ok: 16-piece teacher == released, max diff {d:.2e}")


def check_pieces(m):
    b = ws.blocks(m)[1]
    torch.manual_seed(1)
    with torch.no_grad():
        b.new_dn.normal_(0, 0.05)
    N, H = 6, 64
    x = torch.randn(N, H)
    n = (b.E + b.En) * ws.FINE
    ids = torch.randint(0, n, (N, 16))
    ids[:, 0] = n - 1                       # a new piece in every row
    wts = torch.rand(N, 16)
    R.fq, R.bits = False, 4
    with torch.no_grad():
        y = ws.pieces_out(b, x, ids, wts)
        ngu, ndn = ws.new_pieces(b)
        ex = b.experts
        _, F_, _, w, _ = ex.gu.shape
        GU = torch.cat([ex.gu.view(-1, 2 * w, H), ngu])
        DN = torch.cat([ex.dn.view(-1, H, w), ndn])
        ref = torch.zeros(N, H)
        for i in range(N):
            for k in range(16):
                h = GU[ids[i, k]] @ x[i]
                h = torch.nn.functional.silu(h[:w]) * h[w:]
                ref[i] += wts[i, k] * (DN[ids[i, k]] @ h)
        b.new_dn.zero_()
    d = float((y - ref).abs().max())
    assert d < 1e-4, d
    print(f"2 ok: bucketed pieces == per-token loop (max diff {d:.2e})")


def restricted_tok(B, T, docs, plen, W=16, grow=4, win=16, heads=0.5):
    pos = torch.cat([torch.arange(T) - torch.tensor(
        [list(r).index(v) for v in r]) for r in docs.tolist()])
    uid = torch.unique(docs + torch.arange(B)[:, None] * 100,
                       return_inverse=True)[1].reshape(-1)
    return {"docs": uid, "pos": pos, "plen": torch.full((B * T,), plen),
            "restricted": torch.ones(B * T, dtype=torch.bool),
            "loss": pos >= plen, "W": W, "grow": grow, "win": win,
            "heads": heads}


def run_restricted(m, x, tk):
    seen = {}
    orig = ws.build_allowed

    def spy(joint, tk_):
        a = orig(joint, tk_)
        seen[R.cur_layer] = a
        return a
    ws.build_allowed = spy
    R.record = {b.idx: [] for b in ws.blocks(m)}
    R.tok = dict(tk)
    R.head_term, R.gate = {}, {}
    gates = {}
    try:
        with torch.no_grad():
            out = m(input_ids=x).logits
        gates = {k: v.clone() for k, v in R.gate.items()}
    finally:
        ws.build_allowed = orig
        rec = R.record
        R.record = R.tok = None
    return out, seen, {k: torch.cat(v) for k, v in rec.items()}, gates


def check_working_set(m, x):
    B, T = x.shape
    docs = torch.zeros(B, T, dtype=torch.long)
    docs[1, 30:] = 1
    tk = restricted_tok(B, T, docs, plen=16)
    out, allowed, picks, _ = run_restricted(m, x, tk)
    for li, a in allowed.items():
        p = picks[li]
        used = p >= 0
        assert bool(a.gather(1, p.clamp_min(0).long())[used].all()), li
        # set sizes: W in the prompt, + at most grow per window after it
        pos, plen = tk["pos"], tk["plen"]
        k = torch.where(pos < plen, 0, (pos - plen) // 16)
        size = a.sum(1)
        assert bool((size <= 16 + 4 * k).all()), (li, size.max())
        assert bool((size[pos < plen] == 16).all())
    x2 = x.clone()
    x2[0, 40:] = torch.randint(10, 1000, (T - 40,))
    out2, _, _, _ = run_restricted(m, x2, tk)
    d = float((out[0, :40] - out2[0, :40]).abs().max())
    assert d < 1e-5, d
    print(f"3 ok: used pieces inside the sets, set sizes W + grow per "
          f"window, outputs before the change identical (diff {d:.1e})")
    return tk


def check_heads(m, x, tk):
    out, _, _, gates = run_restricted(m, x, tk)
    full = 3                                   # the full-attention layer
    attn = m.model.layers[full].self_attn
    n = attn.h_n
    g = gates[full]                            # (N, pieces), unit-major
    g = (g.view(g.shape[0], n, -1) > 0)        # (N, units, pieces)
    docs = tk["docs"]
    for d in docs.unique():
        on = g[docs == d]
        assert bool((on == on[0]).all()), "a piece changes inside a document"
        # unit mode: whole units (all pieces of a unit or none)
        assert bool((on[0].all(-1) == on[0].any(-1)).all()), on[0]
        assert int(on[0].any(-1).sum()) == 2, on[0]
    off = (~g[docs == docs[0]][0].any(-1)).nonzero().squeeze(1)
    hd = attn.head_dim
    with torch.no_grad():
        keep = attn.q_proj.weight.data.clone()
        for h in off.tolist():
            attn.q_proj.weight.data[h * 2 * hd:(h + 1) * 2 * hd] += 1.0
        out2, _, _, _ = run_restricted(m, x, tk)
        attn.q_proj.weight.data.copy_(keep)
    row0 = docs.view(2, -1)[0] == docs[0]
    d = float((out[0, row0] - out2[0, row0]).abs().max())
    assert d < 1e-5, d
    print(f"4 ok: 2 of 4 units kept per document; changing dropped units "
          f"changes nothing (diff {d:.1e})")


def check_generation(m, x):
    m.config.use_cache = True
    P, new = 20, 30
    prompt = x[:1, :P]
    R.record = {b.idx: [] for b in ws.blocks(m)}
    with ws.Config("target", "gen", tiny=True), torch.no_grad():
        out = m.generate(prompt, max_new_tokens=new, do_sample=False,
                         pad_token_id=0)
    gen = {k: torch.cat(v) for k, v in R.record.items()}
    R.record = {b.idx: [] for b in ws.blocks(m)}
    with ws.Config("target", "held", tiny=True, lp=P), torch.no_grad():
        logits = m(input_ids=out).logits
    full = {k: torch.cat(v) for k, v in R.record.items()}
    R.record = None
    n = P + new - 1
    for li in gen:
        assert torch.equal(gen[li][:n], full[li][:n]), li
    toks = logits[0, P - 1:P + new - 1].argmax(-1)
    assert torch.equal(toks, out[0, P:]), (toks, out[0, P:])
    # unrestricted generation runs batched (2026-10-19 bench: free GSM8K
    # failed on the one-row assertion)
    with ws.Config("free", "gen", tiny=True), torch.no_grad():
        outb = m.generate(x[:2, :P], max_new_tokens=8, do_sample=False,
                          pad_token_id=0)
    with ws.Config("free", "held", tiny=True, lp=P), torch.no_grad():
        lb = m(input_ids=outb).logits
    assert torch.equal(lb[:, P - 1:-1].argmax(-1), outb[:, P:])
    m.config.use_cache = False
    print(f"5 ok: generation (prefill {P} + {new} steps, sets growing every "
          f"16 tokens) == one full pass: same pieces, same tokens; "
          f"unrestricted batch of 2 too")


def check_gradients(m, x):
    params = ws.trainable(m)
    for _, p, _ in params:
        p.requires_grad_(True)
    swap = qp.Swap([(n, p, k) for n, p, k in params if k == "base"
                    and ".attn.h_score" not in n])
    docs = torch.zeros_like(x)
    docs[1, 30:] = 1
    with torch.no_grad():
        for b in ws.blocks(m):
            b.r1_bias[b.E:] = 0.0            # new experts tie their sources
            b.HT.normal_(0, 0.01)
            b.T.normal_(0, 0.01)
            # (at the true start down is 0, so gate/up get no gradient
            # until the first update moves down)
            b.new_dn.normal_(0, 0.01)

    def grads(ckpt):
        if ckpt:
            m.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            m.gradient_checkpointing_disable()
        for _, p, _ in params:
            p.grad = None
        ws.train_step(m, swap, x, docs, 1, 0.02, random.Random(5))
        return {n: p.grad.clone() if p.grad is not None else None
                for n, p, _ in params}
    old_target, old_plens = dict(ws.TARGET), ws.PLENS
    # 64-token rows: a 16-token prompt leaves tokens with a loss; sets of
    # 64 of the 160 pieces span several parents (a set inside one new
    # expert, whose output starts at 0, would give the router nothing)
    ws.TARGET.update(W=64, grow=8, win=16)
    ws.PLENS = (16,)
    try:
        a, b = grads(True), grads(False)
    finally:
        ws.TARGET.update(old_target)
        ws.PLENS = old_plens
    def compare(a, b):
        w = 0.0
        for n in a:
            if a[n] is None or b[n] is None:
                assert a[n] is None and b[n] is None, n
                continue
            sc = float(b[n].abs().max()) + 1e-12
            w = max(w, float((a[n] - b[n]).abs().max()) / sc)
        return w
    worst = compare(a, b)
    assert worst < 1e-3, worst
    # choices that differ on every call (as near-tie sums can on the GPU):
    # the recompute must replay the first forward's sets and kept heads,
    # so the checkpointed gradients still equal the plain ones
    orig_ba, orig_hk = ws.build_allowed, ws.head_keep
    draws = random.Random(0)

    def noise(t, scale):
        g = torch.Generator().manual_seed(draws.randrange(1 << 30))
        return t + torch.rand(t.shape, generator=g) * scale

    ws.build_allowed = lambda j, tk: orig_ba(noise(j, float(j.max())), tk)
    ws.head_keep = lambda m_, s, sp: orig_hk(m_, noise(s, 10.0),
                                             noise(sp, 10.0))
    ws.TARGET.update(W=64, grow=8, win=16)
    ws.PLENS = (16,)
    try:
        draws.seed(0)
        a2 = grads(True)
        draws.seed(0)
        b2 = grads(False)
    finally:
        ws.build_allowed, ws.head_keep = orig_ba, orig_hk
        ws.TARGET.update(old_target)
        ws.PLENS = old_plens
    worst2 = compare(a2, b2)
    assert worst2 < 1e-3, worst2
    for key in ("0.T", "0.HT", "0.proj", "0.coarse", "0.r1", "1.new_dn",
                "1.new_gu", "3.attn.h_score.weight", "0.scale"):
        assert b[key] is not None and float(b[key].abs().max()) > 0, key
    for _, p, _ in params:
        p.requires_grad_(False)
        p.grad = None
    m.gradient_checkpointing_disable()
    print(f"6 ok: gradients with checkpointing == without (worst relative "
          f"diff {worst:.1e}); tables, head scorer, new experts reached; "
          f"with choices that change on every call too ({worst2:.1e}, "
          f"recompute replays the first forward)")


def check_eval_teacher(m, x, d):
    """Evals: the teacher reads the released experts in every config, and
    the student's held-out pass rounds at the config's bits (2026-10-20
    run: experts rounded in place for the benchmarks were also the
    teacher's, and 2-bit "beat" 4-bit on held-out KL)."""
    qp.save_experts(m, d)
    ref = [(b.experts.gu.data.clone(), b.experts.dn.data.clone())
           for b in ws.blocks(m)]
    seen = []
    orig = qp.teacher_moe

    def watched(blk, h):
        g, dn = ref[blk.idx]
        seen.append(max(float((blk.experts.gu.data - g).abs().max()),
                        float((blk.experts.dn.data - dn).abs().max())))
        return orig(blk, h)
    rounded = []
    orig_fq = ws.fq_rows

    def fq_watched(W, ids):
        rounded.append(ws.R.bits)
        return orig_fq(W, ids)
    params = ws.trainable(m)
    swap = qp.Swap([(n, p, k) for n, p, k in params if k == "base"
                    and ".attn.h_score" not in n])
    a = types.SimpleNamespace(tiny=True, experts_dir=d, batch=1)
    qp.teacher_moe, ws.fq_rows = watched, fq_watched
    try:
        res = ws.evaluate_at(m, None, swap, x, a, "cpu", "t",
                             [("target", []), ("bits2", [])], None, None)
    finally:
        qp.teacher_moe, ws.fq_rows = orig, orig_fq
    assert seen and max(seen) == 0.0, (len(seen), max(seen or [0]))
    assert set(rounded) == {4, 2}, set(rounded)
    after = max(float((b.experts.gu.data - g).abs().max())
                for b, (g, _) in zip(ws.blocks(m), ref))
    assert after == 0.0 and ws.R.bits == 4 and not ws.R.fq, after
    kl = {c: r["held_kl"] for c, r in res["configs"].items()}
    assert kl["bits2"] > kl["target"], kl
    print(f"6b ok: eval teacher reads the released experts ({len(seen)} "
          f"teacher layer passes, max diff 0); student rounds at 4 / 2 "
          f"bits; held KL target {kl['target']:.4f} < 2-bit "
          f"{kl['bits2']:.4f}")


def check_end_to_end(d):
    pieces = f"{d}/pieces.pt"
    r = subprocess.run([sys.executable, f"{HERE}/qwen_pieces.py", "--tiny",
                        "--seq", "64", "--rows", "2", "--accum", "1",
                        "--tokens", str(64 * 2 * 3), "--calib-rows", "8",
                        "--held-t", "64", "--no-tasks", "--eval-at", "1",
                        "--experts-dir", f"{d}/ex1", "--out", pieces],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    out = f"{d}/ws.pt"
    cmd = [sys.executable, f"{HERE}/qwen_ws.py", "--tiny", "--init", pieces,
           "--seq", "64", "--rows", "2", "--accum", "2",
           "--tokens", str(64 * 2 * 2 * 8), "--calib-rows", "8",
           "--held-t", "64", "--no-tasks", "--experts-dir", f"{d}/ex2",
           "--out", out]
    r = subprocess.run(cmd + ["--stop-after", "5"], capture_output=True,
                       text=True)
    assert r.returncode == 3, r.stdout[-3000:] + r.stderr[-3000:]
    assert "init: " in r.stdout, r.stdout[-2000:]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "resume 1: " in r.stdout and "done: qwen ws" in r.stdout
    res = torch.load(out, weights_only=False)
    ev = res["evals"]
    assert sorted(ev, key=int) == ["0", "4", "8"], list(ev)
    assert sorted(ev["8"]["configs"]) == sorted(c for c, _ in ws.PLAN_END)
    t = ev["8"]["configs"]["target"]
    f = ev["8"]["configs"]["free"]
    assert t["pieces_per_layer"] <= f["pieces_per_layer"], (t, f)
    # trimmed vocabulary: KL against the renormalized teacher stays finite
    # (2026-10-20 run: KL to the full teacher printed 3.2e7), and the
    # teacher mass outside the kept rows is reported; the resident part
    # shrinks with the kept rows
    v = ev["8"]["configs"]["vocab"]
    assert v["held_kl"] < 10 and 0 <= v["teacher_mass_outside"] < 1, v
    assert v["doc_MB"]["resident"] < t["doc_MB"]["resident"], (v, t)
    lines = [l for l in r.stdout.splitlines() if "eval update 8" in l]
    print("7 ok: init from a QWEN_PIECES result, stopped at update 5, "
          "resumed, finished; evals at 0 / 4 / 8")
    for l in lines[:3]:
        print("   ", l[:260])


def main():
    m, tok, x, ref, _ = setup()
    check_split(m, x, ref)
    check_pieces(m)
    tk = check_working_set(m, x)
    check_heads(m, x, tk)
    check_generation(m, x)
    check_gradients(m, x)
    with tempfile.TemporaryDirectory() as d:
        check_eval_teacher(m, x, d)
    with tempfile.TemporaryDirectory() as d:
        check_end_to_end(d)
    print("all checks passed")


if __name__ == "__main__":
    main()
