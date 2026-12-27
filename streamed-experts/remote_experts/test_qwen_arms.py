"""CPU checks for the 2026-10-21 arms in qwen_ws.py (head pieces, split
linear-attention units, trimmed vocabulary, start from a QWEN_WS result)
on the tiny random Qwen3.5-MoE (3 linear + 1 full attention layer).

  1 gates: with the piece scorer at 0, every piece of a unit has its
    unit's gate (the trained model is unchanged at step 0)
  2 piece mode: kept pieces fill the byte budget, units are kept partly;
    changing the weights of a document's dropped pieces (and of units
    with no kept piece) changes nothing for that document, in both kinds
    of attention (incl. the norm over kept dims)
  3 bytes: whole units cost the old per-unit bytes; piece fills stay
    within the budget; a split at r = 0 has the same total bytes
  4 split: r = 1 == the unsplit model; r = 0: a value head's output
    ignores its partner's comparison rows; generation == one full pass
  5 vocab: the extra-column mask == the full-vocabulary reference
  6 init: every QWEN_WS tensor loads, only the piece scorers are new
  7 gradients with checkpointing == without, piece mode + split + vocab
  8 end to end: QWEN_PIECES -> QWEN_WS -> an arm (piece mode, split,
    trimmed vocab, arms plan with the old target) -> continuation ->
    eval-only plans (suite, evala, evalb1, evalb2)
  9 (2026-10-21): round_rest rounds exactly what the
    download counts at 4 bits besides the expert pieces and is undone
    exactly (rtn, clip); pieces per token (top) from the same working
    set; all full-attention heads (heads_full); the picker prompt cap
    (lp_cap); expert pieces counted at the config's bits
 10 training arms (same day): QAT rounds exactly the rest in the update
    window, the teacher still reads released (unrounded) weights incl.
    the embedding and output head, the masters come back exactly, and the
    student's gradient is the one at the rounded weights; trainable piece
    copies leave the student unchanged at the start, get gradients, and
    never reach the teacher; end to end: QAT + trainable pieces + base LR
    from the continuation
 11 GPTQ for our model (same day, gptq_rest): rounds exactly the tensors
    round_rest rounds, the non-linear ones identically, the linear layers
    of attention, shared experts and the output head onto their 4-bit grid
    with lower output error than plain rounding; each layer's inputs come
    from the layers before it already rounded, under the config's working
    set (dropped head units give zero inputs); hooks removed, undone
    exactly; end to end (qgptq plan): teacher identical, stats saved
 12 the held-out pass (pieces rounded on the fly) and the benchmarks
    (pieces rounded in place) see the same pieces, for plain and clip
    rounding (2026-10-21: the held-out pass always rounded plainly)
 13 MMLU-style held-out rows (2026-10-22): every scored position is the
    one whose logits score the answer letter right after "Answer:"; with
    the student = the teacher every KL is 0 and the letters agree; the
    answer KLs equal a direct computation; end to end (qstack, qklrank,
    qatkl with --mmlu-kl): the teacher's letter accuracy is the same in
    every config and eval, qklrank's arm_q4 == qfix's qf_clip, qatkl
    starts at qklrank's arm_q4

    nice -n 10 env OMP_NUM_THREADS=4 PYTHONPATH=/path/to
tmp_lmeval .venv/bin/python remote_experts/test_qwen_arms.py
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
import gptq as gq                 # noqa: E402
import qwen_ws as ws              # noqa: E402
import rounding as rd             # noqa: E402
import test_qwen_ws as tw         # noqa: E402

R = ws.R


def two_docs(x):
    """Row 0: doc 0 (40 tokens) then doc 1; row 1: one doc."""
    B, T = x.shape
    docs = torch.zeros(B, T, dtype=torch.long)
    docs[0, 40:] = 1
    return docs


def tok_for(x, heads, mode, plen=16):
    tk = tw.restricted_tok(*x.shape, two_docs(x), plen, heads=heads)
    tk["head_mode"] = mode
    return tk


def units(m):
    return [u[0] for u in ws.attn_units(m)]


def check_gates(m, x):
    tk = tok_for(x, 0.6, "piece")
    _, _, _, gates = tw.run_restricted(m, x, tk)
    for li, g in gates.items():
        mod = units(m)[li]
        gu = g.view(g.shape[0], mod.h_n, mod.h_P)
        on = gu > 0
        # within a unit, every kept piece has the same gate
        mx = torch.where(on, gu, torch.full_like(gu, -1)).amax(-1)
        mn = torch.where(on, gu, torch.full_like(gu, 9)).amin(-1)
        ok = ~on.any(-1) | (mx == mn)
        assert bool(ok.all()), li
    print("1 ok: piece scorer at 0 -> each piece has its unit's gate")


def dropped_perturb(m, li, sel, scale=1.0):
    """Add noise to the weights of pieces with sel == 0 (and of units
    with no kept piece) in layer li; returns a restore function."""
    mod = units(m)[li]
    PW = ws.PIECE_W
    uop, fixed, _ = ws.head_units(mod)
    used = torch.zeros(fixed.numel()).index_add_(0, uop, sel.float()) > 0
    saved = []

    def bump(t, idx, dim):
        idx = torch.tensor(sorted(set(idx)), dtype=torch.long)
        if idx.numel() == 0:
            return
        saved.append((t, t.data.clone()))
        g = torch.Generator().manual_seed(7)
        sl = t.data.index_select(dim, idx)
        t.data.index_copy_(dim, idx, sl + scale * torch.randn(
            sl.shape, generator=g))
    drop = (sel == 0).nonzero().squeeze(1).tolist()
    if mod.h_kind == "full":
        hd = mod.head_dim
        gate_rows, ocols, qrows = [], [], []
        for p in drop:
            h, q = divmod(p, mod.h_P)
            gate_rows += range(h * 2 * hd + hd + q * PW,
                               h * 2 * hd + hd + (q + 1) * PW)
            ocols += range(h * hd + q * PW, h * hd + (q + 1) * PW)
        for h in (~used).nonzero().squeeze(1).tolist():
            qrows += range(h * 2 * hd, h * 2 * hd + hd)
        bump(mod.q_proj.weight, gate_rows + qrows, 0)
        bump(mod.o_proj.weight, ocols, 1)
    else:
        kd = mod.key_dim
        dk = mod.head_k_dim
        per = mod.num_v_heads // mod.num_k_heads
        vrows, ocols, kq, vh = [], [], [], []
        for p in drop:
            vrows += range(p * PW, (p + 1) * PW)
        for j in (~used).nonzero().squeeze(1).tolist():
            kq += list(range(j * dk, (j + 1) * dk))
            kq += list(range(kd + j * dk, kd + (j + 1) * dk))
            vh += range(j * per, (j + 1) * per)
        bump(mod.in_proj_qkv.weight, [2 * kd + r for r in vrows] + kq, 0)
        bump(mod.conv1d.weight, [2 * kd + r for r in vrows] + kq, 0)
        bump(mod.in_proj_z.weight, vrows, 0)
        bump(mod.out_proj.weight, vrows, 1)
        bump(mod.in_proj_a.weight, vh, 0)
        bump(mod.in_proj_b.weight, vh, 0)
        bump(mod.A_log, vh, 0)
        bump(mod.dt_bias, vh, 0)

    def restore():
        for t, v in saved:
            t.data.copy_(v)
    return restore


def check_pieces_never_read(m, x):
    g = torch.Generator().manual_seed(11)
    old = []
    for mod in units(m):
        old.append(mod.p_imp.clone())
        mod.p_imp.copy_(torch.randn(mod.p_imp.shape, generator=g) * 3)
    tk = tok_for(x, 0.55, "piece")
    R.heads_rec = {i: [] for i in range(len(units(m)))}
    out, _, _, gates = tw.run_restricted(m, x, tk)
    rec = R.heads_rec
    R.heads_rec = None
    docs = tk["docs"]
    row0 = docs.view(2, -1)[0] == docs[0]
    partial = 0
    for li, mod in enumerate(units(m)):
        sel = rec[li][0][0]                      # first doc of row 0
        uop, fixed, pb = ws.head_units(mod)
        used = torch.zeros(fixed.numel()).index_add_(0, uop, sel.float())
        partial += int(((used > 0) & (used < mod.h_P)).sum())
        assert 0 < int(sel.sum()) < sel.numel(), (li, sel)
    assert partial > 0, "no unit kept partly: the norm path is not tested"
    for li in range(len(units(m))):
        sel = rec[li][0][0]
        restore = dropped_perturb(m, li, sel)
        try:
            out2, _, _, _ = tw.run_restricted(m, x, tk)
        finally:
            restore()
        d = float((out[0, row0] - out2[0, row0]).abs().max())
        assert d < 1e-5, (li, d)
        # the same noise on kept pieces does change the output
        restore = dropped_perturb(m, li, ~sel)
        try:
            out3, _, _, _ = tw.run_restricted(m, x, tk)
        finally:
            restore()
        assert float((out[0, row0] - out3[0, row0]).abs().max()) > 1e-4, li
    for mod, p in zip(units(m), old):
        mod.p_imp.copy_(p)
    print(f"2 ok: piece mode keeps {partial} units partly; changing dropped "
          f"pieces changes nothing in all 4 layers (linear: norm over kept "
          f"dims), changing kept ones does")


def check_bytes(m):
    ub = ws.unit_bytes(m)
    for li, mod in enumerate(units(m)):
        uop, fixed, pb = ws.head_units(mod)
        per_unit = (float(fixed.sum()) + uop.numel() * pb) / mod.h_n
        assert abs(per_unit - ub[li][0]) / ub[li][0] < 0.01, (
            li, per_unit, ub[li][0])
        g = torch.Generator().manual_seed(li)
        score = torch.randn(5, uop.numel(), generator=g)
        for frac in (0.3, 0.55, 0.8125):
            sel = ws.fill_budget(score, mod, frac)
            for d in range(5):
                used = torch.zeros(fixed.numel()).index_add_(0, uop, sel[d]) > 0
                b = float(sel[d].sum()) * pb + float(fixed[used].sum())
                tot = float(fixed.sum()) + uop.numel() * pb
                assert b <= frac * tot * (1 + 1e-9), (li, frac, b)
                assert b > frac * tot - float(fixed.max()) - pb, (li, frac)
        if mod.h_kind == "linear":
            mod.split = 2
            u2, f2, p2 = ws.head_units(mod, r=0)
            mod.split = 1
            assert f2.numel() == mod.num_v_heads and p2 == pb
            assert abs(float(f2.sum()) - float(fixed.sum())) < 1e-6 * float(
                fixed.sum()) + 1, (float(f2.sum()), float(fixed.sum()))
    # expert pieces per document: every layer at the expert piece size
    # (2026-10-21: the head loop reused the name pb, so layers after the
    # first were counted at the previous layer's head-piece size)
    bl = ws.blocks(m)
    _, F_, _, w, H = bl[0].experts.gu.shape
    epb = ws.piece_bytes(H, w)
    nd, T = 2, 12
    picks, n = {}, 0
    for li in range(len(bl)):
        p = torch.full((nd, T, 2), -1, dtype=torch.long)
        for d in range(nd):
            c = li + 2 + d                      # unique pieces of (li, d)
            p[d, :c, 0] = torch.arange(c)
            n += c
        picks[li] = p.view(nd * T, 2)
    held = torch.randint(0, 50, (nd, T))
    r = ws.doc_bytes(m, picks, {}, held, 4)
    want = n * epb / nd / 1e6
    assert abs(r["doc_MB"]["pieces"] - want) < 1e-9, (r["doc_MB"], want)
    assert abs(r["pieces_per_layer"] - n / nd / len(bl)) < 1e-9, r
    print("3 ok: whole units cost the old per-unit bytes (<1%); fills stay "
          "within budget; split at r = 0 has the same total; expert pieces "
          "counted at the expert piece size in every layer")


def core_out(m, li, x, tk):
    """Per value head core attention output of linear layer li."""
    mod = units(m)[li]
    got = {}

    def pre(mod_, args):
        got["x"] = args[0].detach().clone()
    h = mod.norm.register_forward_pre_hook(pre)
    try:
        out, _, _, _ = tw.run_restricted(m, x, tk)
    finally:
        h.remove()
    return out, got["x"].view(-1, mod.num_v_heads, mod.head_v_dim)


def check_split(m, x):
    tk = tok_for(x, 1.0, "piece")
    ref, _, _, _ = tw.run_restricted(m, x, tk)
    lin = [mod for mod in units(m) if mod.h_kind == "linear"]
    for mod in lin:
        mod.split = 2
    try:
        R.split_r, R.split_calls = 1.0, 0
        out1, _, _, _ = tw.run_restricted(m, x, tk)
        assert R.split_calls >= len(lin), R.split_calls
        d1 = float((out1 - ref).abs().max())
        assert d1 < 1e-6, d1
        R.split_r = 0.0
        _, c0 = core_out(m, 1, x, tk)
        mod = units(m)[1]
        kd, dk = mod.key_dim, mod.head_k_dim
        half = dk // 2
        j = 1                                    # key head 1: value heads 2, 3
        rows = (list(range(j * dk + half, (j + 1) * dk))
                + list(range(kd + j * dk + half, kd + (j + 1) * dk)))
        idx = torch.tensor(rows)
        keep = mod.in_proj_qkv.weight.data.clone()
        keepc = mod.conv1d.weight.data.clone()
        with torch.no_grad():
            mod.in_proj_qkv.weight.data[idx] += 1.0
            mod.conv1d.weight.data[idx] += 0.5
        try:
            _, c1 = core_out(m, 1, x, tk)
        finally:
            mod.in_proj_qkv.weight.data.copy_(keep)
            mod.conv1d.weight.data.copy_(keepc)
        own = float((c0[:, 2 * j] - c1[:, 2 * j]).abs().max())
        other = float((c0[:, 2 * j + 1] - c1[:, 2 * j + 1]).abs().max())
        assert own < 1e-6 and other > 1e-4, (own, other)
        # generation with the split half way (r = 0.5) and piece mode
        R.split_r = 0.5
        ws.CONFIGS["t_arm"] = dict(W=64, grow=16, win=256, heads=0.6,
                                   head_mode="piece")
        m.config.use_cache = True
        P, new = 20, 24
        with ws.Config("t_arm", "gen", tiny=True), torch.no_grad():
            gen = m.generate(x[:1, :P], max_new_tokens=new, do_sample=False,
                             pad_token_id=0)
        with ws.Config("t_arm", "held", tiny=True, lp=P), torch.no_grad():
            lg = m(input_ids=gen).logits
        m.config.use_cache = False
        assert torch.equal(lg[0, P - 1:-1].argmax(-1), gen[0, P:])
    finally:
        for mod in lin:
            mod.split = 1
        R.split_r = 1.0
        ws.CONFIGS.pop("t_arm", None)
    print(f"4 ok: split r = 1 == unsplit (diff {d1:.1e}); r = 0: value head "
          f"ignores its partner's comparison rows (own {own:.1e}, partner "
          f"{other:.1e}); generation (piece mode, r = 0.5) == one full pass")


def check_vocab():
    g = torch.Generator().manual_seed(5)
    V, B, T = 50, 2, 12
    kept = torch.tensor([0, 1, 2, 3, 5, 8, 13, 21, 34])
    x = torch.randint(0, V, (B, T), generator=g)
    docs = torch.zeros(B, T, dtype=torch.long)
    docs[0, 6:] = 1
    tk = tw.restricted_tok(B, T, docs, 3)
    rows, extra = ws.vocab_rows(x, tk, kept)
    assert torch.equal(rows[:kept.numel()], kept)
    tl = torch.randn(B, T, V, generator=g)
    sl = torch.randn(B, T, V, generator=g)
    kl = ws.kl_masked(tl[..., rows], sl[..., rows], tk["loss"], chunk=5,
                      extra=(extra.view(B, T, -1), kept.numel()))
    # reference: full vocabulary, -1e9 outside kept + own prompt rows
    ref_mask = torch.full((B * T, V), -1e9)
    ref_mask[:, kept] = 0
    flat = x.reshape(-1)
    for i in range(B * T):
        d = tk["docs"][i]
        pr = flat[(tk["docs"] == d) & (tk["pos"] < tk["plen"])]
        ref_mask[i, pr] = 0
    rm = ref_mask.view(B, T, V)
    ref = ws.kl_masked(tl + rm, sl + rm, tk["loss"])
    assert abs(float(kl) - float(ref)) < 1e-5, (float(kl), float(ref))
    print(f"5 ok: trimmed-vocab KL with prompt rows == full reference "
          f"({float(kl):.5f})")


def check_load(m):
    params = ws.trainable(m)
    fake = {"train_weights": {n: p.detach().clone().to(torch.bfloat16)
                              for n, p, _ in params
                              if ".attn.h_piece" not in n}}
    n, missing = ws.load_ws(params, fake)
    assert missing and all(".attn.h_piece" in s for s in missing), missing
    assert n == len(fake["train_weights"])
    del fake["train_weights"]["0.r1"]
    try:
        ws.load_ws(params, fake)
        raise SystemExit("a missing trained tensor was not caught")
    except AssertionError:
        pass
    print(f"6 ok: {n} tensors load, {len(missing)} piece scorers new; a "
          f"missing trained tensor is an error")


def check_grads(m, x):
    lin = [mod for mod in units(m) if mod.h_kind == "linear"]
    old = dict(ws.TARGET)
    ws.TARGET.update(head_mode="piece", heads=0.6)
    for mod in lin:
        mod.split = 2
    R.split_r = 0.5
    R.vocab = torch.arange(0, 1000, 3)
    try:
        tw.check_gradients(m, x)
    finally:
        ws.TARGET.clear()
        ws.TARGET.update(old)
        for mod in lin:
            mod.split = 1
        R.split_r = 1.0
        R.vocab = None
    print("7 ok: the gradient check above ran in piece mode, split r = 0.5, "
          "trimmed vocab")


def check_end_to_end(d):
    pieces = f"{d}/pieces.pt"
    r = subprocess.run([sys.executable, f"{HERE}/qwen_pieces.py", "--tiny",
                        "--seq", "64", "--rows", "2", "--accum", "1",
                        "--tokens", str(64 * 2 * 3), "--calib-rows", "8",
                        "--held-t", "64", "--no-tasks", "--eval-at", "1",
                        "--experts-dir", f"{d}/ex1", "--out", pieces],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    wsr = f"{d}/ws.pt"
    common = ["--tiny", "--seq", "64", "--rows", "2", "--accum", "2",
              "--calib-rows", "8", "--held-t", "64", "--no-tasks"]
    r = subprocess.run([sys.executable, f"{HERE}/qwen_ws.py", *common,
                        "--init", pieces, "--tokens", str(64 * 2 * 2 * 4),
                        "--experts-dir", f"{d}/ex2", "--out", wsr],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    vfile = f"{d}/vocab.pt"
    torch.save({"ids": torch.arange(0, 248320, 7)}, vfile)
    out = f"{d}/arm.pt"
    r = subprocess.run([sys.executable, f"{HERE}/qwen_ws.py", *common,
                        "--init", wsr, "--tokens", str(64 * 2 * 2 * 6),
                        "--vocab-ids", vfile, "--heads", "0.8125",
                        "--head-mode", "piece", "--split", "--split-ramp",
                        "0.5", "--plan", "arms", "--old-target",
                        "--data-seed", "4000",
                        "--experts-dir", f"{d}/ex3", "--out", out],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "init: piece order and new-expert sources" in r.stdout
    res = torch.load(out, weights_only=False)
    ev = res["evals"]
    assert sorted(ev, key=int) == ["0", "3", "6"], list(ev)
    assert sorted(ev["0"]["configs"]) == ["arm", "old_target"]
    assert sorted(ev["6"]["configs"]) == ["arm", "arm_h100", "arm_h50"]
    e = ev["6"]["configs"]
    for c in ("arm", "arm_h50", "arm_h100"):
        assert e[c]["held_kl"] < 10 and 0 <= e[c]["teacher_mass_outside"] < 1
    h = {c: e[c]["doc_MB"]["heads"] for c in ("arm_h50", "arm", "arm_h100")}
    assert h["arm_h50"] < h["arm"] < h["arm_h100"], h
    assert h["arm"] <= 0.8125 * h["arm_h100"] * 1.001, h
    o = ev["0"]["configs"]["old_target"]
    assert "teacher_mass_outside" not in o
    assert "split r 1.000 at update 0" in r.stdout, r.stdout[-1500:]
    assert "split r 0.000 at update 6" in r.stdout, r.stdout[-1500:]
    print(f"8 ok: QWEN_PIECES -> QWEN_WS -> arm (piece mode, split, trimmed "
          f"vocab): evals 0 / 3 / 6; head MB per doc 50% {h['arm_h50']:.4f} "
          f"< arm {h['arm']:.4f} < 100% {h['arm_h100']:.4f}")
    # the continuation (QWEN_MAIN_C): from the arm's end weights, split
    # already at r = 0, new data seed, main plan
    main_out = f"{d}/main.pt"
    r = subprocess.run([sys.executable, f"{HERE}/qwen_ws.py", *common,
                        "--init", out, "--tokens", str(64 * 2 * 2 * 2),
                        "--vocab-ids", vfile, "--heads", "0.8125",
                        "--head-mode", "piece", "--split", "--split-ramp",
                        "0", "--plan", "main", "--data-seed", "4001",
                        "--experts-dir", f"{d}/ex4", "--out", main_out],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "new (kept at their start values): 0 " in r.stdout, (
        r.stdout[-1500:])
    assert "split r 0.000 at update 0" in r.stdout, r.stdout[-1500:]
    ev2 = torch.load(main_out, weights_only=False)["evals"]
    assert sorted(ev2, key=int) == ["0", "1", "2"], list(ev2)
    assert sorted(ev2["0"]["configs"]) == ["arm"]
    assert sorted(ev2["2"]["configs"]) == ["arm", "arm_h100", "arm_h50",
                                           "free"]
    k_end, k_start = e["arm"]["held_kl"], ev2["0"]["configs"]["arm"][
        "held_kl"]
    assert abs(k_start - k_end) <= 0.02 * k_end + 1e-4, (k_end, k_start)
    print(f"8 ok: continuation from the arm (split r = 0, all tensors "
          f"loaded): start held KL {k_start:.5f} vs arm end {k_end:.5f}; "
          f"evals 0 / 1 / 2")
    # eval-only suite on the continuation's weights (QWEN_SUITE_A), with
    # the benchmarks on (3 questions each in tiny mode)
    common_t = [c for c in common if c != "--no-tasks"]
    r = subprocess.run([sys.executable, f"{HERE}/qwen_ws.py", *common_t,
                        "--init", main_out, "--tokens", "0",
                        "--vocab-ids", vfile, "--heads", "0.8125",
                        "--head-mode", "piece", "--split", "--split-ramp",
                        "0", "--plan", "suite",
                        "--experts-dir", f"{d}/ex5", "--out",
                        f"{d}/suite.pt"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    s = torch.load(f"{d}/suite.pt", weights_only=False)
    assert "train_weights" not in s
    e3 = s["evals"]["0"]["configs"]["arm"]
    for t in ("mmlu0", "arc_challenge", "hellaswag", "winogrande"):
        assert "error" not in e3[t], (t, e3[t])
    line = [x for x in r.stdout.splitlines() if "eval update 0" in x][-1]
    assert "mmlu0 acc" in line and "arc_challenge acc_norm" in line, line
    print(f"8 ok: eval-only suite (MMLU 0-shot, ARC-C, HellaSwag, "
          f"WinoGrande) on the continuation, no weights saved")
    # the wide eval-only plans on the same weights
    for plan, cfgs in (("evala", ["arm_q4", "free_q4"]),
                       ("evalb1", [c for c, _ in ws.EVAL_B1]),
                       ("evalb2", [c for c, _ in ws.EVAL_B2])):
        o = f"{d}/{plan}.pt"
        r = subprocess.run([sys.executable, f"{HERE}/qwen_ws.py", *common_t,
                            "--init", main_out, "--tokens", "0",
                            "--vocab-ids", vfile, "--heads", "0.8125",
                            "--head-mode", "piece", "--split",
                            "--split-ramp", "0", "--plan", plan,
                            "--experts-dir", f"{d}/ex_{plan}", "--out", o],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        ev = torch.load(o, weights_only=False)["evals"]["0"]["configs"]
        assert sorted(ev) == sorted(cfgs), (plan, list(ev))
        for c, tasks in dict(ws.EVAL_PLANS[plan]).items():
            for t, _ in tasks:
                assert "error" not in ev[c][t], (plan, c, t, ev[c][t])
        if plan == "evala":
            ev_a = ev
            ch = ev["arm_q4"]["chat"]["samples"]
            assert len(ch) == 2 and all(isinstance(x["a"], str)
                                        for x in ch), ch
            assert "  [arm_q4] Q: " in r.stdout
        if plan == "evalb2":
            pb = {c: ev[c]["doc_MB"]["pieces"] / ev[c]["pieces_per_layer"]
                  for c in cfgs}
            assert pb["arm_q4_b3h100"] < pb["arm_q4_prtn"], pb
        print(f"8 ok: eval-only plan {plan}: {', '.join(cfgs)}")
    # rounding diagnosis, held-out only: the teacher never sees the
    # rounding (its mass outside the trimmed vocabulary is the same in
    # every config), rounding everything costs more than nothing
    qd = f"{d}/qdiag.pt"
    r = subprocess.run([sys.executable, f"{HERE}/qwen_ws.py", *common,
                        "--init", main_out, "--tokens", "0",
                        "--vocab-ids", vfile, "--heads", "0.8125",
                        "--head-mode", "piece", "--split", "--split-ramp",
                        "0", "--plan", "qdiag",
                        "--experts-dir", f"{d}/ex_qd", "--out", qd],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    evd = torch.load(qd, weights_only=False)["evals"]["0"]["configs"]
    assert sorted(evd) == sorted(c for c, _ in ws.QDIAG), list(evd)
    outs = {c: v["teacher_mass_outside"] for c, v in evd.items()}
    assert len(set(outs.values())) == 1, outs
    kl = {c: v["held_kl"] for c, v in evd.items()}
    assert kl["q4g_all"] > kl["q4g_none"], kl
    assert abs(kl["q8g_all"] - kl["q4g_none"]) < abs(
        kl["q4g_all"] - kl["q4g_none"]), kl
    print(f"8 ok: rounding diagnosis (held-out): teacher identical in all "
          f"{len(evd)} configs; held KL none {kl['q4g_none']:.5f}, all 4-bit "
          f"{kl['q4g_all']:.5f}, all 8-bit {kl['q8g_all']:.5f}")
    # the format fix, held-out only: teacher identical; the 8-bit output
    # head adds 0.5 byte per kept row weight
    qf = f"{d}/qfix.pt"
    r = subprocess.run([sys.executable, f"{HERE}/qwen_ws.py", *common,
                        "--init", main_out, "--tokens", "0",
                        "--vocab-ids", vfile, "--heads", "0.8125",
                        "--head-mode", "piece", "--split", "--split-ramp",
                        "0", "--plan", "qfix",
                        "--experts-dir", f"{d}/ex_qf", "--out", qf],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    evf = torch.load(qf, weights_only=False)["evals"]["0"]["configs"]
    assert len({v["teacher_mass_outside"] for v in evf.values()}) == 1
    assert outs["q4g_none"] == evf["qf_rtn"]["teacher_mass_outside"]
    H = 64                                  # hidden size of the tiny model
    n_rows = torch.load(vfile)["ids"].numel()
    dres = (evf["qf_rtn_h8"]["doc_MB"]["resident"]
            - evf["qf_rtn"]["doc_MB"]["resident"])
    assert dres > 0.5 * n_rows * H * 0.5 / 1e6, (dres, n_rows * H / 2e6)
    kf = {c: v["held_kl"] for c, v in evf.items()}
    assert kf["qf_rtn"] < kl["q4g_all"], (kf, kl)
    # the reruns' arm_q4 is the qfix clip config (clip rest and pieces,
    # rounded in the held-out pass too)
    assert abs(ev_a["arm_q4"]["held_kl"] - kf["qf_clip"]) < 1e-6, (
        ev_a["arm_q4"]["held_kl"], kf["qf_clip"])
    print(f"8 ok: format fix (held-out): teacher identical; held KL "
          f"{kf['qf_rtn']:.5f} vs all 4-bit {kl['q4g_all']:.5f}; 8-bit head "
          f"+{dres:.3f} MB")
    # GPTQ on the same format, held-out only: teacher identical, stats
    qg = f"{d}/qgptq.pt"
    r = subprocess.run([sys.executable, f"{HERE}/qwen_ws.py", *common,
                        "--init", main_out, "--tokens", "0",
                        "--vocab-ids", vfile, "--heads", "0.8125",
                        "--head-mode", "piece", "--split", "--split-ramp",
                        "0", "--plan", "qgptq",
                        "--experts-dir", f"{d}/ex_qg", "--out", qg],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stdout.count("gptq [qg_clip") == 2, r.stdout[-2000:]
    evg = torch.load(qg, weights_only=False)["evals"]["0"]["configs"]
    assert sorted(evg) == ["qg_clip", "qg_clip_h8"], list(evg)
    for c, v in evg.items():
        assert v["teacher_mass_outside"] == outs["q4g_none"], c
        assert v["gptq"]["vs_plain"] < 1.0, (c, v["gptq"])
    print(f"8 ok: GPTQ (held-out): teacher identical; output error "
          f"{evg['qg_clip']['gptq']['vs_plain']:.3f} of plain clip; held KL "
          f"{evg['qg_clip']['held_kl']:.5f} vs plain clip "
          f"{kf['qf_clip']:.5f}")
    # 2026-10-22: stacking (MMLU) and the KL ranking (held-out only), with
    # the MMLU-style rows; the teacher's letters are the same everywhere
    t_acc = set()
    for plan, cfgs in (("qstack", [c for c, _ in ws.QSTACK]),
                       ("qklrank", [c for c, _ in ws.QKLRANK])):
        o = f"{d}/{plan}.pt"
        r = subprocess.run([sys.executable, f"{HERE}/qwen_ws.py", *common_t,
                            "--init", main_out, "--tokens", "0",
                            "--vocab-ids", vfile, "--heads", "0.8125",
                            "--head-mode", "piece", "--split",
                            "--split-ramp", "0", "--plan", plan,
                            "--mmlu-kl", "--experts-dir", f"{d}/ex_{plan}",
                            "--out", o],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        assert "MMLU-style rows: " in r.stdout, r.stdout[-1500:]
        assert r.stdout.count("MMLU-style KL ") == len(cfgs), (
            r.stdout[-1500:])
        ev = torch.load(o, weights_only=False)["evals"]["0"]["configs"]
        assert sorted(ev) == sorted(cfgs), (plan, list(ev))
        for c, tasks in dict(ws.EVAL_PLANS[plan]).items():
            assert 0 < ev[c]["mmlu_kl"] < 50 and ev[c]["mmlu_n_ans"] > 0
            for t, _ in tasks:
                assert "error" not in ev[c][t], (plan, c, t, ev[c][t])
            t_acc.add(ev[c]["mmlu_ans_acc_teacher"])
        if plan == "qstack":
            pb = {c: ev[c]["doc_MB"]["pieces"] / ev[c]["pieces_per_layer"]
                  for c in cfgs}
            assert pb["arm_q4_f8_b3h100"] < pb["arm_q4_f8_w44h100"], pb
        else:
            ev_k = ev
            assert abs(ev["arm_q4"]["held_kl"] - kf["qf_clip"]) < 1e-6, (
                ev["arm_q4"]["held_kl"], kf["qf_clip"])
        print(f"8 ok: eval-only plan {plan} with MMLU-style KL: "
              f"{', '.join(cfgs)}")
    # plain QAT again with MMLU-style KL at start, middle and end
    qk = f"{d}/qatkl.pt"
    r = subprocess.run([sys.executable, f"{HERE}/qwen_ws.py", *common_t,
                        "--init", main_out, "--tokens", str(64 * 2 * 2 * 2),
                        "--vocab-ids", vfile, "--heads", "0.8125",
                        "--head-mode", "piece", "--split", "--split-ramp",
                        "0", "--plan", "qatkl", "--data-seed", "4002",
                        "--qat", "--mmlu-kl",
                        "--experts-dir", f"{d}/ex_qatkl", "--out", qk],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    evk = torch.load(qk, weights_only=False)["evals"]
    assert sorted(evk, key=int) == ["0", "1", "2"], list(evk)
    for e in evk.values():
        assert sorted(e["configs"]) == ["arm_q4"], list(e["configs"])
        t_acc.add(e["configs"]["arm_q4"]["mmlu_ans_acc_teacher"])
    assert "error" not in evk["2"]["configs"]["arm_q4"]["mmlu"]
    assert len(t_acc) == 1, t_acc
    s0 = evk["0"]["configs"]["arm_q4"]
    for k in ("held_kl", "mmlu_kl", "mmlu_ans_kl"):
        assert abs(s0[k] - ev_k["arm_q4"][k]) < 1e-6, (k, s0[k],
                                                      ev_k["arm_q4"][k])
    print(f"8 ok: QAT again with MMLU-style KL (evals 0 / 1 / 2, all "
          f"rounded): start == qklrank's arm_q4 (MMLU-style KL "
          f"{s0['mmlu_kl']:.5f}); teacher letter accuracy identical in "
          f"every config and eval")
    # training arm (QAT + trainable pieces + base LR) from the continuation
    qo = f"{d}/qat.pt"
    r = subprocess.run([sys.executable, f"{HERE}/qwen_ws.py", *common,
                        "--init", main_out, "--tokens", str(64 * 2 * 2 * 2),
                        "--vocab-ids", vfile, "--heads", "0.8125",
                        "--head-mode", "piece", "--split", "--split-ramp",
                        "0", "--plan", "qat", "--data-seed", "4002",
                        "--qat", "--train-pieces", "4", "--lr-base", "1e-4",
                        "--experts-dir", f"{d}/ex_qat", "--out", qo],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for want in ("train pieces: 4 most used per layer", "lr base 0.0001",
                 "QAT: "):
        assert want in r.stdout, (want, r.stdout[-1500:])
    q = torch.load(qo, weights_only=False)
    assert tuple(q["train_pieces"].shape) == (4, 4)
    assert any(".tp_gu" in n for n in q["train_weights"])
    evq = q["evals"]
    assert sorted(evq, key=int) == ["0", "1", "2"], list(evq)
    assert sorted(evq["2"]["configs"]) == ["arm_q4"]
    k0 = evq["0"]["configs"]["arm"]["held_kl"]
    k_main = ev2["2"]["configs"]["arm"]["held_kl"]
    assert abs(k0 - k_main) <= 0.02 * k_main + 1e-4, (k0, k_main)
    print(f"8 ok: training arm from the continuation (QAT, 4 trainable "
          f"pieces per layer, base LR 1e-4): start held KL {k0:.5f} vs "
          f"continuation end {k_main:.5f}; evals 0 / 1 / 2")


def picks_under(m, x, cfg, kind="held", lp=16):
    """Logits, working sets (build_allowed), used pieces, head gates and
    R.tok under eval config cfg (tiny)."""
    seen = {}
    orig = ws.build_allowed

    def spy(joint, tk_):
        a = orig(joint, tk_)
        seen[R.cur_layer] = a
        return a
    ws.build_allowed = spy
    R.record = {b.idx: [] for b in ws.blocks(m)}
    try:
        with ws.Config(cfg, kind, tiny=True,
                       lp=lp if kind == "held" else None), torch.no_grad():
            out = m(input_ids=x).logits
            gates = {k: v.clone() for k, v in R.gate.items()}
            tk = dict(R.tok)
    finally:
        ws.build_allowed = orig
        rec, R.record = R.record, None
    return out, seen, {k: torch.cat(v) for k, v in rec.items()}, gates, tk


def check_test_everything(m, x):
    # rounding the rest: which tensors
    names = {n for n, _ in ws.rest_weights(m)}
    left = {n for n, p in m.named_parameters() if p.dim() >= 2} - names
    assert all(".experts." in n or n.endswith(
        ("new_gu", "new_dn", "shared_expert_gate.weight")) for n in left), (
        left)
    for part in ("embed_tokens", "lm_head", "conv1d", "mlp.T", "mlp.HT",
                 "mlp.coarse", "mlp.r1", "h_piece", "shared_expert.down"):
        assert any(part in n for n in names), part
    ref = {n: p.detach().clone() for n, p in m.named_parameters()}
    errs = {}
    for method in ("rtn", "clip"):
        snap = ws.round_rest(m, method, fmt=ws.FMTS["all4"])
        assert set(snap) == names
        e = 0.0
        for n, p in m.named_parameters():
            if n not in names:
                assert torch.equal(p, ref[n]), n
                continue
            v = p.detach().view(-1, 128)
            # (tensors still at their zero start stay zero)
            assert not torch.equal(p, ref[n]) or not ref[n].any(), n
            assert max(len(torch.unique(r)) for r in v[:32]) <= 15, n
            if method == "rtn":
                assert torch.allclose(rd.quant(v, "rtn"), v, rtol=0,
                                      atol=1e-6), n
            e += float((p.detach() - ref[n]).pow(2).sum())
        errs[method] = e
        ws.unround_rest(m, snap)
        for n, p in m.named_parameters():
            assert torch.equal(p, ref[n]), n
    assert errs["clip"] <= errs["rtn"], errs
    # rounding diagnosis: every rest weight in one group; one group at a
    # time touches only that group; 8 bits closer than 4
    groups = {n: ws.rest_group(n) for n in names}
    assert set(groups.values()) == set(ws.REST_GROUPS), set(groups.values())
    for g in ws.REST_GROUPS:
        snap = ws.round_rest(m, "rtn", only=(g,), fmt=ws.FMTS["all4"])
        assert set(snap) == {n for n in names if groups[n] == g}, g
        for n, p in m.named_parameters():
            assert torch.equal(p, ref[n]) == (n not in snap or not ref[
                n].any()), (g, n)
        ws.unround_rest(m, snap)
    e8 = 0.0
    snap = ws.round_rest(m, "rtn", bits=8, fmt=ws.FMTS["all4"])
    for n, p in m.named_parameters():
        if n in names:
            e8 += float((p.detach() - ref[n]).pow(2).sum())
    ws.unround_rest(m, snap)
    assert e8 < errs["rtn"] / 100, (e8, errs["rtn"])
    # the format after the diagnosis (FMT): conv kernels untouched, stage-2
    # tables and head scorers on an 8-bit grid, the rest on a 4-bit grid
    gb = ws.rest_bits()
    snap = ws.round_rest(m, "rtn")
    nb = {4: 0, 8: 0, 16: 0}
    for n, p in m.named_parameters():
        if n not in names:
            continue
        b = gb(groups[n])
        nb[b] += 1
        if b == 16:
            assert n not in snap and torch.equal(p, ref[n]), n
            continue
        v = p.detach().view(-1, 128)
        assert torch.allclose(rd.quant(v, "rtn", b), v, rtol=0,
                              atol=1e-6), (n, b)
        lv = max(len(torch.unique(r)) for r in v[:32])
        assert lv <= 2 ** b - 1 and (b == 8 or lv <= 15), (n, b, lv)
    ws.unround_rest(m, snap)
    assert nb[4] and nb[8] and nb[16], nb
    # pieces per token: (4, 4) == the default; more parents / pieces read
    # more pieces, all inside working sets of the same size
    ws.CONFIGS["_t44"] = dict(ws.CONFIGS["arm_q4"], top=(4, 4))
    try:
        base = picks_under(m, x, "arm_q4")
        same = picks_under(m, x, "_t44")
    finally:
        del ws.CONFIGS["_t44"]
    assert torch.equal(base[0], same[0])
    n0 = float((base[2][3] >= 0).sum(1).float().mean())
    used = {}
    for cfg, top in (("arm_q4_p8", 32), ("arm_q4_f8", 32),
                     ("arm_q4_p8f8", 64)):
        out, seen, picks, _, _ = picks_under(m, x, cfg)
        assert not torch.allclose(out, base[0]), cfg
        tk = base[4]
        pre = tk["pos"] < tk["plen"]
        for li, a in seen.items():
            # the first layer's set is the same; later layers pick from
            # hidden states that already differ, same set sizes
            if li == min(seen):
                assert torch.equal(a, base[1][li]), (cfg, li)
            assert torch.equal(a.sum(1)[pre], base[1][li].sum(1)[pre]), (
                cfg, li)
            p = picks[li]
            assert p.shape[1] == top, (cfg, p.shape)
            ok = p >= 0
            assert bool(a.gather(1, p.clamp_min(0).long())[ok].all()), cfg
        used[cfg] = float((picks[3] >= 0).sum(1).float().mean())
        assert used[cfg] > n0, (cfg, used[cfg], n0)
    # all full-attention heads: the full layer keeps every unit, the
    # linear layers stay at the arm's share
    def units_on(g, li):
        mod = ws.attn_units(m)[li][0]
        return (g[li].view(g[li].shape[0], mod.h_n, -1) > 0).any(-1)
    ga, gf = base[3], picks_under(m, x, "arm_q4_fa100")[3]
    assert not bool(units_on(ga, 3).all()) and bool(units_on(gf, 3).all())
    assert torch.equal(units_on(ga, 0), units_on(gf, 0))
    # the picker reads at most 256 prompt tokens, all of them with lp_cap
    x300 = torch.randint(10, 1000, (1, 300))
    p256 = picks_under(m, x300, "arm_q4", "loglik")[4]["plen"]
    pall = picks_under(m, x300, "arm_q4_lpall", "loglik")[4]["plen"]
    assert int(p256[0]) == 256 and int(pall[0]) == 284, (p256[0], pall[0])
    # expert pieces at the config's bits
    _, F_, _, w, H = ws.blocks(m)[0].experts.gu.shape
    picks = {li: torch.arange(12).view(12, 1) for li in range(4)}
    held = torch.randint(0, 50, (1, 12))
    b4 = ws.doc_bytes(m, picks, {}, held, 4)["doc_MB"]["pieces"]
    b3 = ws.doc_bytes(m, picks, {}, held, 4, bits=3)["doc_MB"]["pieces"]
    assert abs(b3 / b4 - ws.piece_bytes(H, w, 3) / ws.piece_bytes(H, w)
               ) < 1e-9 and b3 < b4, (b3, b4)
    print(f"9 ok: round_rest rounds {len(names)} tensors (all the download "
          f"counts at 4 bits besides expert pieces), undone exactly; clip "
          f"error {errs['clip']:.3e} <= rtn {errs['rtn']:.3e}; pieces per "
          f"token {n0:.1f} -> " + ", ".join(f"{k[7:]} {v:.1f}"
                                            for k, v in used.items())
          + " inside same-size sets; heads_full keeps every full-attention "
          "unit; picker prompt 256 vs 284 with lp_cap; 3-bit pieces "
          f"{b3 / b4:.3f} of 4-bit")


def teacher_logits(m, swap, x):
    swap()
    ws.qp.S.mode = "teacher"
    R.tok = None
    try:
        with torch.no_grad():
            return m(input_ids=x).logits
    finally:
        swap()
        ws.qp.S.mode = "student"


def check_mmlu_kl(m, tok):
    import torch.nn.functional as F
    a = types.SimpleNamespace(tiny=True, held_t=64)
    rows, answers, letters = ws.mmlu_rows(tok, a)
    lp = 16
    head = tok("The following are multiple choice questions",
               add_special_tokens=False)["input_ids"]
    assert len(rows) >= 2 and len(rows) == len(answers)
    n = 0
    for x, pos in zip(rows, answers):
        assert x.shape[1] <= 256 and x[0, :len(head)].tolist() == head
        assert pos and all(p >= lp for p, _ in pos)
        for p, g in pos:
            assert int(x[0, p + 1]) == int(letters[g]), (p, g)
            assert tok.decode(x[0, :p + 1]).endswith("\nAnswer:")
            n += 1
    swap = ws.make_swap(m, ws.trainable(m), qat=True)
    mm = (rows, answers, letters)
    real = ws.pair_logits

    def same(model, sw, x, cfg, a_, lp_):
        tl, _ = real(model, sw, x, cfg, a_, lp_)
        return tl, tl.clone()
    ws.pair_logits = same
    try:
        z = ws.mmlu_kl(m, swap, mm, "arm", a, "cpu")
    finally:
        ws.pair_logits = real
    assert max(z["mmlu_kl"], z["mmlu_ans_kl"], z["mmlu_ans_kl4"]) < 1e-6, z
    assert z["mmlu_ans_agree"] == 1, z
    assert z["mmlu_ans_acc"] == z["mmlu_ans_acc_teacher"], z
    assert z["mmlu_n_ans"] == n and z["mmlu_n_rows"] == len(rows), z
    r = ws.mmlu_kl(m, swap, mm, "arm", a, "cpu")
    k_full = k4 = 0.0
    ok = 0
    with torch.no_grad():
        for x, pos in zip(rows, answers):
            tl, sl = real(m, swap, x, "arm", a, lp)
            p = [q for q, _ in pos]
            lt = torch.log_softmax(tl[0, p].float(), -1)
            ls = torch.log_softmax(sl[0, p].float(), -1)
            k_full += float(F.kl_div(ls, lt, log_target=True,
                                     reduction="sum"))
            lt4 = torch.log_softmax(tl[0, p][:, letters].float(), -1)
            ls4 = torch.log_softmax(sl[0, p][:, letters].float(), -1)
            k4 += float(F.kl_div(ls4, lt4, log_target=True,
                                 reduction="sum"))
            ok += sum(int(ls4[i].argmax()) == g
                      for i, (_, g) in enumerate(pos))
    for got, want in ((r["mmlu_ans_kl"], k_full / n),
                      (r["mmlu_ans_kl4"], k4 / n)):
        assert abs(got - want) <= 1e-4 * want + 1e-7, (got, want)
    assert r["mmlu_ans_acc"] == ok / n, (r["mmlu_ans_acc"], ok / n)
    assert r["mmlu_kl"] > 0 and r["mmlu_ans_kl"] > 0, r
    print(f"13 ok: MMLU-style rows ({len(rows)} rows, {n} answers): each "
          f"scored position precedes its answer letter; student = teacher "
          f"gives KL 0; answer KL {r['mmlu_ans_kl']:.5f} and 4-letter KL "
          f"{r['mmlu_ans_kl4']:.5f} == direct")


def check_training_arms(m, x):
    params = ws.trainable(m)
    swap = ws.make_swap(m, params, qat=True)
    names = {n for n, _ in ws.rest_weights(m)}
    assert any("embed_tokens" in n for n in names)
    ref = {n: p.detach().clone() for n, p in m.named_parameters()}
    t0 = teacher_logits(m, swap, x)
    qat = ws.QAT(m)
    gb = ws.rest_bits()
    qat.round()
    try:
        for n, p in m.named_parameters():
            b = gb(ws.rest_group(n)) if n in names else 16
            if b < 16:          # the format: 8-bit tables / scorers, 4 rest
                v = p.detach().view(-1, 128)   # == the benchmarks' rounding
                want = ws.rd.quant(ref[n].view(-1, 128), qat.method, b)
                assert torch.equal(v, want), (n, b)
            else:               # conv kernels and non-rest weights
                assert torch.equal(p, ref[n]), n
        t1 = teacher_logits(m, swap, x)
        rounded = {n: p.detach().clone() for n, p in m.named_parameters()}
    finally:
        qat.restore()
    for n, p in m.named_parameters():
        assert torch.equal(p, ref[n]), n
    assert torch.equal(t0, t1), float((t0 - t1).abs().max())
    # straight through: a training step in the window == a step with the
    # rounded weights put in by hand (same gradient, at the rounded point)
    for _, p, _ in params:
        p.requires_grad_(True)
    docs = torch.zeros_like(x)
    docs[1, 30:] = 1
    old_target, old_plens = dict(ws.TARGET), ws.PLENS
    ws.TARGET.update(W=64, grow=8, win=16)
    ws.PLENS = (16,)

    def grads(in_window, rounded_by_hand=True):
        for _, p, _ in params:
            p.grad = None
        if in_window:
            qat.round()
        elif rounded_by_hand:
            with torch.no_grad():
                for n, p in m.named_parameters():
                    if n in names:
                        p.copy_(rounded[n])
        try:
            ws.train_step(m, swap, x, docs, 1, 0.02, random.Random(5))
        finally:
            if in_window:
                qat.restore()
            else:
                with torch.no_grad():
                    for n, p in m.named_parameters():
                        p.copy_(ref[n])
        return {n: p.grad.clone() for n, p, _ in params
                if p.grad is not None}
    try:
        ga, gb = grads(True), grads(False)
        gu = grads(False, rounded_by_hand=False)         # no rounding
    finally:
        ws.TARGET.update(old_target)
        ws.PLENS = old_plens
    assert ga.keys() == gb.keys() == gu.keys() and len(ga) > 10

    def gap(g, h):
        return max(float((g[n] - h[n]).abs().max())
                   / (float(h[n].abs().max()) + 1e-12) for n in g)
    # float noise of 4 CPU threads (check 6: ~2e-5) vs the unrounded step
    worst, off = gap(ga, gb), gap(ga, gu)
    assert worst < 1e-3 and off > 20 * worst, (worst, off)
    assert qat.method == "clip"
    print(f"10 ok: QAT rounds {len(qat.ps)} tensors (the format, clip) in the "
          f"update window, "
          f"teacher logits unchanged (embedding and output head swapped "
          f"too), weights restored exactly, gradient == the step at the "
          f"rounded weights (worst {worst:.1e}; unrounded step {off:.1e})")
    # trainable piece copies
    g = torch.Generator().manual_seed(9)
    rows = [torch.randint(10, 1000, (2, 64), generator=g) for _ in range(2)]
    ids = ws.count_pieces(m, rows, 4)
    bl = ws.blocks(m)
    n_old = bl[0].E * ws.FINE
    assert ids.shape == (len(bl), 4) and int(ids.max()) < n_old
    assert all(len(torch.unique(r)) == 4 for r in ids)
    tk = tw.restricted_tok(2, 64, torch.zeros(2, 64, dtype=torch.long), 16)

    def student(fq):
        """fq: pieces rounded on the fly (training, held-out); else the
        benchmarks' way: old pieces rounded in place first"""
        saved = [(b.experts.gu.data.clone(), b.experts.dn.data.clone())
                 for b in bl]
        if not fq:
            ws.round_all(m, 4, None)
        R.fq, R.bits = fq, 4
        try:
            return tw.run_restricted(m, x, tk)[0]
        finally:
            R.fq = False
            for b, (gu, dn) in zip(bl, saved):
                b.experts.gu.data.copy_(gu)
                b.experts.dn.data.copy_(dn)
    outs = {fq: student(fq) for fq in (True, False)}
    t0 = teacher_logits(m, swap, x)
    ws.add_train_pieces(m, ids)
    try:
        for fq in (True, False):
            o = student(fq)
            assert torch.equal(o, outs[fq]), (fq, float(
                (o - outs[fq]).abs().max()))
        tn = {n for n, _, _ in ws.trainable(m)}
        assert {f"{i}.tp_gu" for i in range(len(bl))} <= tn
        assert not any("tp_" in n for n in {n for n, _ in ws.rest_weights(m)})
        with torch.no_grad():
            for b in bl:
                b.tp_gu.add_(torch.randn_like(b.tp_gu) * 0.05)
        assert not torch.allclose(student(True), outs[True])
        assert torch.equal(teacher_logits(m, swap, x), t0)
        params = ws.trainable(m)
        for _, p, _ in params:
            p.requires_grad_(True)
        for _, p, _ in params:
            p.grad = None
        ws.TARGET.update(W=64, grow=8, win=16)
        ws.PLENS = (16,)
        try:
            ws.train_step(m, ws.make_swap(m, params), x, docs, 1, 0.02,
                          random.Random(5))
        finally:
            ws.TARGET.update(old_target)
            ws.PLENS = old_plens
        reached = sum(b.tp_gu.grad is not None and bool(b.tp_gu.grad.any())
                      for b in bl)
        assert reached == len(bl), reached
    finally:
        for b in bl:
            for k in ("tp_gu", "tp_dn", "tp_map"):
                if hasattr(b, k):
                    delattr(b, k)
    print(f"10 ok: trainable copies of the 4 most used pieces per layer: "
          f"student unchanged at the start (rounded on the fly and not), "
          f"gradients in all {reached} layers, the teacher never reads them")


def n_hooks(m):
    return sum(len(mod._forward_hooks) + len(mod._forward_pre_hooks)
               for mod in m.modules())


def check_gptq(m):
    import torch.nn as nn
    names = dict(ws.rest_weights(m))
    gb = ws.rest_bits(ws.FMT)
    want = {n for n in names if gb(ws.rest_group(n)) < 16}
    lin = {id(mod.weight): mod for mod in m.modules()
           if isinstance(mod, nn.Linear)}
    tgt = {n for n in want if id(names[n]) in lin
           and ws.rest_group(n) in ws.GPTQ_GROUPS}
    assert any(ws.rest_group(n) == "head" for n in tgt)
    assert {ws.rest_group(n) for n in tgt} == set(ws.GPTQ_GROUPS), tgt
    ref = {n: p.detach().clone() for n, p in m.named_parameters()}
    plain = ws.round_rest(m, "clip", fmt=ws.FMT)
    assert set(plain) == want
    after_plain = {n: names[n].detach().clone() for n in want}
    ws.unround_rest(m, plain)
    g = torch.Generator().manual_seed(11)
    rows = [torch.randint(10, 1000, (1, 64), generator=g) for _ in range(3)]
    ctx = lambda: ws.Config("arm", "held", True, lp=16)    # noqa: E731
    layers = list(m.model.layers)
    per_layer = [[mod for mod in ly.modules() if isinstance(mod, nn.Linear)
                  and id(mod.weight) in {id(names[n]) for n in tgt}]
                 for ly in layers]
    calls = []
    orig = gq.collect

    def spy(model, rows_, mods, stop_at=None, ctx=None):
        calls.append(([all(not torch.equal(mod.weight, ref[nm])
                           for mod in per_layer[j]
                           for nm, p in names.items() if p is mod.weight)
                       for j in range(len(layers))], stop_at))
        return orig(model, rows_, mods, stop_at=stop_at, ctx=ctx)
    hooks = n_hooks(m)
    gq.collect = spy
    try:
        snap, st = ws.gptq_rest(m, rows, ctx, "clip", ws.FMT)
    finally:
        gq.collect = orig
    assert n_hooks(m) == hooks
    assert set(snap) == want, set(snap) ^ want
    # layer order: layer i's inputs after layers < i are rounded, i and
    # later not yet; the head's after all of them
    for i, (done, stop) in enumerate(calls[:-1]):
        assert stop is layers[i], i
        assert done == [True] * i + [False] * (len(layers) - i), (i, done)
    assert calls[-1][1] is None and all(calls[-1][0]), calls[-1]
    for n in want:
        p = names[n].detach()
        if n not in tgt:
            assert torch.equal(p, after_plain[n]), n
            continue
        k = p.shape[1]
        v = p.reshape(p.shape[0], -1, min(k, 128))
        assert max(len(torch.unique(r)) for r in v.reshape(
            -1, v.shape[-1])[:64]) <= 15, n
        assert not torch.equal(p, ref[n]), n
    moved = sum(not torch.equal(names[n], after_plain[n]) for n in tgt)
    assert moved == len(tgt), (moved, len(tgt))
    assert st["vs_plain"] < 1.0, st
    assert len(st["per_layer"]) == len(layers) and None not in st[
        "per_layer"] and st["head"] is not None, st
    ws.unround_rest(m, snap)
    for n, p in m.named_parameters():
        assert torch.equal(p, ref[n]), n
    # the working set reaches the inputs: a document's dropped head units
    # give its out-projection zero input columns
    u = ws.attn_units(m)[-1]
    H = gq.collect(m, rows[:1], [u[1]], stop_at=layers[-1], ctx=ctx)[u[1]]
    dead = int((torch.diag(H) == 0).sum())
    assert dead > 0 and dead % ws.PIECE_W == 0, dead
    print(f"11 ok: GPTQ rounds the {len(want)} tensors round_rest rounds "
          f"({len(tgt)} linear by GPTQ, the rest identical), on the grid, "
          f"output error {st['vs_plain']:.3f} of plain clip; {len(calls)} "
          f"passes in layer order; {dead} zero input columns in the last "
          f"layer's projection (dropped units); hooks removed, undone exactly")


def check_piece_method(m, x):
    ex = [(b.experts.gu.data.clone(), b.experts.dn.data.clone())
          for b in ws.blocks(m)]
    gaps = {}
    for cfg in ("qf_rtn", "qf_clip", "qf_clip_prtn"):
        c = ws.CONFIGS[cfg]
        method = c.get("pieces") or ws.piece_method(c["q4"])
        R.pmethod, R.bits, R.fq = method, 4, True
        try:
            with torch.no_grad(), ws.Config(cfg, "held", True, lp=16):
                fly = m(input_ids=x).logits
        finally:
            R.fq, R.pmethod = False, "rtn"
        ws.round_all(m, 4, None, method)
        try:
            with torch.no_grad(), ws.Config(cfg, "held", True, lp=16):
                placed = m(input_ids=x).logits
        finally:
            for b, (g, d) in zip(ws.blocks(m), ex):
                b.experts.gu.data.copy_(g)
                b.experts.dn.data.copy_(d)
        assert torch.allclose(fly, placed, rtol=0, atol=1e-5), (
            cfg, float((fly - placed).abs().max()))
        gaps[cfg] = float((fly - placed).abs().max())
        if method == "clip":
            # and plain rounding on the fly would not match
            R.bits, R.fq = 4, True
            try:
                with torch.no_grad(), ws.Config(cfg, "held", True, lp=16):
                    plain = m(input_ids=x).logits
            finally:
                R.fq = False
            assert float((plain - placed).abs().max()) > 1e-3
    assert ws.CONFIGS["qf_clip_prtn"]["pieces"] == "rtn"
    print(f"12 ok: held-out pieces == benchmark pieces, plain (max diff "
          f"{gaps['qf_rtn']:.1e}), clip ({gaps['qf_clip']:.1e}) and clip "
          f"rest + plain pieces ({gaps['qf_clip_prtn']:.1e}); plain "
          f"on-the-fly rounding differs from clip in place")


def main():
    m, tok, x, ref, _ = tw.setup()
    check_gates(m, x)
    check_pieces_never_read(m, x)
    check_bytes(m)
    check_split(m, x)
    check_vocab()
    check_load(m)
    check_grads(m, x)
    check_test_everything(m, x)
    check_training_arms(m, x)
    check_gptq(m)
    check_piece_method(m, x)
    check_mmlu_kl(m, tok)
    with tempfile.TemporaryDirectory() as d:
        check_end_to_end(d)
    print("all checks passed")


if __name__ == "__main__":
    main()
