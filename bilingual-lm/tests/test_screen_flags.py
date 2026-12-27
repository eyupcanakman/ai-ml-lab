"""2026-10-11 stability/untie screen flags: adding 2*sigmoid attention gates
to a trained model and untying its output matrix both leave the model's
outputs unchanged at step 0; a plain sigmoid gate would halve attention.

2026-10-12 corpus6-run flags, run end to end through main() on CPU with a
tiny synthetic tokenizer: --mtp 0 on a checkpoint with branches, the
--stochastok-extra step layout, --z-loss without branches, and the
flat-main-line + cooldown-branch lr plan.

2026-10-12 architecture screens (C6_SCR_*): every queued arm run through
main() on CPU from the REAL 4-epoch checkpoint with its exact queue flags
(CUDA-only speed flags dropped, tiny batch): head-A logits at step 0 equal
the loaded model's (all but doc-mask), a few steps train, and the saved
checkpoint rebuilds through test_token_model.load_model. Plus: doc-mask
cuts every path across a separator, upcycled experts start identical and
diverge, the grouped expert kernel matches the split path, and the
character CNN's size and cost.

2026-10-13 --sampler shuffle: one pass reads every window exactly once,
each pass has its own order and offset, an auto-resumed run (also with
--stochastok-extra and with --mix2) repeats the uninterrupted run's
batches, and --stochastok-extra leaves the plain batches unchanged."""
import contextlib
import importlib.util
import io
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import build_token_model as btm
from build_token_model import TokenModel


def make(**kw):
    torch.manual_seed(0)
    m = TokenModel(64, 32, 32, 64, slots=2, blocks=2, block_heads=4, dq=8,
                   ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                   tie=True, qk_norm=True, vres=True, final_norm=True,
                   mtp=2, init_scale=0.02, **kw)
    with torch.no_grad():                   # a "trained" final norm
        m.fnorm.weight.uniform_(0.3, 1.5)
        m.fnorm.bias.uniform_(-0.5, 0.5)
    return m.eval()


X = torch.randint(0, 64, (2, 24))


def logits(m):
    with torch.no_grad():
        return m(X)


def test_gate_x2_added_on_load_is_identity():
    old = make()
    new = make(attn_gate=True, attn_gate_x2=True)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert missing and all(".gate." in k for k in missing) and not unexpected
    assert torch.allclose(logits(new), logits(old), atol=1e-5)
    half = make(attn_gate=True)             # plain sigmoid: 0.5 at start
    half.load_state_dict(old.state_dict(), strict=False)
    assert not torch.allclose(logits(half), logits(old), atol=1e-3)


def test_gate_heads_added_on_load_is_identity():
    old = make()
    new = make(attn_gate=True, attn_gate_x2=True, attn_gate_heads=True)
    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
    assert missing and all(".gate." in k for k in missing) and not unexpected
    g = new.blocks[0].gate
    assert g.weight.shape == (4, 32)        # one value per head, not H x H
    assert torch.allclose(logits(new), logits(old), atol=1e-5)
    # a gate at ~0 for head 2 silences exactly that head's slice (8 wide)
    b = new.blocks[0]
    x = torch.randn(2, 24, 32)
    with torch.no_grad():
        base, _ = b.attn(b.n1(x))
        g.bias[2] = -30.0
        off, _ = b.attn(b.n1(x))
    assert off[..., 16:24].abs().max() < 1e-6
    assert torch.allclose(off[..., :16], base[..., :16], atol=1e-6)
    assert torch.allclose(off[..., 24:], base[..., 24:], atol=1e-6)


def test_untie_is_identity_then_independent():
    m = make()
    ref = logits(m)
    m.fc2.weight = nn.Parameter(m.emb.weight.detach().clone())
    m.fc2.bias = nn.Parameter(torch.zeros(m.fc2.out_features))
    assert m.fc2.weight is not m.emb.weight
    assert torch.allclose(logits(m), ref, atol=1e-6)
    with torch.no_grad():
        m.fc2.weight.add_(0.1)
    assert not torch.equal(m.emb.weight, m.fc2.weight)
    # the untied model saves as a standard untied checkpoint
    sd = m.state_dict()
    torch.manual_seed(0)
    u = TokenModel(64, 32, 32, 64, slots=2, blocks=2, block_heads=4, dq=8,
                   ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                   tie=False, qk_norm=True, vres=True, final_norm=True,
                   mtp=2, init_scale=0.02).eval()
    u.load_state_dict(sd)                   # strict: every key matches
    assert torch.allclose(logits(u), logits(m), atol=1e-6)


# ---- 2026-10-12: end-to-end runs of main() on a tiny synthetic corpus

TMP = Path(tempfile.mkdtemp(prefix="screen_flags_"))


def corpus():
    """64-token vocab: separator, 26 letters, 37 merges of earlier tokens
    (so StochasTok has something to split). Returns the --data prefix."""
    pre = TMP / "tok64"
    if not (TMP / "tok64_meta.json").exists():
        rng = np.random.default_rng(0)
        itos = ["\x00"] + [chr(97 + i) for i in range(26)]
        merges = []
        for nid in range(27, 64):
            a, b = (int(v) for v in rng.integers(1, nid, 2))
            merges.append([[a, b], nid])
            itos.append(itos[a] + itos[b])
        json.dump({"itos": itos, "merges": merges},
                  open(f"{pre}_meta.json", "w"))
        np.save(f"{pre}_train.npy", rng.integers(0, 64, 20000).astype(np.uint16))
        np.save(f"{pre}_val.npy", rng.integers(0, 64, 3000).astype(np.uint16))
    return str(pre)


BASE = ("--device cpu --hidden 32 --blocks 2 --block-heads 4 --dq 8 "
        "--ff-mult 2 --swiglu --tie --final-norm --qk-norm --win 96 "
        "--slots 2 --batch-windows 4 --lr 0.003 --warmup 5 --ruler10 off "
        "--eval-chars 2000 --seed 0").split()


def run(flags, hook=None):
    """main() with BASE + flags; returns its stdout. hook: btm.STEP_HOOK."""
    btm.STEP_HOOK, old = hook, sys.argv
    sys.argv = ["build_token_model.py", "--data", corpus()] + BASE + flags
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            btm.main()
    finally:
        sys.argv, btm.STEP_HOOK = old, None
    return buf.getvalue()


def recorder():
    """A STEP_HOOK that keeps every step's (gstep, lr, x, lab[0], extra)."""
    rec = []

    def hook(gstep, lr, x, lab, extra, model):
        rec.append((gstep, lr, x.clone(), lab[0].clone(), extra))
    return rec, hook


def mtp3_checkpoint():
    """A checkpoint WITH 3 trained chained heads (6 steps of --mtp 3)."""
    ck = TMP / "mtp3.pt"
    if not ck.exists():
        run(["--mtp", "3", "--steps", "5", "--out", str(ck)])
    return str(ck)


XF = torch.randint(0, 64, (3, 16), generator=torch.Generator().manual_seed(1))


def test_drop_branches_on_load_keeps_head_a():
    ck = torch.load(mtp3_checkpoint(), weights_only=True)
    br = {k: v for k, v in ck["model"].items() if k.startswith("mtp.")}
    assert br and any(v.abs().sum() > 0 for k, v in br.items()
                      if ".nxt." in k)              # the branches trained
    got = {}

    def logits_at_step0(tag):
        def hook(gstep, model, **_):
            if gstep == 0:                          # before any update
                with torch.no_grad():
                    got[tag] = (model(XF), sum(p.numel()
                                               for p in model.parameters()))
        return hook
    out0 = run(["--init-from", mtp3_checkpoint(), "--mtp", "0", "--ema",
                "0.99", "--steps", "0", "--out", str(TMP / "d0.pt")],
               logits_at_step0("mtp0"))
    out3 = run(["--init-from", mtp3_checkpoint(), "--mtp", "3", "--steps",
                "0", "--out", str(TMP / "d3.pt")], logits_at_step0("mtp3"))
    n_br = sum(v.numel() for v in br.values())
    assert (f"{len(br)} branch tensors, {n_br:,} params; optimizer state "
            "and EMA start fresh") in out0, out0
    assert "optimiser state resumed" not in out0
    assert "optimiser state resumed" in out3       # same shape: carried
    assert torch.equal(got["mtp0"][0], got["mtp3"][0])
    assert got["mtp3"][1] - got["mtp0"][1] == n_br
    # --fresh-opt on top changes nothing: still one fresh start, one message
    outf = run(["--init-from", mtp3_checkpoint(), "--mtp", "0",
                "--fresh-opt", "--steps", "0", "--out", str(TMP / "df.pt")])
    assert outf.count("start fresh") == 1, outf
    # the saved --mtp 0 model reloads strictly with no branches
    assert not any(k.startswith("mtp.") for k in
                   torch.load(TMP / "d0.pt", weights_only=True)["model"])
    print(f"drop: {len(br)} branch tensors / {n_br:,} params dropped, "
          f"head-A logits identical (max |diff| "
          f"{(got['mtp0'][0] - got['mtp3'][0]).abs().max().item():.1e})")


def test_extra_step_layout():
    # the planned corpus6 ratio on a run of ~850k plain steps
    P = 850_000
    E = round(0.0384 * P)
    N = P + E
    g = np.arange(N + 1, dtype=np.int64)
    before = (g * E + N // 2) // N
    assert all(btm.extras_before(int(i), N, E) == before[i]
               for i in (0, 1, 13, N // 2, N - 1, N))
    ex = np.nonzero(before[1:] > before[:-1])[0]   # the extra steps
    gaps = np.diff(ex)
    assert len(ex) == E and before[N] == E
    assert set(gaps) <= {N // E, N // E + 1}, set(gaps)
    assert ex[0] > 0 and ex[-1] < N - 1            # neither end
    # plain index of every plain step: 0, 1, 2, ... P-1 with no gap
    plain = np.setdiff1d(g[:N], ex)
    assert np.array_equal(plain - before[plain], np.arange(P))
    print(f"layout: {E:,} extra of {N:,} steps, gaps {sorted(map(int, set(gaps)))}, "
          f"first {ex[0]:,}, last {ex[-1]:,}")


SPLIT = ["--stochastok", "0.3", "--stochastok-extra", "0.25"]


def test_extra_steps_plain_data_unchanged():
    ref, h_ref = recorder()
    run(["--steps", "40", "--out", str(TMP / "ref.pt")], h_ref)
    ext, h_ext = recorder()
    out = run(["--steps", "40", "--out", str(TMP / "ext.pt")] + SPLIT, h_ext)
    assert "40 plain + 10 split-input steps = 50 global steps" in out, out
    assert [r[0] for r in ext] == list(range(51))  # steps 0..50 inclusive
    plain = [r for r in ext if not r[4]]
    extra = [r for r in ext if r[4]]
    assert len(extra) == 10 and len(plain) == len(ref) == 41
    for a, b in zip(plain, ref):                   # same windows, same order
        assert torch.equal(a[2], b[2]) and torch.equal(a[3], b[3])
    # split only on the extra steps: their non-final pieces carry no loss,
    # plain steps score every position
    assert all((r[3] == -100).any() for r in extra)
    assert not any((r[3] == -100).any() for r in plain)
    # lr / warmup / eval cadence follow the 50-step total: same as a plain
    # 50-step run
    r50, h50 = recorder()
    out50 = run(["--steps", "50", "--out", str(TMP / "r50.pt")], h50)
    assert [r[1] for r in ext] == [r[1] for r in r50]
    evs = lambda o: [l.split()[1] for l in o.splitlines()
                     if l.startswith("step ")]
    assert evs(out) == evs(out50), (evs(out), evs(out50))
    print(f"extra: steps {[r[0] for r in extra]} split; 41 plain batches "
          f"identical to the run without the flag; evals at {evs(out)}")


def test_extra_steps_resume_reproduces():
    flags = ["--steps", "40", "--save-every", "10", "--auto-resume"] + SPLIT
    full, h_full = recorder()
    run(flags + ["--out", str(TMP / "full.pt")], h_full)

    class Died(Exception):
        pass

    def die(gstep, **_):
        if gstep == 27:                            # .part holds gstep 21
            raise Died
    try:
        run(flags + ["--out", str(TMP / "cut.pt")], die)
        raise AssertionError("the run should have died")
    except Died:
        pass
    assert (TMP / "cut.pt.part").exists()
    res, h_res = recorder()
    out = run(flags + ["--out", str(TMP / "cut.pt")], h_res)
    assert "auto-resume from" in out and "global step 21" in out, out
    assert [r[0] for r in res] == list(range(21, 51))
    for a, b in zip(res, full[21:]):
        assert a[0] == b[0] and a[4] == b[4] and a[1] == b[1]
        assert torch.equal(a[2], b[2]) and torch.equal(a[3], b[3])
    print(f"resume: gsteps 21-50 identical decisions/batches/lr, extra at "
          f"{[r[0] for r in res if r[4]]}")


# ---- 2026-10-13: --sampler shuffle (every window once per pass)

SHUF = ["--sampler", "shuffle"]


def train_ids():
    return torch.from_numpy(np.load(f"{corpus()}_train.npy").astype(np.int64))


def test_shuffle_pass_covers_every_window_once():
    ids = train_ids()
    N, T, B = len(ids), 96, 4                      # BASE: --win 96, 4/step
    for K in (0, 3):
        sp = btm.ShuffledPasses(N, T, K, B, seed=0)
        n = sp.n
        for p in (0, 1, 2):
            off, _ = sp.layout(p)
            st = sp.unit_starts(p * n, n)
            # every window of the pass exactly once: the starts are the
            # n distinct multiples of T past the offset
            assert torch.equal(st.sort().values, off + T * torch.arange(n))
            cover = torch.zeros(N, dtype=torch.int64)
            for s in st.tolist():
                cover[s:s + T] += 1                # input positions
            assert cover.max() == 1 and cover[off:off + n * T].min() == 1
            assert off < T and N - (off + n * T) < 2 * T + K
            assert int(st.max()) + T + K + 1 <= N  # every read fits
    # the step view: units B*s .. B*s + B - 1, a step straddling passes
    # takes the tail of one and the head of the next
    sp = btm.ShuffledPasses(N, T, 0, B, seed=0)
    assert sp.n == 207 and sp.n % B == 3
    allst = torch.cat([sp.starts(s, "cpu") for s in range(104)])  # 416 units
    assert torch.equal(allst, sp.unit_starts(0, 416))
    assert torch.equal(allst[207:414], sp.unit_starts(207, 207))
    # through main(): each step's inputs are exactly those windows
    rec, h = recorder()
    out = run(["--steps", "60", "--out", str(TMP / "sh.pt")] + SHUF, h)
    assert ("sampler shuffle: 207 windows of 96 per pass = 19,872 tokens"
            in out and "51.75 steps per pass" in out), out
    assert ("WARNING sampler shuffle: plain steps 0..60 = 1.1787 passes: "
            "pass 1 is cut after 37 of 207 windows") in out, out
    for g, _, x, y, _ in rec:
        s1 = sp.starts(g, "cpu")
        r = s1[:, None] + torch.arange(96)
        assert torch.equal(x, ids[r]) and torch.equal(y, ids[r + 1])
    # the run's first 207 windows = pass 0 = every window once
    rows = torch.cat([r[2] for r in rec])[:207]
    off0 = sp.layout(0)[0]
    want = ids[off0:off0 + 207 * 96].view(207, 96)
    assert len(rows.unique(dim=0)) == 207
    assert torch.equal(rows.unique(dim=0), want.unique(dim=0))
    print(f"shuffle: 207 windows/pass, each exactly once (K 0 and 3, passes "
          f"0-2), uncovered head {off0} + tail {N - off0 - 207 * 96} tokens; "
          f"61 main() batches match the sampler")


def test_shuffle_passes_differ():
    N = len(train_ids())
    a = btm.ShuffledPasses(N, 96, 0, 4, seed=0)
    b = btm.ShuffledPasses(N, 96, 0, 4, seed=0)
    (o0, p0), (o1, p1) = a.layout(0), a.layout(1)
    assert not torch.equal(p0, p1) and o0 != o1, (o0, o1)
    assert b.layout(1)[0] == o1 and torch.equal(b.layout(1)[1], p1)
    c = btm.ShuffledPasses(N, 96, 0, 4, seed=1)
    assert not torch.equal(c.layout(0)[1], p0)
    # over 20 passes the offsets move around (not stuck on one boundary)
    offs = {a.layout(p)[0] for p in range(20)}
    assert len(offs) >= 10, offs
    # --sampler-pass 1: the run starts where a pass-0 run's pass 1 starts
    rec, h = recorder()
    run(["--steps", "3", "--out", str(TMP / "sp1.pt"), "--sampler-pass",
         "1"] + SHUF, h)
    ids = train_ids()
    r = a.unit_starts(207, 4)[:, None] + torch.arange(96)
    assert torch.equal(rec[0][2], ids[r])
    print(f"passes: offsets {o0} / {o1}, permutations differ "
          f"({(p0 != p1).float().mean():.0%} of slots), {len(offs)} distinct "
          f"offsets in 20 passes; --sampler-pass 1 starts at pass 1")


def resume_matches(flags, tag, die_at, part_at, hook_extra=None):
    """run flags whole, then killed at gstep die_at and auto-resumed:
    every resumed step's batch equals the whole run's"""
    full, h_full = recorder()
    run(flags + ["--out", str(TMP / f"{tag}_full.pt")], h_full)

    class Died(Exception):
        pass

    def die(gstep, **_):
        if gstep == die_at:
            raise Died
    try:
        run(flags + ["--out", str(TMP / f"{tag}_cut.pt")], die)
        raise AssertionError("the run should have died")
    except Died:
        pass
    res, h_res = recorder()
    out = run(flags + ["--out", str(TMP / f"{tag}_cut.pt")], h_res)
    assert f"global step {part_at}" in out, out
    assert [r[0] for r in res] == [r[0] for r in full[part_at:]]
    for a, b in zip(res, full[part_at:]):
        assert a[0] == b[0] and a[4] == b[4] and a[1] == b[1]
        assert torch.equal(a[2], b[2]) and torch.equal(a[3], b[3])
    return full, res, out


def test_shuffle_resume_reproduces():
    # killed at 47, .part holds 41; the resumed steps cross into pass 1
    # (plain step 51)
    flags = ["--steps", "60", "--save-every", "10", "--auto-resume"] + SHUF
    _, res, out = resume_matches(flags, "shr", 47, 41)
    assert "sampler shuffle continues at plain step 41" in out, out
    # and with --stochastok-extra (plain index = gstep - extras before it)
    _, res2, out2 = resume_matches(flags + SPLIT, "shx", 47, 41)
    ps = 41 - btm.extras_before(41, 75, 15)        # 60 plain + 15 extra
    assert f"continues at plain step {ps}" in out2, out2
    # --mix2: stream 2 still draws from the global RNG; its replay must
    # line up after a resume too (mix2 from plain step 30, half the batch)
    m2 = TMP / "mix2.npy"
    np.save(m2, np.random.default_rng(5).integers(0, 64, 5000)
            .astype(np.uint16))
    mflags = flags + ["--mix2", str(m2), "--mix2-frac", "0.5",
                      "--mix2-start", "0.5"]
    full3, res3, out3 = resume_matches(mflags, "shm", 47, 41)
    assert "fast-forwarded the window RNG" in out3, out3
    assert "(2 once --mix2 starts at plain step 30)" in out3, out3
    # stream 1 stays gapless across the switch: steps 30+ take 2 units each
    sp = btm.ShuffledPasses(len(train_ids()), 96, 0, 4, 0, k2=2,
                            mix2_from=30)
    assert [sp.first(s) for s in (29, 30, 31, 60)] == [116, 120, 122, 180]
    ids = train_ids()
    for g, _, x, _, _ in full3:
        r = sp.starts(g, "cpu")[:, None] + torch.arange(96)
        assert len(x) == 4 and torch.equal(x[:len(r)], ids[r])
    print(f"shuffle resume: steps 41-60 identical (plain, with "
          f"--stochastok-extra, with --mix2 across its start)")


def test_shuffle_extra_steps_plain_data_unchanged():
    ref, h_ref = recorder()
    run(["--steps", "60", "--out", str(TMP / "shref.pt")] + SHUF, h_ref)
    ext, h_ext = recorder()
    out = run(["--steps", "60", "--out", str(TMP / "shext.pt")] + SHUF
              + SPLIT, h_ext)
    assert "60 plain + 15 split-input steps" in out, out
    plain = [r for r in ext if not r[4]]
    assert len(plain) == len(ref) == 61
    for a, b in zip(plain, ref):
        assert torch.equal(a[2], b[2]) and torch.equal(a[3], b[3])
    # the default sampler is still the random one, and naming it changes
    # nothing
    d, h_d = recorder()
    run(["--steps", "8", "--out", str(TMP / "dflt.pt")], h_d)
    r_, h_r = recorder()
    out_r = run(["--steps", "8", "--out", str(TMP / "rnd.pt"), "--sampler",
                 "random"], h_r)
    assert "sampler shuffle" not in out_r
    assert all(torch.equal(a[2], b[2]) for a, b in zip(d, r_))
    assert not torch.equal(d[0][2], ref[0][2])
    print("shuffle + extra: 61 plain batches identical to the run without "
          "--stochastok-extra; default = --sampler random")


def test_z_loss_no_branches():
    # the plain loss: CE + z * mean(logZ^2), over the scored rows only
    torch.manual_seed(0)
    lg, yy = torch.randn(40, 64) * 3, torch.randint(0, 64, (40,))
    lse = torch.logsumexp(lg, -1)
    ref = F.cross_entropy(lg, yy) + 1e-4 * lse.pow(2).mean()
    assert torch.allclose(btm.ce_z(lg, yy, 1e-4), ref, atol=1e-6)
    yy[::3] = -100                                 # Liger's rule: no z there
    keep = yy != -100
    ref = F.cross_entropy(lg, yy) + 1e-4 * lse[keep].pow(2).mean()
    assert torch.allclose(btm.ce_z(lg, yy, 1e-4), ref, atol=1e-6)
    # end to end with --mtp 0: train/tok at step 0 = CE + 1e-4 * mean(logZ^2)
    seen = {}

    def hook(gstep, x, lab, model, **_):
        if gstep == 0:
            with torch.no_grad():
                l = model(x).float().reshape(-1, 64)
                y = lab[0].reshape(-1)
                seen["ce"] = F.cross_entropy(l, y).item()
                seen["z"] = 1e-4 * torch.logsumexp(l, -1).pow(2).mean().item()
    out = run(["--init-from", mtp3_checkpoint(), "--mtp", "0", "--z-loss",
               "1e-4", "--steps", "0", "--out", str(TMP / "z.pt")], hook)
    line = next(l for l in out.splitlines() if l.startswith("step      0"))
    tt = float(line.split("train/tok")[1].split()[0])
    assert abs(tt - (seen["ce"] + seen["z"])) < 6e-5, (tt, seen)
    assert abs(tt - seen["ce"]) > 1e-3             # the z term is in there
    diag = [l for l in out.splitlines() if l.startswith("diag final-norm")]
    assert diag and all("head A log Z mean" in l and "z-loss term" in l
                        for l in diag), out
    print(f"z-loss: train/tok {tt:.4f} = CE {seen['ce']:.4f} + z "
          f"{seen['z']:.4f}; {diag[0]}")


def test_flat_main_line_then_cooldown_branch():
    # MAIN LINE: --sched wsd --decay-frac 0: warmup from ~0, then flat
    main, h_main = recorder()
    run(["--init-from", mtp3_checkpoint(), "--mtp", "0", "--lr", "3e-4",
         "--sched", "wsd", "--decay-frac", "0", "--warmup", "5", "--ema",
         "0.99", "--steps", "30", "--out", str(TMP / "main.pt")], h_main)
    lr = [r[1] for r in main]
    assert np.allclose(lr[:5], [3e-4 * (i + 1) / 5 for i in range(5)])
    assert all(v == 3e-4 for v in lr[5:30])
    assert lr[30] == 0.0      # the loop's closing step (gstep == total)
    # COOLDOWN BRANCH from the main line's final checkpoint: no warmup,
    # linear 3e-4 -> 0 over its own 10 steps, Adam moments + EMA carried
    br, h_br = recorder()
    out = run(["--init-from", str(TMP / "main.pt"), "--mtp", "0", "--lr",
               "3e-4", "--sched", "wsd", "--decay-frac", "1", "--warmup",
               "0", "--ema", "0.99", "--steps", "10", "--seed", "1",
               "--out", str(TMP / "cool.pt")], h_br)
    blr = [r[1] for r in br]
    assert blr[0] == 3e-4 and blr[-1] == 0.0
    assert np.allclose(blr, [3e-4 * (10 - i) / 10 for i in range(11)])
    assert "optimiser state resumed" in out and "ema resumed (31" in out, out
    mk = torch.load(TMP / "main.pt", weights_only=True)
    ck = torch.load(TMP / "cool.pt", weights_only=True)
    st = lambda c: {int(v["step"]) for v in c["opt"]["state"].values()}
    assert st(mk) == {31} and st(ck) == {42}       # 31 + 11 Adam steps
    assert ck["ema"]["n"] == 42
    # windows: --seed 1 draws a stream independent of the main line's start
    assert not torch.equal(br[0][2], main[0][2])
    print("lr main " + " ".join(f"{g}:{lr[g]:.6f}" for g in (0, 4, 5, 29, 30))
          + " | cooldown " + " ".join(f"{g}:{blr[g]:.6f}"
                                      for g in (0, 1, 5, 9, 10))
          + " | Adam step 31 -> 42, EMA n 31 -> 42")


# ---- 2026-10-12: the C6_SCR architecture screens on the real 4-epoch model

ROOT = Path(__file__).resolve().parent
CK4 = ROOT / "models/c5_4ep/final/c5_4ep_s0.pt"
META5 = ROOT / "corpus5_data/tok32000_meta.json"


def queue():
    spec = importlib.util.spec_from_file_location(
        "g4_queue", ROOT / "kaggle/g4_queue.py")
    q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q)
    return q


def real_corpus():
    """corpus5's tokenizer meta + slices of its val tokens as a tiny
    train / val / phase-2 corpus. Returns the --data prefix."""
    pre = TMP / "c5" / "tok32000"
    if not (TMP / "c5").exists():
        (TMP / "c5").mkdir()
        shutil.copy(META5, f"{pre}_meta.json")
        v = np.load(ROOT / "corpus5_data/tok32000_val.npy", mmap_mode="r")
        np.save(f"{pre}_train.npy", np.asarray(v[:200_000]))
        np.save(f"{pre}_val.npy", np.asarray(v[200_000:220_000]))
        np.save(TMP / "c5" / "phase2.npy", np.asarray(v[220_000:260_000]))
    return str(pre)


def real_windows():
    """2 x 256 real val tokens, each window holding a document separator
    (token 0) in its middle."""
    v = np.asarray(np.load(ROOT / "corpus5_data/tok32000_val.npy",
                           mmap_mode="r")[:300_000]).astype(np.int64)
    seps = np.nonzero(v == 0)[0]
    s = [int(seps[0]) - 124, int(seps[5]) - 90]
    return torch.from_numpy(np.stack([v[a:a + 256] for a in s]))


def screen_flags(name):
    """The queued command line of arm `name` (base + arm flags + seed),
    made runnable on this CPU: local paths, no --compile/--bf16/--liger-ce,
    and a tiny run (3 steps of 2 x 256 tokens, phase 2 from step 2)."""
    q = queue()
    arms = {n: (f, sd) for k in ("C6_SCR_A", "C6_SCR_B", "C6_SCR_C")
            for n, f, sd in q.QUEUES[k]}
    flags, seed = arms[name]
    base = q.BASE.replace("python /content/c2/build_token_model.py ", "")
    assert "--compile --bf16 --liger-ce " in base
    base = base.replace("--compile --bf16 --liger-ce ", "")
    cmd = (base + flags).replace("/content/c5/tok32000", real_corpus()) \
        .replace("/content/c5/phase2_train.npy", str(TMP / "c5/phase2.npy")) \
        .replace("/content/init/c5_4ep_s0.pt", str(CK4))
    # paths left: each overridden by a later flag (argparse keeps the last)
    assert "/content/" not in cmd.replace("/content/c3/", "").replace(
        "/content/c5/ruler.npz", "").replace("/content/c5/init_long512.pt",
                                             ""), cmd
    return cmd.split() + ["--seed", str(seed), "--device", "cpu",
                          "--steps", "3", "--win", "256", "--batch-windows",
                          "2", "--warmup", "2", "--eval-every", "3",
                          "--eval-wins", "256", "--eval-chars", "3000",
                          "--ruler10", "off", "--save-every", "0"]


def run_argv(argv, hook=None):
    btm.STEP_HOOK, old = hook, sys.argv
    sys.argv = ["build_token_model.py"] + argv
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            btm.main()
    finally:
        sys.argv, btm.STEP_HOOK = old, None
    return buf.getvalue()


_REF = {}


def ref_logits():
    """Head-A logits of the 4-epoch model as test_token_model loads it."""
    if not _REF:
        from test_token_model import load_model
        with contextlib.redirect_stdout(io.StringIO()):
            m, _ = load_model(str(CK4), "cpu")
        with torch.no_grad():
            _REF["x"] = real_windows()
            _REF["lg"] = m(_REF["x"])
        _REF["n"] = sum(p.numel() for n, p in m.named_parameters()
                        if not n.startswith("mtp."))
    return _REF["x"], _REF["lg"], _REF["n"]


SCREEN_ARMS = ("c6s_ctrl", "c6s_growblock", "c6s_growff", "c6s_moe",
               "c6s_docmask", "c6s_convabc", "c6s_charemb")


def test_c6_queue():
    q = queue()
    assert "--mtp" not in q.C6SCR and q.C6SCR.endswith(" --z-loss 1e-4")
    assert q.C6SCR.replace(" --z-loss 1e-4", "") == (
        q.SCR.replace(" --mtp 3 --mtp-ff 1.5 --mtp-weight 0.1", "")
        .replace(" --mtp-one-call", ""))
    arms = [(n, f, sd) for k in ("C6_SCR_A", "C6_SCR_B", "C6_SCR_C")
            for n, f, sd in q.QUEUES[k]]
    assert sorted(n for n, _, _ in arms) == sorted(SCREEN_ARMS)
    for n, f, sd in arms:
        assert sd == 2 and f.startswith(q.C6SCR)
        assert q.INIT_PART[f"{n}_s{sd}"] == ("KAGGLE_USER/<private-dataset-7>",
                                             "c5_4ep_s0.pt")
    print("queue: " + " | ".join(f"{k}: " + ", ".join(n for n, _, _ in
                                                      q.QUEUES[k])
                                 for k in ("C6_SCR_A", "C6_SCR_B", "C6_SCR_C")))


def test_screen_arms_real_checkpoint():
    """Every C6_SCR arm through main() from the real checkpoint. Step 0
    (before any update): head-A logits vs the control arm's (same code
    path; the control itself vs load_model differs by fp32 rounding at
    logit size ~320: --canon-taps vs nn.Conv1d). After 3 updates: the
    saved checkpoint rebuilds through load_model and gives the trained
    model's logits."""
    from test_token_model import load_model
    x, ref, n_ref = ref_logits()
    rows = []
    for name in SCREEN_ARMS:
        got = {}

        def hook(gstep, model, **_):
            if gstep == 0:
                with torch.no_grad():
                    got["lg0"] = model(x)
            got["model"] = model
        out_pt = TMP / f"{name}.pt"
        t0 = time.time()
        out = run_argv(screen_flags(name) + ["--out", str(out_pt)], hook)
        dt = time.time() - t0
        n_par = int(re.search(r"([\d,]+) parameters", out)[1]
                    .replace(",", ""))
        lg0 = got["lg0"]
        if name == "c6s_ctrl":
            ctrl0 = lg0
            d_lm = (lg0 - ref).abs().max().item()
            assert d_lm < 1e-3, d_lm
        d0 = (lg0 - ctrl0).abs().max().item()
        dp = (lg0.log_softmax(-1) - ctrl0.log_softmax(-1)).abs().max().item()
        assert "chained heads dropped on load (--mtp 0)" in out, out
        if name == "c6s_docmask":
            assert dp > 1e-3                 # the mask changes the model
        else:
            # fp32 noise floor at logits ~320 (summation order: a wider
            # matmul, expert row batches); exactness in float64 is
            # test_identity_float64_real_checkpoint
            assert d0 < 1e-3 and dp < 1e-3, (name, d0, dp)
        if name not in ("c6s_ctrl", "c6s_docmask"):
            assert "upgraded on load: " in out, out
        steps = [l for l in out.splitlines() if l.startswith("step ")]
        assert len(steps) == 2 and "saved" in out, out
        # roundtrip: the file alone rebuilds the trained model
        final = got["model"].eval()
        with torch.no_grad():
            lg_final = final(x)
        with contextlib.redirect_stdout(io.StringIO()):
            m2, ck = load_model(str(out_pt), "cpu")
        with torch.no_grad():
            d_rt = (m2(x) - lg_final).abs().max().item()
        assert d_rt < 1e-5, (name, d_rt)
        assert sum(p.numel() for p in m2.parameters()) == n_par
        assert (lg_final - ref).abs().max().item() > 0   # it trained
        extra = [l for l in out.splitlines()
                 if l.startswith(("upgraded on load", "moe ", "diag inserted",
                                  "diag char"))]
        rows.append((name, n_par, n_par - n_ref, d0, dp, d_rt, dt, extra))
        for f in (out_pt, out_pt.with_suffix(".ema.pt")):
            f.unlink(missing_ok=True)
        del got, final, m2
    print(f"real checkpoint: {n_ref:,} params without branches; control "
          f"step-0 logits vs load_model: max |diff| {d_lm:.1e} (fp32 at "
          f"logits ~{ref.abs().max().item():.0f})")
    for name, n, dn, d0, dp, drt, dt, extra in rows:
        print(f"  {name:<14} {n:>12,} params ({dn:+,})  step 0 vs control: "
              f"logits {d0:.1e}, log-probs {dp:.1e}  reload {drt:.1e}  "
              f"({dt:.0f}s)")
        for l in extra:
            print(f"      {l[:150]}")


def arm_model(sd, cfg, grow_at=0, **kw):
    """The 4-epoch architecture (branches off) plus the arm's options, with
    the checkpoint loaded the way main() loads it."""
    torch.manual_seed(0)
    m = TokenModel(32000, 512, 512, 256, slots=4,
                   blocks=8 + (1 if grow_at else 0), block_heads=4, dq=32,
                   ff_mult=cfg.pop("ff_mult", 4), swiglu=True, nope_heads=1,
                   canon=True, tie=True, qk_norm=True, vres=True,
                   final_norm=True, mlp_cap=50.0, mlp_cap_blocks=[6, 7],
                   grow_at=grow_at, **cfg, **kw)
    if "char_emb" in kw:
        itos = json.load(open(META5))["itos"]
        m.spell.copy_(btm.spelling_table(itos)[1])
    sdu, notes = btm.upgrade_state_dict(sd, m, grow_at)
    missing, unexpected = m.load_state_dict(sdu, strict=False)
    assert not unexpected and all(btm.added_on_load(k, grow_at)
                                  for k in missing), (missing, unexpected)
    return m.eval()


def test_identity_float64_real_checkpoint():
    """The function-preservation claim without fp32 rounding: the real
    4-epoch model and each upgraded arm in float64, head-A logits on two
    real windows. Also: the grown block's mlp-cap / RoPE / value-residual
    wiring follows the shift (old block 6 -> 7 keeps its cap)."""
    x = real_windows()
    ck = torch.load(CK4, weights_only=True, map_location="cpu")
    sd = {k: v for k, v in ck["model"].items() if not k.startswith("mtp.")}
    ref_m = arm_model(sd, {}).double()
    with torch.no_grad():
        ref = ref_m(x)
    del ref_m
    out = []
    for name, cfg, kw in (("grow-block", {}, {"grow_at": 4}),
                          ("grow-ff", {"ff_mult": 5.0}, {}),
                          ("moe", {}, {"moe": 4}),
                          ("conv-abc", {}, {"conv_abc": True}),
                          ("char-emb", {}, {"char_emb": 494})):
        m = arm_model(sd, dict(cfg), **kw).double()
        if name == "grow-block":
            caps = [b.mlp_cap for b in m.blocks]
            assert caps == [0, 0, 0, 0, 0, 0, 0, 50.0, 50.0], caps
            assert hasattr(m.blocks[4], "rz") and sum(
                hasattr(b, "rz") for b in m.blocks) == 1
            # the inserted block has normal-init C rows and ff2 (not zero)
            assert m.blocks[4].ff2.weight.abs().max() > 0
            assert m.blocks[4].Wqkv.weight[256:].abs().max() > 0
            # old block 4 is now block 5, weights intact
            assert torch.equal(m.blocks[5].Wqkv.weight.float(),
                               sd["blocks.4.Wqkv.weight"])
        if name == "moe":
            with torch.no_grad():
                m.blocks[3].router.weight.normal_(0, 0.5)  # spread routing
        n_new = sum(p.numel() for p in m.parameters()) - sum(
            v.numel() for k, v in sd.items() if k != "fc2.weight")
        with torch.no_grad():
            d = (m(x) - ref).abs().max().item()
            if name == "grow-block":
                # rz != 0: the block writes, so the zero was what kept it out
                m.blocks[4].rz.fill_(0.1)
                dz = (m(x) - ref).abs().max().item()
                assert dz > 1e-3, dz
        assert d < 1e-9, (name, d)
        out.append(f"{name} {d:.1e} ({n_new:+,} params)")
        del m
    print("float64 head-A logits vs the 4-epoch model: " + ", ".join(out))


def test_combo_growff_growblock_identity():
    """Wider MLP + an inserted block together (the 2026-10-13 combo screen):
    still the 4-epoch model in float64, 9 blocks, every MLP (the inserted
    block's too) 2560 wide."""
    x = real_windows()
    ck = torch.load(CK4, weights_only=True, map_location="cpu")
    sd = {k: v for k, v in ck["model"].items() if not k.startswith("mtp.")}
    with torch.no_grad():
        ref = arm_model(sd, {}).double()(x)
        m = arm_model(sd, {"ff_mult": 5.0}, grow_at=4).double()
        d = (m(x) - ref).abs().max().item()
    assert d < 1e-9, d
    assert len(m.blocks) == 9
    assert {b.ff2.weight.shape[1] for b in m.blocks} == {2560}
    print(f"combo grow-ff + grow-block: float64 max |diff| {d:.1e}, "
          f"{sum(p.numel() for p in m.parameters()):,} params")


def test_doc_mask_cuts_across_separator():
    """The real model with --doc-mask (+ --conv-abc taps made nonzero):
    every position from the separator on gives the same logits whatever
    the tokens before the separator were. Without the mask they differ.
    Then a tiny model with every new flag on at once (rz, char gate,
    experts and conv taps nonzero), same property."""
    from test_token_model import load_model
    x = real_windows()[:1]
    sep = int((x[0] == 0).nonzero()[0])
    x2 = x.clone()
    g = torch.Generator().manual_seed(3)
    x2[0, :sep] = torch.randint(1, 32000, (sep,), generator=g)  # new prefix
    ck = torch.load(CK4, weights_only=True, map_location="cpu")
    sd = {k: v for k, v in ck["model"].items() if not k.startswith("mtp.")}
    with contextlib.redirect_stdout(io.StringIO()):
        base, _ = load_model(str(CK4), "cpu")
    old_taps = btm.CANON_TAPS
    btm.CANON_TAPS = True                       # the screens' --canon-taps
    try:
        res = {}
        for dm in (True, False):
            torch.manual_seed(0)
            m = TokenModel(32000, 512, 512, 256, slots=4, blocks=8,
                           block_heads=4, dq=32, ff_mult=4, swiglu=True,
                           nope_heads=1, canon=True, tie=True, qk_norm=True,
                           vres=True, final_norm=True, mlp_cap=50.0,
                           mlp_cap_blocks=[6, 7], doc_mask=dm, conv_abc=True)
            sdu, _ = btm.upgrade_state_dict(sd, m)
            m.load_state_dict(sdu, strict=False)
            with torch.no_grad():
                for b in m.blocks:
                    b.cvabc.weight.normal_(0, 0.3)
                a, b2 = m.eval()(x), m(x2)
            res[dm] = (a[0, sep:] - b2[0, sep:]).abs().max().item()
            if dm:
                # positions BEFORE the separator do see the new prefix
                assert (a[0, :sep] - b2[0, :sep]).abs().max() > 1e-2
        assert res[True] < 1e-4 and res[False] > 1e-2, res
        # tiny model, everything on at once
        torch.manual_seed(0)
        t = TokenModel(64, 32, 32, 64, slots=4, blocks=3, block_heads=4,
                       dq=8, ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                       tie=True, qk_norm=True, vres=True, final_norm=True,
                       doc_mask=True, conv_abc=True, grow_at=1, moe=3,
                       char_emb=10).eval()
        with torch.no_grad():
            for p in t.parameters():
                p.add_(torch.randn_like(p) * 0.1)
            t.spell.copy_(torch.randint(0, 10, t.spell.shape))
        xt = torch.randint(1, 64, (1, 40))
        xt[0, 17] = 0
        xt2 = xt.clone()
        xt2[0, :17] = torch.randint(1, 64, (17,))
        with torch.no_grad():
            dt = (t(xt)[0, 17:] - t(xt2)[0, 17:]).abs().max().item()
        assert dt < 1e-5, dt
    finally:
        btm.CANON_TAPS = old_taps
    print(f"doc-mask: real model, logits from the separator (pos {sep}) on "
          f"with a different prefix: max |diff| {res[True]:.1e} with the "
          f"mask, {res[False]:.2f} without; tiny all-flags model {dt:.1e}")


def tiny_moe(E=4, **kw):
    torch.manual_seed(0)
    dense = TokenModel(64, 32, 32, 64, slots=2, blocks=2, block_heads=4,
                       dq=8, ff_mult=2, swiglu=True, nope_heads=1,
                       canon=True, tie=True, qk_norm=True, vres=True,
                       final_norm=True, init_scale=0.02, mlp_cap=5.0)
    m = TokenModel(64, 32, 32, 64, slots=2, blocks=2, block_heads=4, dq=8,
                   ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                   tie=True, qk_norm=True, vres=True, final_norm=True,
                   init_scale=0.02, mlp_cap=5.0, moe=E, **kw)
    sd, notes = btm.upgrade_state_dict(dense.state_dict(), m)
    m.load_state_dict(sd, strict=False)
    return dense, m


def test_moe_experts_diverge():
    dense, m = tiny_moe()
    X = torch.randint(0, 64, (4, 32))
    with torch.no_grad():
        assert (m.eval()(X) - dense.eval()(X)).abs().max() < 1e-5
    w = lambda: [[e.ff1.weight.detach().clone() for e in b.experts]
                 for b in m.blocks]
    w0 = w()
    assert all(torch.equal(a[0], a[j]) for a in w0 for j in range(1, 4))
    r0 = m.blocks[0].router.weight.detach().clone()
    opt = torch.optim.AdamW(btm.adamw_param_groups(m, 0.1), lr=3e-3)
    m.train()
    m.with_aux = True
    shares = []
    for _ in range(6):
        X = torch.randint(0, 64, (8, 32))
        lg, (aux, share) = m(X[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, 64), X[:, 1:].reshape(-1)) \
            + 0.01 * aux
        opt.zero_grad()
        loss.backward()
        opt.step()
        shares.append(share)
    m.with_aux = False
    w1 = w()
    gap = min((a[i] - a[j]).abs().max().item() for a in w1
              for i in range(4) for j in range(i + 1, 4))
    assert gap > 0, gap
    assert not torch.equal(r0, m.blocks[0].router.weight)
    assert torch.allclose(shares[-1].sum(-1), torch.ones(2))
    assert 1.0 <= aux.item() <= 4.0
    print(f"moe: experts identical at load, after 6 steps smallest "
          f"pairwise max |diff| {gap:.1e}; balance {aux.item():.3f}, block 0 "
          f"shares {[round(v, 2) for v in shares[-1][0].tolist()]}")


def test_moe_grouped_matches_split():
    """CPU stand-in for the CUDA kernel: torch._grouped_mm in bf16 against
    the per-expert split path, forward and gradients."""
    ok, msg = btm.moe_grouped_probe("cpu", 32, 64, 4)
    print(f"moe grouped probe on CPU: ok={ok} ({msg})")
    _, m = tiny_moe()
    with torch.no_grad():
        for b in m.blocks:                 # experts that differ
            for e in b.experts:
                for p in e.parameters():
                    p.add_(torch.randn_like(p) * 0.05)
    X = torch.randint(0, 64, (4, 32))
    res = []
    old = btm.MOE_GROUPED
    try:
        for grouped in (False, True):
            btm.MOE_GROUPED = grouped
            m.zero_grad()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                lg = m(X)
            lg.float().square().mean().backward()
            res.append((lg.float(), [p.grad.clone() for p in
                                     m.blocks[1].experts.parameters()]
                        + [m.blocks[1].router.weight.grad.clone()]))
    finally:
        btm.MOE_GROUPED = old
    d = (res[0][0] - res[1][0]).abs().max().item()
    scale = res[0][0].abs().max().item()
    dg = max((a - b).abs().max().item() / max(a.abs().max().item(), 1e-9)
             for a, b in zip(res[0][1], res[1][1]))
    assert d / scale < 3e-2 and dg < 0.1, (d, scale, dg)
    print(f"moe grouped vs split (bf16): logits max |diff| {d:.1e} of "
          f"{scale:.1f}, grads max rel diff {dg:.1e}")


def test_kv_cache_refuses_or_runs_new_arms():
    """The cached decoder refuses what it does not implement (inserted
    block, experts, A/B/C conv, char embeddings) and runs a widened MLP
    exactly like the full forward."""
    import kv_cache
    for kw in (dict(blocks=3, grow_at=1), dict(moe=2), dict(conv_abc=True),
               dict(char_emb=10)):
        torch.manual_seed(0)
        m = TokenModel(64, 32, 32, 64, slots=2, block_heads=4, dq=8,
                       ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                       tie=True, qk_norm=True, vres=True, final_norm=True,
                       **{"blocks": 2, **kw}).eval()
        try:
            with torch.no_grad():
                kv_cache.KVCache(m).extend([1, 2, 3])
            raise AssertionError(f"{kw}: not refused")
        except AssertionError as ex:
            assert "not refused" not in str(ex), ex
    torch.manual_seed(0)
    m = TokenModel(64, 32, 32, 64, slots=2, blocks=2, block_heads=4, dq=8,
                   ff_mult=2.5, swiglu=True, nope_heads=1, canon=True,
                   tie=True, qk_norm=True, vres=True, final_norm=True,
                   init_scale=0.02).eval()
    toks = torch.randint(0, 64, (1, 12))
    with torch.no_grad():
        c = kv_cache.KVCache(m)
        h = torch.cat([c.extend(toks[0, :5].tolist()),
                       c.extend(toks[0, 5:].tolist())], 1)
        d = (m.head(m.fnorm(h)) - m(toks)).abs().max().item()
    assert d < 1e-5, d
    print(f"kv cache: refuses grow-block / moe / conv-abc / char-emb; "
          f"grow-ff cached vs full max |diff| {d:.1e}")


def test_char_emb_size_and_cost():
    itos = json.load(open(META5))["itos"]
    n_chars, spell = btm.spelling_table(itos)
    assert spell.shape == (32000, btm.CHAR_LEN)
    assert (spell[:, 0] == 1).all()                  # begin marker
    cut = sum(len(s) > btm.CHAR_LEN - 2 for s in itos)
    cnn = btm.CharCNN(n_chars, 512)
    n_cnn = sum(p.numel() for p in cnn.parameters())
    # FLOPs, multiply-adds x 2: convs + projection, x 3 for fwd + bwd
    pos = [btm.CHAR_LEN - w + 1 for w in (2, 3, 4, 5)]
    f_cnn = 3 * 2 * 32000 * (sum(p * w * 32 * 64 for p, w in
                                 zip(pos, (2, 3, 4, 5))) + 256 * 512)
    tokens = 16 * 2048                               # the screens' step
    f_step = 6 * (45_826_048 + 32000 * 512) * tokens  # excl. attention
    # measured on this CPU: CharCNN fwd + bwd over all 32000 spellings vs
    # the real model's fwd + bwd on ONE 2048-token window (the screens'
    # step has 16), both fp32
    torch.set_grad_enabled(True)
    t0 = time.time()
    for _ in range(2):
        cnn(spell).square().mean().backward()
    t_cnn = (time.time() - t0) / 2
    from test_token_model import load_model
    with contextlib.redirect_stdout(io.StringIO()):
        m, _ = load_model(str(CK4), "cpu")
    m.train()
    xw = torch.randint(0, 32000, (1, 2048))
    m(xw).float().logsumexp(-1).mean().backward()      # warm-up
    t0 = time.time()
    m(xw).float().logsumexp(-1).mean().backward()
    t_win = time.time() - t0
    print(f"char-emb: {n_chars} character ids, {cut} tokens longer than "
          f"{btm.CHAR_LEN - 2} chars cut; CharCNN {n_cnn:,} params + 1 gate; "
          f"{f_cnn / 1e9:.0f} GFLOP fwd+bwd per step vs ~{f_step / 1e12:.1f} "
          f"TFLOP for the step's matmuls ({f_cnn / f_step:.1%}); CPU fp32 "
          f"{t_cnn * 1000:.0f} ms vs {t_win * 1000:.0f} ms for 1 of the "
          f"step's 16 windows (~{t_cnn / (16 * t_win):.1%} of a step)")


if __name__ == "__main__":
    test_gate_x2_added_on_load_is_identity()
    test_gate_heads_added_on_load_is_identity()
    test_untie_is_identity_then_independent()
    test_drop_branches_on_load_keeps_head_a()
    test_extra_step_layout()
    test_extra_steps_plain_data_unchanged()
    test_extra_steps_resume_reproduces()
    test_shuffle_pass_covers_every_window_once()
    test_shuffle_passes_differ()
    test_shuffle_resume_reproduces()
    test_shuffle_extra_steps_plain_data_unchanged()
    test_z_loss_no_branches()
    test_flat_main_line_then_cooldown_branch()
    test_c6_queue()
    test_moe_experts_diverge()
    test_moe_grouped_matches_split()
    test_identity_float64_real_checkpoint()
    test_doc_mask_cuts_across_separator()
    test_kv_cache_refuses_or_runs_new_arms()
    test_char_emb_size_and_cost()
    test_screen_arms_real_checkpoint()
    print("ok")
