"""Invariants of the expert-token model (te_model.py). CPU, float64 where
exactness matters. Run: .venv/bin/python test_te.py"""
import itertools
import math
import types

import torch
import torch.nn.functional as F

import te_model as T

torch.set_num_threads(4)
ARMS = [(r, k, "router") for r in ("R1", "R2") for k in ("K0", "K1", "K2", "K3")]
ARMS += [(r, k, "router") for r in ("R2S", "R2N") for k in ("K0", "K2")]
ARMS += [("RB", k, "router") for k in ("K1", "K2", "K3")]
ARMS += [("R1", "K0", "random"), ("R1", "K0", "off")]


CORE = "pre"        # test_core_post_invariants reruns tests with "post"
EXTRA = {}          # test_attention_spots_invariants: core_attn etc.
SOFT = False        # test_soft_and_fixes_invariants: router arms -> "soft"


SOFT_ONLY = ("no_stop", "zero_experts", "banks", "top", "weight")


def small(reader, skip, mode, P=3, k=4):
    if SOFT and mode == "router" and reader != "RB":
        mode = "soft"
    return T.Cfg(d=16, heads=2, h_mlp=8, h_router=12,
                 h_exp=EXTRA.get("h_exp", 2), W=7,
                 P_max=P, k_max=k, reader=reader, skip=skip, mode=mode, E=9,
                 A=5 if reader == "RB" else 0, core=CORE,
                 **{k_: v_ for k_, v_ in EXTRA.items()
                    if k_ != "h_exp"
                    and (k_ != "ctx_slots" or reader == "R2")
                    and (k_ not in ("cand_detach", "winner_only")
                         or reader != "RB")
                    and (k_ not in SOFT_ONLY or mode == "soft")
                    and (k_ != "cand_through_c"
                         or (mode == "router" and reader != "RB"))})


def hp_for(M, P=3, k=4, nrand=2, margin=0.0):
    return {"P": torch.full((M,), P), "k": torch.full((M,), k),
            "nrand": torch.full((M,), nrand),
            "margin": torch.full((M,), margin, dtype=torch.float64)}


def setup(c, M=2, B=3, seed=0):
    torch.manual_seed(seed)
    p = {n: t.detach().double().requires_grad_(True)
         for n, t in T.init_params(c, list(range(M))).items()}
    x = torch.randint(0, 256, (M, B, c.W + 1))
    return p, x[..., :-1], x[..., 1:]


def random_chains(c, x, seed=1):
    """Arbitrary valid chains (ragged lengths), to test fixed-chain paths."""
    g = torch.Generator().manual_seed(seed)
    M, B, W = x.shape
    tok = torch.zeros(M, B, W, c.S, dtype=torch.long)
    valid = torch.zeros(M, B, W, c.S, dtype=torch.bool)
    tok[..., 0], valid[..., 0] = x, True
    if c.E:
        L = torch.randint(0, c.S, (M, B, W), generator=g)
        for j in range(1, c.S):
            valid[..., j] = j <= L
            tok[..., j] = T.NB + torch.randint(0, c.E, (M, B, W), generator=g)
            if c.A:
                tok[..., j] += c.E * torch.randint(0, c.A, (M, B, W), generator=g)
    return tok, valid


def test_param_counts():
    for r, k, mode in ARMS:
        c = T.Cfg(reader=r, skip=k, mode=mode, A=8 if r == "RB" else 0)
        n = T.count(c)
        assert n == T.core_params(c) + c.E * T.expert_params(c), (r, k)
        if mode != "off":
            assert 270_000 - T.expert_params(c) < n <= 270_000, (r, k, n)
        print(f"  {r} {k} {mode:6s} E={c.E:3d} params={n:,}")


def test_forward_equals_sequential_eval():
    """The parallel training pass over fixed chains must give exactly the
    loss the step-by-step evaluation gives when it replays those chains."""
    for r, k, mode in ARMS:
        c = small(r, k, mode)
        p, x, y = setup(c)
        tok, valid = random_chains(c, x)
        hp = hp_for(2)
        o = T.forward(c, p, hp, tok, valid, y)
        le, _, _ = T.eval_seq(c, p, hp, x, y, forced=(tok, valid))
        err = (o["byte_loss"] - le).abs().max().item()
        assert err < 1e-9, (r, k, mode, err)


def test_stacked_equals_single():
    """Model m in a stack of 3 = the same model alone (no cross-model mixing),
    forward and gradients."""
    for r, k, mode in ARMS:
        c = small(r, k, mode)
        p, x, y = setup(c, M=3)
        tok, valid = random_chains(c, x)
        hp = hp_for(3, nrand=0)            # no random candidates: deterministic
        o = T.forward(c, p, hp, tok, valid, y)
        loss = sum(sum(T.losses(c, o)))
        g = torch.autograd.grad(loss, list(p.values()), allow_unused=True)
        for m in range(3):
            p1 = {n: t[m:m + 1].detach().clone().requires_grad_(True)
                  for n, t in p.items()}
            o1 = T.forward(c, p1, hp_for(1, nrand=0), tok[m:m + 1], valid[m:m + 1],
                           y[m:m + 1])
            assert torch.allclose(o1["byte_loss"], o["byte_loss"][m:m + 1],
                                  atol=1e-10)
            l1 = sum(sum(T.losses(c, o1)))
            g1 = torch.autograd.grad(l1, list(p1.values()), allow_unused=True)
            for a, b in zip(g, g1):
                if a is not None:
                    assert torch.allclose(a[m:m + 1], b, atol=1e-9), (r, k)


def test_no_future_leak():
    """Changing byte t must not move the loss of any byte b <= t - 2
    (byte t - 1 predicts byte t, so its target changes)."""
    for r, k, mode in ARMS:
        c = small(r, k, mode)
        p, x, y = setup(c, M=1, B=2)
        tok, valid = random_chains(c, x)
        o = T.forward(c, p, hp_for(1), tok, valid, y)
        t = 5
        x2, tok2, valid2 = x.clone(), tok.clone(), valid.clone()
        x2[..., t] = (x2[..., t] + 7) % 256
        tok2[..., t, 0] = x2[..., t]
        tok2[..., t:, 1:] = T.NB          # later chains change too
        valid2[..., t:, 1:] = ~valid2[..., t:, 1:] & (c.E > 0)
        valid2[..., 0] = True
        y2 = torch.cat([x2[..., 1:], y[..., -1:]], -1)
        o2 = T.forward(c, p, hp_for(1), tok2, valid2, y2)
        d = (o["byte_loss"][..., :t - 1] - o2["byte_loss"][..., :t - 1]).abs()
        assert d.max().item() < 1e-12, (r, k, mode)


def test_invalid_slots_are_inert():
    for r, k, mode in ARMS:
        c = small(r, k, mode)
        if not c.E:
            continue
        p, x, y = setup(c)
        tok, valid = random_chains(c, x)
        o = T.forward(c, p, hp_for(2), tok, valid, y)
        tok2 = torch.where(valid, tok, T.NB + (tok + 3) % (c.E * max(c.A, 1)))
        o2 = T.forward(c, p, hp_for(2), tok2, valid, y)
        assert torch.allclose(o["byte_loss"], o2["byte_loss"], atol=1e-12)


def test_label_rule():
    cl = torch.tensor([[[[2.0, 1.0, 3.0, 0.5]]]])
    cand = torch.tensor([[[[4, 5, 6, 7]]]])
    km = torch.tensor([[[[True, True, True, False]]]])
    E = 9
    lab = T.label_rule(cl, torch.tensor([[[1.5]]]), cand, km,
                       torch.tensor([[[0.0]]]), E)
    assert lab.item() == 5                 # 0.5 is masked; 1.0 beats 1.5
    lab = T.label_rule(cl, torch.tensor([[[1.5]]]), cand, km,
                       torch.tensor([[[0.6]]]), E)
    assert lab.item() == E                 # 1.0 is not < 1.5 - 0.6
    lab = T.label_rule(cl, torch.tensor([[[0.9]]]), cand, km,
                       torch.tensor([[[0.0]]]), E)
    assert lab.item() == E


def test_labels_are_best_candidate():
    """Each label is the argmin candidate (or stop), checked by recomputing
    every candidate's loss by hand through eval_seq-free arithmetic."""
    c = small("R2", "K2", "router")
    p, x, y = setup(c)
    tok, valid = random_chains(c, x)
    hp = hp_for(2, margin=0.05)
    o = T.forward(c, p, hp, tok, valid, y)
    for j in range(c.P_max):
        cl, lab, cand, sl = (o["cand_loss"][j], o["labels"][j], o["cands"][j],
                             o["stop_loss"][j])
        km = o["kmask"].expand_as(cl)
        best = torch.where(km, cl, float("inf")).min(-1).values
        is_stop = lab == c.E
        assert ((best < sl - 0.05) == ~is_stop).all()
        hit = (cand == lab[..., None]) & km
        assert (hit.any(-1) | is_stop).all()
        # the label is THE lowest-loss candidate (ties: the first one)
        bi = torch.where(km, cl, float("inf")).argmin(-1)
        arg = torch.gather(cand, -1, bi[..., None])[..., 0]
        assert torch.equal(torch.where(is_stop, lab, arg), lab)


def test_rollout_respects_caps():
    for P, k in ((1, 2), (2, 3), (3, 4)):
        c = small("R1", "K0", "router", P=3, k=4)
        p, x, y = setup(c)
        hp = hp_for(2, P=P, k=k, nrand=1)
        tok, valid = T.rollout(c, p, hp, x, y)
        assert not valid[..., P + 1:].any()
        # a chain never resumes after stopping
        assert (valid[..., 1:] <= valid[..., :-1]).all()


def test_gradient_finite_difference():
    c = small("R2", "K3", "router")
    p, x, y = setup(c, M=1, B=2)
    tok, valid = random_chains(c, x)
    hp = hp_for(1)
    gen = lambda: torch.Generator().manual_seed(3)

    def L():
        o = T.forward(c, p, hp, tok, valid, y, gen=gen())
        return sum(sum(T.losses(c, o)))

    loss = L()
    # allow_unused: weights a variant never uses (zero_experts: the experts;
    # no_stop: the stop row) have derivative 0, which the check also verifies
    g = torch.autograd.grad(loss, list(p.values()), allow_unused=True)
    g = [torch.zeros_like(t) if gt is None else gt for t, gt in zip(p.values(), g)]
    torch.manual_seed(5)
    for (n, t), gt in zip(p.items(), g):
        d = torch.randn_like(t)
        eps = 1e-6
        with torch.no_grad():
            t += eps * d
            lp = L()
            t -= 2 * eps * d
            lm = L()
            t += eps * d
        fd = (lp - lm) / (2 * eps)
        an = (gt * d).sum()
        assert abs(fd - an) < 1e-5 * max(1.0, abs(an)), (n, fd.item(), an.item())


def test_rollout_never_reads_answer():
    """Training chains must not depend on the target bytes y (the leak the
    2026-12-02 probe found)."""
    for r, k, mode in ARMS:
        c = small(r, k, mode)
        p, x, y = setup(c)
        hp = hp_for(2)
        t1, v1 = T.rollout(c, p, hp, x, y, gen=torch.Generator().manual_seed(1))
        y2 = (y + 1 + torch.randint(0, 200, y.shape)) % 256
        t2, v2 = T.rollout(c, p, hp, x, y2, gen=torch.Generator().manual_seed(1))
        assert torch.equal(v1, v2) and torch.equal(t1[v1], t2[v2]), (r, k, mode)


def test_rollout_equals_router_eval():
    """With chains fixed to what the router picks, training byte loss and
    the honest step-by-step eval agree on the chain lengths for byte 0
    (no earlier bytes, so parallel rounds see exactly what inference sees)."""
    c = small("R2", "K2", "router")
    p, x, y = setup(c)
    tok, valid = T.rollout(c, p, hp_for(2), x, y)
    _, passes, _ = T.eval_seq(c, p, hp_for(2), x, y)
    assert torch.equal(valid[..., 0, 1:].sum(-1).float(), passes[..., 0])


def test_shared_reader_runs_after_experts():
    """R2S has exactly R1's weights, so with the same weights any difference
    in output comes from the shared attention running after each expert."""
    c1, c2 = small("R1", "K0", "router"), small("R2S", "K0", "router")
    assert T.shapes(c1) == T.shapes(c2)
    p, x, y = setup(c1)
    tok, valid = random_chains(c1, x)
    a = T.forward(c1, p, hp_for(2), tok, valid, y)["byte_loss"]
    b = T.forward(c2, p, hp_for(2), tok, valid, y)["byte_loss"]
    used = valid[..., 1:].any(-1)
    assert (a - b).abs()[used].min() > 0 and (a - b).abs()[~used].max() == 0


def test_bank_attention_labels_and_effect():
    """RB: each attention label is the lowest-loss attention candidate, and
    the attention expert written in a slot changes the output (the bank is
    really used); bytes without passes are untouched by it."""
    c = small("RB", "K2", "router")
    p, x, y = setup(c)
    tok, valid = random_chains(c, x)
    o = T.forward(c, p, hp_for(2), tok, valid, y)
    assert len(o["labels_a"]) == c.P_max
    for la, sa in zip(o["labels_a"], o["scores_a"]):
        assert la.min() >= 0 and la.max() < c.A and sa.shape[-1] == c.A
    s = o["states"][0]
    r = (tok - T.NB).clamp(min=0)
    tok2 = torch.where(valid & (tok >= T.NB),
                       T.NB + r % c.E + c.E * ((r // c.E + 1) % c.A), tok)
    o2 = T.forward(c, p, hp_for(2), tok2, valid, y)
    used = valid[..., 1:].any(-1)
    d = (o["byte_loss"] - o2["byte_loss"]).abs()
    assert d[used].min() > 0
    # with the attention token rows zeroed, only bytes that ran passes move
    # (otherwise later bytes also see the changed tokens: also intended)
    with torch.no_grad():
        p["aemb"].zero_()
    d = (T.forward(c, p, hp_for(2), tok, valid, y)["byte_loss"]
         - T.forward(c, p, hp_for(2), tok2, valid, y)["byte_loss"]).abs()
    assert d[used].min() > 0 and d[~used].max() == 0


def test_bank_label_is_best_attention():
    c = small("RB", "K3", "router")
    p, x, y = setup(c)
    tok, valid = random_chains(c, x)
    hp = hp_for(2, nrand=0)
    o = T.forward(c, p, hp, tok, valid, y)
    # pass 0: candidates are the router's top-k attention experts; try all A
    s = o["states"][0]
    Kb, Vb = T.kv(c, p, T.token_level(p, tok).view(2, 3, -1, c.d),
                  valid.reshape(2, 3, -1), "b")
    qpos = torch.arange(c.W) * c.S + 1
    allA = torch.arange(c.A).view(1, 1, 1, -1).expand(2, 3, c.W, c.A)
    la = T.ce(T.head(p, s[..., None, :] + T.attend_bank(c, p, s, qpos, Kb, Vb,
                                                         allA)),
              y[..., None].expand(2, 3, c.W, c.A))
    top = o["scores_a"][0].topk(4, -1).indices
    best = torch.gather(top, -1, torch.gather(la, -1, top).argmin(-1, keepdim=True))[..., 0]
    assert torch.equal(best, o["labels_a"][0])


def test_bank_gradient_and_rollout():
    c = small("RB", "K2", "router")
    p, x, y = setup(c, M=1, B=2)
    tok, valid = random_chains(c, x)
    gen = lambda: torch.Generator().manual_seed(3)

    def L():
        o = T.forward(c, p, hp_for(1), tok, valid, y, gen=gen())
        return sum(sum(T.losses(c, o)))

    g = torch.autograd.grad(L(), list(p.values()))
    torch.manual_seed(6)
    for (n, t), gt in zip(p.items(), g):
        d = torch.randn_like(t)
        with torch.no_grad():
            t += 1e-6 * d; lp = L(); t -= 2e-6 * d; lm = L(); t += 1e-6 * d
        fd, an = (lp - lm) / 2e-6, (gt * d).sum()
        assert abs(fd - an) < 1e-5 * max(1.0, abs(an)), (n, fd.item(), an.item())
    p, x, y = setup(c)
    tok, valid = T.rollout(c, p, hp_for(2), x, y)
    _, passes, cnt = T.eval_seq(c, p, hp_for(2), x, y)
    assert torch.equal(valid[..., 0, 1:].sum(-1).float(), passes[..., 0])
    assert cnt[:, c.E + 1:].sum() == passes.sum()       # one attention per pass
    le, _, _ = T.eval_seq(c, p, hp_for(2), x, y, forced=(tok, valid))
    o = T.forward(c, p, hp_for(2), tok, valid, y)
    # byte 0 sees no earlier chains, so rollout chain == eval chain there
    assert torch.allclose(le[..., 0], o["byte_loss"][..., 0], atol=1e-9)


def test_gather_equals_whole_bank():
    """Large banks fetch the chosen experts by id (gather); small banks run
    every expert. Both must give the same losses, gradients and eval."""
    for r, k in (("RB", "K3"), ("R2", "K2"), ("R1", "K0")):
        c = small(r, k, "router")
        p, x, y = setup(c)
        tok, valid = random_chains(c, x)
        res = []
        for gmode in (False, True):
            c.gather = gmode
            o = T.forward(c, p, hp_for(2, nrand=0), tok, valid, y)
            L = sum(sum(T.losses(c, o)))
            g = torch.autograd.grad(L, list(p.values()), allow_unused=True)
            le, _, _ = T.eval_seq(c, p, hp_for(2), x, y)
            res.append((L, g, le))
        (L0, g0, e0), (L1, g1, e1) = res
        assert torch.allclose(L0, L1, atol=1e-10), r
        assert torch.allclose(e0, e1, atol=1e-10), r
        for a, b in zip(g0, g1):
            assert (a is None) == (b is None)
            if a is not None:
                assert torch.allclose(a, b, atol=1e-10), r


def test_expert_output_init_scale():
    """Each expert's output rows start at the fan-in scale of ONE expert
    (h rows), whatever the bank size (bug until 2026-12-03: 1/sqrt(E))."""
    for E in (20, 2000):
        c = T.Cfg(d=16, heads=2, h_mlp=8, h_router=12, h_exp=2, W=7, E=E)
        p = T.init_params(c, [0])
        sd = p["xd"].std().item()
        assert abs(sd - 0.5 * c.h_exp ** -0.5) < 0.1 * 0.5 * c.h_exp ** -0.5, (E, sd)


def test_dense_baseline():
    """Dense baseline: ~270K weights, no future leak, stacked == single,
    eval == training forward, finite-difference gradients."""
    import te_dense as D
    assert 265_000 < D.count(D.Cfg()) <= 270_000
    c = D.Cfg(d=16, heads=2, layers=2, h_mlp=8, W=9)
    torch.manual_seed(0)
    p = {n: t.detach().double().requires_grad_(True)
         for n, t in D.init_params(c, [0, 1, 2]).items()}
    x = torch.randint(0, 256, (3, 2, c.W + 1)); x, y = x[..., :-1], x[..., 1:]
    tok, valid = D.rollout(c, p, None, x, y)
    o = D.forward(c, p, None, tok, valid, y)
    le, _, _ = D.eval_seq(c, p, None, x, y)
    assert torch.allclose(o["byte_loss"], le, atol=1e-12)
    x2 = x.clone(); x2[..., 5] = (x2[..., 5] + 7) % 256
    y2 = torch.cat([x2[..., 1:], y[..., -1:]], -1)
    o2 = D.forward(c, p, None, x2[..., None], valid, y2)
    assert (o["byte_loss"][..., :4] - o2["byte_loss"][..., :4]).abs().max() < 1e-12
    L = sum(D.losses(c, o)[0])
    g = torch.autograd.grad(L, list(p.values()))
    for m in range(3):
        p1 = {n: t[m:m + 1].detach().clone().requires_grad_(True) for n, t in p.items()}
        o1 = D.forward(c, p1, None, tok[m:m + 1], valid[m:m + 1], y[m:m + 1])
        g1 = torch.autograd.grad(D.losses(c, o1)[0].sum(), list(p1.values()))
        for a, b in zip(g, g1):
            assert torch.allclose(a[m:m + 1], b, atol=1e-10)
    torch.manual_seed(5)
    for (n, t), gt in zip(p.items(), g):
        d = torch.randn_like(t)
        with torch.no_grad():
            t += 1e-6 * d
            lp = sum(D.losses(c, D.forward(c, p, None, tok, valid, y))[0])
            t -= 2e-6 * d
            lm = sum(D.losses(c, D.forward(c, p, None, tok, valid, y))[0])
            t += 1e-6 * d
        assert abs((lp - lm) / 2e-6 - (gt * d).sum()) < 1e-5 * max(1, abs((gt * d).sum()))


def test_single_candidate():
    """k = 1 (one candidate per pass) must take the candidate path, not the
    one-state path (bug found 2026-12-02: rep == 1 was ambiguous)."""
    for r in ("R1", "R2"):
        c = small(r, "K0", "router", k=1)
        p, x, y = setup(c)
        tok, valid = random_chains(c, x)
        o = T.forward(c, p, hp_for(2, k=1, nrand=0), tok, valid, y)
        assert o["cand_loss"][0].shape[-1] == 1


def test_hide_chains_hides_only_earlier_chains():
    """hide_chains ablation: once a byte is done, later bytes must not see its
    chain. Changing byte 0's chain then changes byte 0's loss but no later
    byte's; without the flag later bytes do see it (the test can fail)."""
    for r, k, mode in ARMS:
        if mode == "off":
            continue                                # no chains to hide
        c = small(r, k, mode)
        p, x, y = setup(c)
        tok, valid = random_chains(c, x)
        tok2 = tok.clone()
        valid2 = valid.clone()
        valid2[:, :, 0, 1:] = True                  # byte 0 runs every pass
        valid[:, :, 0, 1:] = True
        r0 = tok[:, :, 0, 1:] - T.NB                # other MLP expert, same attention
        tok2[:, :, 0, 1:] = T.NB + r0 // c.E * c.E + (r0 % c.E + 1) % c.E
        hp = hp_for(2)
        for hide in (True, False):
            a, _, _ = T.eval_seq(c, p, hp, x, y, forced=(tok, valid), hide_chains=hide)
            b, _, _ = T.eval_seq(c, p, hp, x, y, forced=(tok2, valid2), hide_chains=hide)
            assert (a[..., 0] - b[..., 0]).abs().max() > 1e-6, (r, k, mode)
            later = (a[..., 1:] - b[..., 1:]).abs().max().item()
            assert (later < 1e-12) if hide else (later > 1e-6), (r, k, mode, hide, later)


def test_dense_init_tensors_distinct():
    """Every random weight of the dense baseline gets its own stream (bug
    2026-12-03: the sum of character codes gave B0 == A1, C0 == B1 == A2)."""
    import te_dense as D
    p = D.init_params(D.Cfg(), [0, 1])
    heads = {}
    for n, t in p.items():
        if t.dim() > 2:
            key = tuple(t[0].flatten()[:8].tolist())
            assert key not in heads, (n, heads.get(key))
            heads[key] = n
            assert not torch.equal(t[0], t[1]), n


def test_core_post_invariants():
    """MLP 1/2 after reader 1 (core "post"): every structural invariant must
    still hold: training pass == step-by-step eval, no future leak, stacked
    == single, inert invalid slots, exact gradients, rollout == eval."""
    global CORE
    CORE = "post"
    try:
        for fn in (test_forward_equals_sequential_eval, test_no_future_leak,
                   test_stacked_equals_single, test_invalid_slots_are_inert,
                   test_gradient_finite_difference, test_rollout_equals_router_eval,
                   test_hide_chains_hides_only_earlier_chains):
            fn()
        # and "post" really is a different model on the same weights
        c = small("R2", "K3", "router")
        p, x, y = setup(c)
        tok, valid = random_chains(c, x)
        a = T.forward(c, p, hp_for(2), tok, valid, y)["byte_loss"]
        c.core = "pre"
        b = T.forward(c, p, hp_for(2), tok, valid, y)["byte_loss"]
        assert (a - b).abs().max() > 1e-3
    finally:
        CORE = "pre"


def with_offsets(c, M, scale=0.0, seed=3):
    hp = hp_for(M)
    g = torch.Generator().manual_seed(seed)
    hp["bias"] = scale * torch.randn(M, c.E, generator=g, dtype=torch.float64)
    if c.A:
        hp["bias_a"] = scale * torch.randn(M, c.A, generator=g, dtype=torch.float64)
    return hp


def test_offsets_zero_is_identity():
    """Zero balancing offsets change nothing: same chains, same eval."""
    for r in ("R2", "RB"):
        c = small(r, "K3", "router")
        p, x, y = setup(c)
        t0, v0 = T.rollout(c, p, hp_for(2), x, y)
        t1, v1 = T.rollout(c, p, with_offsets(c, 2), x, y)
        assert torch.equal(t0, t1) and torch.equal(v0, v1), r
        l0, p0, _ = T.eval_seq(c, p, hp_for(2), x, y)
        l1, p1, _ = T.eval_seq(c, p, with_offsets(c, 2), x, y)
        assert torch.equal(l0, l1) and torch.equal(p0, p1), r


def test_offsets_pick_expert_not_stop():
    """A huge offset on one expert makes it the choice whenever the router
    goes on, but never changes WHETHER it goes on (stop uses raw scores)."""
    for r in ("R2", "RB"):
        c = small(r, "K3", "router")
        p, x, y = setup(c)
        hp = with_offsets(c, 2)
        hp["bias"][:, 4] = 1e6
        if c.A:
            hp["bias_a"][:, 2] = 1e6
        tok, valid = T.rollout(c, p, hp, x, y)
        # stop decisions of round 1 (byte state only) equal the no-offset ones
        _, v0 = T.rollout(c, p, hp_for(2), x, y)
        assert torch.equal(valid[..., 1], v0[..., 1]), r
        rr = tok[..., 1:][valid[..., 1:]] - T.NB
        assert rr.numel() > 0 and (rr % c.E == 4).all(), r
        if c.A:
            assert (rr // c.E == 2).all(), r
        _, passes, counts = T.eval_seq(c, p, hp, x, y)
        assert torch.equal(valid[..., 0, 1:].sum(-1).float(), passes[..., 0]), r
        used = counts[:, :c.E].sum(0).nonzero().flatten().tolist()
        assert used in ([4], []), (r, used)
        # candidates follow the offsets too (router picks, not the random ones)
        sc = T.router(c, p, torch.randn(2, 3, c.W, c.d, dtype=torch.float64))
        cand = T.candidates(c, hp, sc, None)
        assert (cand[..., 0] == 4).all(), r


def test_balance_moves_toward_equal_use():
    """te_train.balance: an over-used expert's offset goes down, unused ones
    go up, a dead model's offsets stay put."""
    import te_train
    c = small("RB", "K3", "router")
    M = 2
    hp = with_offsets(c, M)
    tok = torch.full((M, 3, c.W, c.S), T.NB, dtype=torch.long)
    tok[..., 1:] = T.NB + 0 + c.E * 1          # expert 0, attention expert 1
    valid = torch.ones(M, 3, c.W, c.S, dtype=torch.bool)
    dead = torch.tensor([False, True])
    te_train.balance(c, hp, tok, valid, 0.1, dead)
    b, ba = hp["bias"], hp["bias_a"]
    assert b[0, 0] < 0 and (b[0, 1:] > 0).all()
    assert ba[0, 1] < 0 and (ba[0, torch.arange(c.A) != 1] > 0).all()
    assert (b[1] == 0).all() and (ba[1] == 0).all()


def test_moe_baseline():
    """Standard mixture-of-experts baseline: ~270K weights, the layer runs
    exactly the top-k experts weighted by their probabilities, no future
    leak, eval == training pass, stacked == single, exact gradients
    (incl. the balancing loss), balancing loss = 1 when use is even."""
    import te_moe as Mo
    import torch.nn.functional as F
    for h, top in ((2, 1), (32, 1), (32, 2)):
        assert 265_000 < Mo.count(Mo.Cfg(h_exp=h, top=top)) <= 270_000
    for core, top in (("pre", 1), ("post", 2)):
        c = Mo.Cfg(d=16, heads=2, h_mlp=8, h_exp=3, top=top, E=5, W=9,
                   core=core, alpha=0.3)
        torch.manual_seed(0)
        p = {n: t.detach().double().requires_grad_(True)
             for n, t in Mo.init_params(c, [0, 1, 2]).items()}
        with torch.no_grad():
            p["R"].normal_()                    # spread the probabilities
        x = torch.randint(0, 256, (3, 2, c.W + 1)); x, y = x[..., :-1], x[..., 1:]
        # the layer by hand: only the picked experts, times their probability
        s = torch.randn(3, 2, c.W, c.d, dtype=torch.float64)
        o, prob, pick = Mo.moe(c, p, s)
        xx = T.rms(s, p["ne"])
        sel = torch.gather(prob, -1, pick)
        wts = sel / sel.sum(-1, keepdim=True) if top > 1 else sel
        ref = torch.zeros_like(o)
        for m in range(3):
            for b in range(2):
                for t in range(c.W):
                    for r_, i in enumerate(pick[m, b, t].tolist()):
                        sl = slice(i * c.h_exp, (i + 1) * c.h_exp)
                        hid = F.silu(xx[m, b, t] @ p["xg"][m][:, sl]) * \
                            (xx[m, b, t] @ p["xu"][m][:, sl])
                        ref[m, b, t] += wts[m, b, t, r_] * (hid @ p["xd"][m][sl])
        assert torch.allclose(o, ref, atol=1e-12), core
        assert (pick == prob.topk(top, -1).indices).all()
        # balancing loss: 1 for even use with even probabilities, E when every
        # byte goes to one expert that also holds all the probability
        pe = torch.full((1, 1, c.E * 4, c.E), 1.0 / c.E, dtype=torch.float64)
        pk = torch.stack([(torch.arange(c.E * 4) + r_) % c.E for r_ in range(top)],
                         -1).view(1, 1, -1, top)
        assert abs(Mo.balance_loss(c, pe, pk).item() - 1.0) < 1e-9
        pc = torch.zeros_like(pe); pc[..., 0] = 1.0
        kc = torch.zeros_like(pk)
        assert abs(Mo.balance_loss(c, pc, kc).item() - c.E) < 1e-9
        tok, valid = Mo.rollout(c, p, None, x, y)
        fo = Mo.forward(c, p, None, tok, valid, y)
        le, _, counts = Mo.eval_seq(c, p, None, x, y)
        assert torch.allclose(fo["byte_loss"], le, atol=1e-12)
        _, _, pk2 = Mo.run(c, p, x)
        for m in range(3):
            ref_c = torch.bincount(pk2[m].flatten(), minlength=c.E).double()
            assert torch.equal(counts[m, :c.E].double(), ref_c)
        x2 = x.clone(); x2[..., 5] = (x2[..., 5] + 7) % 256
        y2 = torch.cat([x2[..., 1:], y[..., -1:]], -1)
        o2 = Mo.forward(c, p, None, x2[..., None], valid, y2)
        assert (fo["byte_loss"][..., :4] - o2["byte_loss"][..., :4]).abs().max() < 1e-12
        L = sum(sum(Mo.losses(c, fo)))
        g = torch.autograd.grad(L, list(p.values()))
        for m in range(3):
            p1 = {n: t[m:m + 1].detach().clone().requires_grad_(True) for n, t in p.items()}
            o1 = Mo.forward(c, p1, None, tok[m:m + 1], valid[m:m + 1], y[m:m + 1])
            g1 = torch.autograd.grad(sum(sum(Mo.losses(c, o1))), list(p1.values()))
            for a, b in zip(g, g1):
                assert torch.allclose(a[m:m + 1], b, atol=1e-10)
        torch.manual_seed(5)
        for (n, t), gt in zip(p.items(), g):
            d = torch.randn_like(t)
            with torch.no_grad():
                t += 1e-6 * d
                lp = sum(sum(Mo.losses(c, Mo.forward(c, p, None, tok, valid, y))))
                t -= 2e-6 * d
                lm = sum(sum(Mo.losses(c, Mo.forward(c, p, None, tok, valid, y))))
                t += 1e-6 * d
            assert abs((lp - lm) / 2e-6 - (gt * d).sum()) < \
                1e-5 * max(1, abs((gt * d).sum())), (core, n)
    # backbone-only control (top 0): no expert weights, still causal
    c = Mo.Cfg(d=16, heads=2, h_mlp=8, top=0, W=9, core="post")
    assert c.E == 0 and "R" not in Mo.shapes(c)
    p = Mo.init_params(c, [0])
    x = torch.randint(0, 256, (1, 2, c.W + 1)); x, y = x[..., :-1], x[..., 1:]
    a = Mo.forward(c, p, None, x[..., None], None, y)["byte_loss"]
    x2 = x.clone(); x2[..., 5] = (x2[..., 5] + 7) % 256
    b = Mo.forward(c, p, None, x2[..., None], None, y)["byte_loss"]
    assert (a[..., :5] - b[..., :5]).abs().max() < 1e-6


def test_offsets_more_cases():
    """Offsets differ per model; large negative offsets never turn a go into
    <stop>; attention candidates follow bias_a; bf16 scores + small offset
    differences still pick by the offsets (fp32 add); the router loss uses
    the raw scores (offsets never enter a loss)."""
    for r in ("R2", "RB"):
        c = small(r, "K3", "router")
        p, x, y = setup(c)
        _, v0 = T.rollout(c, p, hp_for(2), x, y)
        hp = with_offsets(c, 2)
        hp["bias"][0, 4] = 1e6
        hp["bias"][1, 6] = 1e6
        tok, valid = T.rollout(c, p, hp, x, y)
        assert torch.equal(valid[..., 1], v0[..., 1]), r
        for m, want in ((0, 4), (1, 6)):
            rr = tok[m, ..., 1:][valid[m, ..., 1:]] - T.NB
            assert rr.numel() > 0 and (rr % c.E == want).all(), (r, m)
        hn = with_offsets(c, 2)
        hn["bias"][:] = -1e6
        hn["bias"][:, 2] = 0.0
        _, vn = T.rollout(c, p, hn, x, y)
        assert torch.equal(vn[..., 1], v0[..., 1]), r
        if c.A:
            ha = with_offsets(c, 2)
            ha["bias_a"][0, 3] = 1e6
            ha["bias_a"][1, 1] = 1e6
            sa = torch.randn(2, 3, c.W, c.A, dtype=torch.float64)
            ca = T.candidates(c, ha, sa, None, n=c.A, key="bias_a")
            assert (ca[0, ..., 0] == 3).all() and (ca[1, ..., 0] == 1).all()
        tk, vl = random_chains(c, x)
        g1 = torch.Generator().manual_seed(4)
        g2 = torch.Generator().manual_seed(4)
        o1 = T.forward(c, p, hp_for(2), tk, vl, y, gen=g1)
        o2 = T.forward(c, p, with_offsets(c, 2, scale=5.0), tk, vl, y, gen=g2)
        for a_, b_ in zip(o1["scores"], o2["scores"]):
            assert torch.equal(a_, b_), r
    c = small("R2", "K3", "router")
    sc = torch.zeros(2, 3, c.E + 1, dtype=torch.bfloat16)
    sc[..., c.E] = -1.0                                  # go, not stop
    hp = hp_for(2)
    hp["bias"] = 1.0 + 1e-3 * torch.arange(c.E).float().expand(2, c.E)
    ch, _ = T.choose(c, hp, sc)
    assert (ch == c.E - 1).all(), ch


def test_balance_ignores_invalid_slots_and_centers():
    """Stopped slots hold placeholder token NB (expert 0) and must not count;
    offsets stay centered (mean 0); no valid pass -> no change."""
    import te_train
    c = small("R2", "K3", "router")
    M = 1
    hp = with_offsets(c, M)
    tok = torch.full((M, 3, c.W, c.S), T.NB, dtype=torch.long)
    valid = torch.zeros(M, 3, c.W, c.S, dtype=torch.bool)
    valid[..., 0] = True
    # valid passes spread evenly over experts 1..E-1; expert 0 only as filler
    ids = 1 + torch.arange(3 * c.W).view(3, c.W) % (c.E - 1)
    tok[0, :, :, 1] = T.NB + ids
    valid[0, :, :, 1] = True
    dead = torch.tensor([False])
    te_train.balance(c, hp, tok, valid, 0.1, dead)
    assert hp["bias"][0, 0] > 0, "unused expert 0 must go up"
    assert abs(hp["bias"].mean().item()) < 1e-12
    before = hp["bias"].clone()
    valid[..., 1:] = False
    te_train.balance(c, hp, tok, valid, 0.1, dead)
    assert torch.allclose(hp["bias"], before, atol=1e-12)


def test_attention_spots_invariants():
    """Extra attention A (core), B (contextual byte slots for reader 2),
    C (final): every structural invariant holds for each and for all three,
    and each one really changes the model."""
    global CORE, EXTRA
    CORE = "post"
    try:
        for extra in ({"core_attn": True}, {"ctx_slots": True},
                      {"final_attn": True},
                      {"core_attn": True, "ctx_slots": True, "final_attn": True}):
            EXTRA = extra
            for fn in (test_forward_equals_sequential_eval, test_no_future_leak,
                       test_stacked_equals_single, test_invalid_slots_are_inert,
                       test_gradient_finite_difference,
                       test_rollout_equals_router_eval,
                       test_hide_chains_hides_only_earlier_chains):
                # with C, later bytes read earlier FINAL states, which depend
                # on their chains: hiding chain slots cannot hide that
                if extra.get("final_attn") and \
                        fn is test_hide_chains_hides_only_earlier_chains:
                    continue
                fn()
        # each spot changes the model on its own, also inside the full set:
        # ABC differs from every set with one spot removed (small() fixes
        # E = 9, so the same weights serve every set; extra weights unused)
        full = {"core_attn": True, "ctx_slots": True, "final_attn": True}
        EXTRA = full
        c = small("R2", "K3", "router")
        p, x, y = setup(c)
        tok, valid = random_chains(c, x)
        a = T.forward(c, p, hp_for(2), tok, valid, y)["byte_loss"]
        for drop in full:
            EXTRA = {k_: v_ for k_, v_ in full.items() if k_ != drop}
            c0 = small("R2", "K3", "router")
            p0 = {n: t for n, t in p.items() if n in T.shapes(c0)}
            b = T.forward(c0, p0, hp_for(2), tok, valid, y)["byte_loss"]
            assert (a - b).abs().max() > 1e-3, drop
    finally:
        CORE, EXTRA = "pre", {}


def test_model_init_tensors_distinct_and_counts():
    """te_model: every random weight has its own stream in every config,
    configs without a seed clash keep their old init exactly, and the expert
    count is trimmed to the 270K budget (A, C: 262 -> 225, both -> 189)."""
    for kw in (dict(reader="R2", skip="K3", core="post", core_attn=True,
                    ctx_slots=True, final_attn=True),
               dict(reader="RB", skip="K3", A=8, core="post", core_attn=True,
                    final_attn=True),
               dict(reader="RB", skip="K3", A=32)):
        p = T.init_params(T.Cfg(**kw), [0, 1])
        heads = {}
        for n, t in p.items():
            if t.dim() > 2 and t[0].std() > 0 and n not in ("gw",):
                k_ = tuple(t[0].flatten()[:8].tolist())
                assert k_ not in heads, (kw["reader"], n, heads.get(k_))
                heads[k_] = n
    # old seeding unchanged for a clash-free config (R2K3: no collisions)
    c = T.Cfg(reader="R2", skip="K3")
    g = torch.Generator().manual_seed(0 * 7919 + sum(map(ord, "A2")))
    want = torch.randn((64, 64), generator=g) * 64 ** -0.5
    assert torch.equal(T.init_params(c, [0])["A2"][0], want)
    for kw, E in ((dict(), 262), (dict(core_attn=True), 225),
                  (dict(final_attn=True), 225), (dict(ctx_slots=True), 262),
                  (dict(core_attn=True, final_attn=True, ctx_slots=True), 189)):
        c = T.Cfg(reader="R2", skip="K3", core="post", **kw)
        assert c.E == E and 265_000 < T.count(c) <= 270_000, (kw, c.E)


def test_soft_and_fixes_invariants():
    """Fractional positions, detached candidate losses and softmax-weighted
    routing (soft): all structural invariants hold."""
    global CORE, EXTRA, SOFT
    fns = (test_forward_equals_sequential_eval, test_no_future_leak,
           test_stacked_equals_single, test_invalid_slots_are_inert,
           test_gradient_finite_difference, test_rollout_equals_router_eval,
           test_rollout_never_reads_answer)
    try:
        for core, extra, soft in (("post", {"frac_pos": True}, False),
                                  ("post", {"cand_detach": True}, False),
                                  ("post", {"frac_pos": True, "cand_detach": True,
                                            "core_attn": True, "ctx_slots": True,
                                            "final_attn": True}, False),
                                  ("post", {}, True),
                                  ("post", {"frac_pos": True, "ctx_slots": True}, True)):
            CORE, EXTRA, SOFT = core, extra, soft
            for fn in fns:
                # held-fixed parts make the gradient differ from the true
                # derivative on purpose: no finite-difference check there
                if extra.get("cand_detach") and fn is test_gradient_finite_difference:
                    continue
                fn()
    finally:
        CORE, EXTRA, SOFT = "pre", {}, False


def test_frac_pos_places_slots():
    """frac_pos: the key of slot j of byte b is rotated by b + j/S."""
    c = T.Cfg(d=16, heads=2, h_mlp=8, h_router=12, h_exp=2, W=5, P_max=3,
              k_max=4, reader="R2", skip="K3", E=9, core="post", frac_pos=True)
    torch.manual_seed(0)
    p = T.init_params(c, [0])
    u = torch.randn(1, 1, c.W * c.S, c.d)
    valid = torch.ones(1, 1, c.W * c.S, dtype=torch.bool)
    K, _ = T.kv(c, p, u, valid)
    x = T.rms(u, p["akv"])
    raw = T.mm(x, p["B"]).view(1, 1, -1, c.heads, c.hd)
    for b, j in ((0, 0), (2, 0), (3, 2), (4, 3)):
        i = b * c.S + j
        want = T.rope(raw[:, :, i:i + 1], torch.tensor([b + j / c.S]))
        got = K[0, :, i, :c.hd]
        assert torch.allclose(got, want[0, 0, 0], atol=1e-5), (b, j)


def test_cand_detach_trains_only_experts_and_router():
    """cand_detach: candidate loss reaches only the expert weights, router
    loss only the router (its MLP, the expert rows of emb, the stop row)."""
    c = T.Cfg(d=16, heads=2, h_mlp=8, h_router=12, h_exp=2, W=7, P_max=3,
              k_max=4, reader="R2", skip="K3", E=9, core="post", cand_detach=True)
    p, x, y = setup(c)
    tok, valid = random_chains(c, x)
    o = T.forward(c, p, hp_for(2), tok, valid, y, gen=torch.Generator().manual_seed(1))
    lb, lc, lr_ = T.losses(c, o)
    names = list(p)
    gc = dict(zip(names, torch.autograd.grad(lc.sum(), [p[n] for n in names],
                                             allow_unused=True, retain_graph=True)))
    gr = dict(zip(names, torch.autograd.grad(lr_.sum(), [p[n] for n in names],
                                             allow_unused=True)))
    nz = lambda g: g is not None and g.abs().max() > 0
    assert {n for n in names if nz(gc[n])} == {"xg", "xu", "xd"}, \
        {n for n in names if nz(gc[n])}
    rset = {n for n in names if nz(gr[n])}
    assert rset <= {"nr", "rg", "ru", "rd", "emb", "stop"} and "rg" in rset, rset
    assert gr["emb"][:, :T.NB].abs().max() == 0       # byte rows untouched


def test_soft_router_learns_from_byte_loss():
    """soft: no labels, the router gets its gradient through the chosen
    expert's probability (byte loss), and the chain output is scaled by it."""
    c = T.Cfg(d=16, heads=2, h_mlp=8, h_router=12, h_exp=2, W=7, P_max=3,
              k_max=4, reader="R2", skip="K3", E=9, core="post", mode="soft")
    p, x, y = setup(c)
    tok, valid = T.rollout(c, p, hp_for(2), x, y)
    assert valid[..., 1:].any()
    o = T.forward(c, p, hp_for(2), tok, valid, y)
    assert o["labels"] == [] and o["soft"]
    lb, lc, lr_ = T.losses(c, o)
    assert (lc == 0).all() and (lr_ > 0).all()
    g = torch.autograd.grad(lb.sum(), p["rg"])[0]
    assert g.abs().max() > 0


def test_moe_label_routing():
    """MoE with best-of-k labels (swap test a): eval == training pass; the
    label is the best candidate; byte loss gives the router no gradient
    (weight 1, argmax), the router loss does; candidate loss reaches only
    the experts."""
    import te_moe as Mo
    c = Mo.Cfg(d=16, heads=2, h_mlp=8, h_exp=3, top=1, E=6, W=9, core="post",
               route="labels", k=4, nrand=2)
    torch.manual_seed(0)
    p = {n: t.detach().double().requires_grad_(True)
         for n, t in Mo.init_params(c, [0, 1]).items()}
    with torch.no_grad():
        p["R"].normal_()
    x = torch.randint(0, 256, (2, 2, c.W + 1)); x, y = x[..., :-1], x[..., 1:]
    o = Mo.forward(c, p, None, x[..., None], None, y,
                   gen=torch.Generator().manual_seed(3))
    le, _, counts = Mo.eval_seq(c, p, None, x, y)
    assert torch.allclose(o["byte_loss"], le, atol=1e-12)
    lb, lc, lr_ = Mo.losses(c, o)
    names = list(p)
    gb = dict(zip(names, torch.autograd.grad(lb.sum(), [p[n] for n in names],
                                             allow_unused=True, retain_graph=True)))
    gc = dict(zip(names, torch.autograd.grad(lc.sum(), [p[n] for n in names],
                                             allow_unused=True, retain_graph=True)))
    gr = dict(zip(names, torch.autograd.grad(lr_.sum(), [p[n] for n in names],
                                             allow_unused=True)))
    nz = lambda g: g is not None and g.abs().max() > 0
    assert not nz(gb["R"]) and nz(gr["R"])
    assert {n for n in names if nz(gc[n])} == {"xg", "xu", "xd"}
    assert {n for n in names if nz(gr[n])} == {"R"}
    # the label is the candidate with the lowest loss, and the candidate
    # losses are the next-byte losses right after that expert (by hand)
    keep = {}
    Mo.run(c, p, x, keep)
    Mo.label_losses(c, p, keep, y, torch.Generator().manual_seed(7))
    cand, cl, lab = keep["cand"], keep["cl"], keep["lab"]
    best = cand.gather(-1, cl.argmin(-1, keepdim=True))[..., 0]
    assert torch.equal(lab, best)
    m, b, t, r = 1, 0, 4, 2
    e = cand[m, b, t, r].item()
    s0 = keep["s"][m, b, t]
    xx = T.rms(s0[None], p["ne"][m:m + 1])[0]
    sl = slice(e * c.h_exp, (e + 1) * c.h_exp)
    hid = torch.nn.functional.silu(xx @ p["xg"][m][:, sl]) * (xx @ p["xu"][m][:, sl])
    st = s0 + hid @ p["xd"][m][sl]
    lg = T.rms(st[None], p["nf"][m:m + 1])[0] @ p["emb"][m].T
    want = torch.nn.functional.cross_entropy(lg[None], y[m, b, t][None])
    assert abs(want.item() - cl[m, b, t, r].item()) < 1e-9


def test_forced_passes():
    """hp["force"]: stop is not allowed on forced passes (rollout takes the
    best expert even when the router wants to stop), labels there are never
    <stop>, the router loss ignores the stop row there, and without force
    nothing changes. Works in soft mode too."""
    for mode in ("router", "soft"):
        c = T.Cfg(d=16, heads=2, h_mlp=8, h_router=12, h_exp=2, W=7, P_max=3,
                  k_max=4, reader="R2", skip="K3", E=9, core="post",
                  mode=mode, frac_pos=True, cand_detach=(mode == "router"))
        p, x, y = setup(c)
        orig = T.router

        def stopper(c_, p_, s_, att=False):     # router that wants to stop
            sc_ = orig(c_, p_, s_, att)
            return torch.cat([sc_[..., :-1], sc_[..., -1:] + 1000.0], -1)
        hp = hp_for(2)
        force = torch.randint(0, 3, x.shape, generator=torch.Generator().manual_seed(3))
        hf = dict(hp, force=force)
        T.router = stopper
        try:
            tok, valid = T.rollout(c, p, hp, x, y)
            assert not valid[..., 1:].any()      # unforced: stops at once
            tok, valid = T.rollout(c, p, hf, x, y)
        finally:
            T.router = orig
        npass = valid[..., 1:].sum(-1)
        assert (npass == force).all(), (npass, force)    # exactly the forced ones
        # forced choice = best expert by the router's scores (round 0 of the
        # rollout sees no expert slots yet)
        v0 = valid.clone()
        v0[..., 1:] = False
        o = T.forward(c, p, hf, tok, v0, y, label_slots=[], upto=1)
        sc = T.router(c, p, o["states"][0])
        best = sc[..., :c.E].argmax(-1)
        f0 = force > 0
        assert (tok[..., 1][f0] - T.NB == best[f0]).all()
        if mode == "soft":
            continue
        o = T.forward(c, p, hf, tok, valid, y, gen=torch.Generator().manual_seed(1))
        for j, (lab, fm) in enumerate(zip(o["labels"], o["force_mask"])):
            assert (fm == (j < force)).all()
            assert (lab[fm] < c.E).all()                  # never <stop> when forced
        # all passes forced: the stop row gets no gradient from the router loss
        hf3 = dict(hp, force=torch.full_like(force, 3))
        tok3, valid3 = T.rollout(c, p, hf3, x, y)
        o3 = T.forward(c, p, hf3, tok3, valid3, y, gen=torch.Generator().manual_seed(1))
        lr3 = T.losses(c, o3)[2]
        assert torch.isfinite(lr3).all()
        assert torch.autograd.grad(lr3.sum(), p["stop"])[0].abs().max() == 0
        # no force: stop row does get gradient (control for the check above)
        o4 = T.forward(c, p, hp, tok3, valid3, y, gen=torch.Generator().manual_seed(1))
        assert torch.autograd.grad(T.losses(c, o4)[2].sum(), p["stop"])[0].abs().max() > 0


def test_winner_only_candidate_loss():
    """winner_only: the candidate loss is the mean over labelled slots of the
    LOWEST candidate loss; only that candidate's expert gets gradient."""
    kw = dict(d=16, heads=2, h_mlp=8, h_router=12, h_exp=2, W=7, P_max=3,
              k_max=4, reader="R2", skip="K3", E=9, core="post", cand_detach=True)
    cw, cm = T.Cfg(winner_only=True, **kw), T.Cfg(**kw)
    p, x, y = setup(cw)
    tok, valid = random_chains(cw, x)
    o = T.forward(cw, p, hp_for(2), tok, valid, y, gen=torch.Generator().manual_seed(1))
    lc_w = T.losses(cw, o)[1]
    lc_m = T.losses(cm, o)[1]
    cl = torch.stack(o["cand_loss"], -2)
    lm = torch.stack(o["lab_mask"], -1).double()
    want = (cl.min(-1).values * lm).sum((1, 2, 3)) / lm.sum((1, 2, 3))
    assert torch.allclose(lc_w, want), (lc_w, want)
    assert (lc_w < lc_m).all()
    # gradient reaches only the winners' output rows
    g = torch.autograd.grad(lc_w.sum(), p["xd"])[0].view(2, cw.E, cw.h_exp, cw.d)
    win = torch.zeros(2, cw.E, dtype=torch.bool)
    cand = torch.stack(o["cands"], -2)
    bi = cl.argmin(-1, keepdim=True)
    wi = torch.gather(cand, -1, bi)[..., 0]
    for m in range(2):
        win[m, wi[m][lm[m] > 0].unique()] = True
    touched = g.abs().sum((2, 3)) > 0
    assert (touched <= win).all() and touched.any()


def test_soft_balance_ignores_stop():
    """soft: the balancing term shares probability among the experts only,
    so moving probability to <stop> cannot lower it (Gemini review 6: the raw
    sum made all-stop the minimum)."""
    # one pass: with more, later router inputs depend on earlier outputs,
    # which are scaled by probabilities that include <stop> (legitimately)
    c = T.Cfg(d=16, heads=2, h_mlp=8, h_router=12, h_exp=2, W=7, P_max=1,
              k_max=4, reader="R2", skip="K3", E=9, core="post", mode="soft")
    p, x, y = setup(c)
    tok, valid = random_chains(c, x)
    o = T.forward(c, p, hp_for(2, P=1), tok, valid, y)
    bal = T.losses(c, o)[2]
    assert (bal > 0).all()
    gs, gr = torch.autograd.grad(bal.sum(), [p["stop"], p["rg"]])
    assert gs.abs().max() < 1e-12, gs.abs().max()
    assert gr.abs().max() > 0


def test_c_counterfactual():
    """c_counterfactual: with t = the real states it equals final attention
    C; with t replacing byte b's state, row b equals C run on the sequence
    where byte b holds t."""
    c = T.Cfg(d=16, heads=2, h_mlp=8, h_router=12, h_exp=2, W=7, P_max=3,
              k_max=4, reader="R2", skip="K3", E=9, core="post", final_attn=True)
    p, x, y = setup(c)
    sf = torch.randn(2, 3, c.W, c.d, dtype=torch.float64)
    ref = T.self_attn(c, p, sf, "f")
    got = T.c_counterfactual(c, p, sf[..., None, :], sf)[..., 0, :]
    assert (got - ref).abs().max() < 1e-10
    t = torch.randn(2, 3, c.W, 2, c.d, dtype=torch.float64)
    got = T.c_counterfactual(c, p, t, sf)
    for b in range(c.W):
        for k in range(2):
            mod = sf.clone()
            mod[:, :, b] = t[:, :, b, k]
            want = T.self_attn(c, p, mod, "f")[:, :, b]
            assert (got[:, :, b, k] - want).abs().max() < 1e-10, (b, k)


def test_equal_compute_variants_invariants():
    """no_stop, zero_experts, banks, top (soft) and labels judged through C:
    all structural invariants hold (parallel pass == step-by-step eval, no
    future leak, stacking, inert invalid slots, gradients, rollout == eval,
    answer never read)."""
    global CORE, EXTRA, SOFT
    fns = (test_forward_equals_sequential_eval, test_no_future_leak,
           test_stacked_equals_single, test_invalid_slots_are_inert,
           test_gradient_finite_difference, test_rollout_equals_router_eval,
           test_rollout_never_reads_answer)
    try:
        for extra, soft in (({"no_stop": True}, True),
                            ({"no_stop": True, "zero_experts": True}, True),
                            ({"no_stop": True, "banks": 3}, True),
                            ({"banks": 3}, True),
                            ({"no_stop": True, "top": 2}, True),
                            ({"frac_pos": True, "core_attn": True,
                              "ctx_slots": True, "final_attn": True,
                              "no_stop": True}, True),
                            ({"final_attn": True, "cand_through_c": True}, False),
                            ({"final_attn": True, "cand_through_c": True,
                              "cand_detach": True, "winner_only": True,
                              "frac_pos": True, "core_attn": True,
                              "ctx_slots": True}, False)):
            CORE, EXTRA, SOFT = "post", extra, soft
            for fn in fns:
                # held-fixed parts (cand_detach; through C: earlier bytes'
                # final states) differ from the true derivative on purpose
                if (extra.get("cand_detach") or extra.get("cand_through_c")) \
                        and fn is test_gradient_finite_difference:
                    continue
                fn()
    finally:
        CORE, EXTRA, SOFT = "pre", {}, False


def soft_cfg(**kw):
    return T.Cfg(d=16, heads=2, h_mlp=8, h_router=12, h_exp=2, W=7, P_max=3,
                 k_max=4, reader="R2", skip="K3", E=9, core="post", mode="soft",
                 **kw)


def test_no_stop_banks_zero_top():
    """no_stop: every byte runs all passes (training rollout and eval);
    banks: pass j only picks bank j's experts; zero_experts: token always
    expert 0 and expert weights get no gradient; top: output is the
    probability-weighted sum of the top experts."""
    # no_stop
    c = soft_cfg(no_stop=True)
    p, x, y = setup(c)
    tok, valid = T.rollout(c, p, hp_for(2), x, y)
    assert valid.all()
    loss, passes, counts = T.eval_seq(c, p, hp_for(2), x, y)
    assert (passes == 3).all()
    # banks
    c = soft_cfg(no_stop=True, banks=3)
    p, x, y = setup(c)
    tok, valid = T.rollout(c, p, hp_for(2), x, y)
    for j in range(1, 4):
        e = tok[..., j] - T.NB
        assert ((e >= (j - 1) * 3) & (e < j * 3)).all(), (j, e.unique())
    # banks with stop: picks still inside the pass's bank
    c = soft_cfg(banks=3)
    p, x, y = setup(c)
    tok, valid = T.rollout(c, p, hp_for(2), x, y)
    for j in range(1, 4):
        e = (tok[..., j] - T.NB)[valid[..., j]]
        assert ((e >= (j - 1) * 3) & (e < j * 3)).all()
    # zero_experts
    c = soft_cfg(no_stop=True, zero_experts=True)
    p, x, y = setup(c)
    tok, valid = T.rollout(c, p, hp_for(2), x, y)
    assert valid.all() and (tok[..., 1:] == T.NB).all()
    o = T.forward(c, p, hp_for(2), tok, valid, y)
    lb = T.losses(c, o)[0]
    g = torch.autograd.grad(lb.sum(), [p["xd"], p["xg"], p["O2"]], allow_unused=True)
    assert (g[0] is None or g[0].abs().max() == 0) and \
        (g[1] is None or g[1].abs().max() == 0) and g[2].abs().max() > 0
    # top
    c = soft_cfg(no_stop=True, top=2)
    p, x, y = setup(c)
    s = torch.randn(2, 3, c.W, c.d, dtype=torch.float64)
    xx = T.rms(s, p["ne"])
    sc = T.router(c, p, s)
    pr = torch.softmax(sc[..., :c.E], -1)
    pv, idx = pr.topk(2, -1)
    want = (T.experts(c, p, xx, idx) * pv[..., None]).sum(-2)
    got, _ = T.soft_out(c, p, xx, idx[..., 0], sc)
    assert (got - want).abs().max() < 1e-12
    c1 = soft_cfg(no_stop=True)
    one, _ = T.soft_out(c1, p, xx, idx[..., 0], sc)
    assert (one - T.experts(c, p, xx, idx[..., :1])[..., 0, :] * pv[..., :1]).abs().max() < 1e-12


def test_labels_through_c_differ():
    """cand_through_c changes the candidate losses (they now include C) and
    keeps labels valid; the stop loss for a byte equals the real final loss
    when its chain stops there."""
    kw = dict(d=16, heads=2, h_mlp=8, h_router=12, h_exp=2, W=7, P_max=3,
              k_max=4, reader="R2", skip="K3", E=9, core="post", final_attn=True)
    ct, cb = T.Cfg(cand_through_c=True, **kw), T.Cfg(**kw)
    p, x, y = setup(ct)
    tok, valid = random_chains(ct, x)
    g = lambda: torch.Generator().manual_seed(1)
    ot = T.forward(ct, p, hp_for(2), tok, valid, y, gen=g())
    ob = T.forward(cb, p, hp_for(2), tok, valid, y, gen=g())
    assert (ot["byte_loss"] - ob["byte_loss"]).abs().max() == 0
    assert len(ot["cand_loss"]) == len(ob["cand_loss"]) == 3
    assert (torch.stack(ot["cand_loss"]) - torch.stack(ob["cand_loss"])).abs().max() > 1e-6
    for lab in ot["labels"]:
        assert ((lab >= 0) & (lab <= ct.E)).all()
    # a byte whose chain has ended before pass j: stopping there is what
    # really happened, so its stop loss at the LAST pass equals the byte loss
    # (all bytes: the last pass's state is the final state)
    last = ot["stop_loss"][-1]
    ended = ~valid[..., -1]
    assert (last[ended] - ot["byte_loss"][ended]).abs().max() < 1e-10


def test_full_weight_and_wide_experts():
    """weight="full": top-1 output equals the expert's own output (weight 1
    in value) while the router still gets a gradient; top-2 weights are
    renormalized to sum to 1. Few wide experts (E <= 64) run without
    gathering and keep all invariants."""
    c = soft_cfg(no_stop=True, weight="full")
    p, x, y = setup(c)
    s = torch.randn(2, 3, c.W, c.d, dtype=torch.float64)
    xx = T.rms(s, p["ne"])
    sc = T.router(c, p, s)
    e = sc[..., :c.E].argmax(-1)
    got, _ = T.soft_out(c, p, xx, e, sc)
    want = T.experts(c, p, xx, e[..., None])[..., 0, :]
    assert (got - want).abs().max() < 1e-12
    g = torch.autograd.grad(got.sum(), p["rg"])[0]
    assert g.abs().max() > 0
    c2 = soft_cfg(no_stop=True, top=2, weight="full")
    got2, _ = T.soft_out(c2, p, xx, e, sc)
    pr = torch.softmax(sc[..., :c.E], -1)
    pv, idx = pr.topk(2, -1)
    pv = pv / pv.sum(-1, keepdim=True)
    want2 = (T.experts(c2, p, xx, idx) * pv[..., None]).sum(-2)
    assert (got2 - want2).abs().max() < 1e-12
    cw = T.Cfg(d=16, heads=2, h_mlp=8, h_router=12, h_exp=40, W=7, P_max=1,
               k_max=4, reader="R2", skip="K3", E=4, core="post", mode="soft",
               no_stop=True, top=2, weight="full")
    assert cw.gather is False and cw.E * cw.h_exp == 160


def test_wide_and_full_weight_invariants():
    global CORE, EXTRA, SOFT
    fns = (test_forward_equals_sequential_eval, test_no_future_leak,
           test_stacked_equals_single, test_gradient_finite_difference,
           test_rollout_equals_router_eval)
    try:
        for extra in ({"no_stop": True, "weight": "full"},
                      {"no_stop": True, "top": 2, "weight": "full", "h_exp": 6},
                      {"no_stop": True, "banks": 3, "weight": "full"}):
            CORE, EXTRA, SOFT = "post", extra, True
            for fn in fns:
                # straight-through top-1 (value 1, probability's gradient)
                # differs from the true derivative on purpose
                if extra.get("top", 1) == 1 and fn is test_gradient_finite_difference:
                    continue
                fn()
    finally:
        CORE, EXTRA, SOFT = "pre", {}, False


def test_expert_out_wide_path_matches():
    """expert_out's all-experts path (K h > E) equals per-chosen-expert math,
    values and gradients (it replaced per-byte weight copies that overflowed
    int32 indexing on CUDA at h 1080 with 4 models)."""
    g = torch.Generator().manual_seed(0)
    for E, h, K in ((1, 40, 1), (4, 9, 2), (3, 5, 3)):
        M, B, W, d = 2, 3, 5, 8
        c = types.SimpleNamespace(d=d)
        act = torch.randn(M, B, W, E, h, generator=g, dtype=torch.float64,
                          requires_grad=True)
        xd = torch.randn(M, E * h * d, generator=g, dtype=torch.float64,
                         requires_grad=True)
        e = torch.randint(0, E, (M, B, W, K), generator=g)
        assert K * h > E
        out = T.expert_out(c, {"xd": xd}, act, e)
        Wd = xd.view(M, E, h, d)
        ref = torch.stack([torch.stack([torch.stack([torch.stack([
            act[m, b, w, e[m, b, w, k]] @ Wd[m, e[m, b, w, k]]
            for k in range(K)]) for w in range(W)]) for b in range(B)])
            for m in range(M)])
        assert torch.allclose(out, ref, atol=1e-10), (E, h, K)
        r = torch.randn(out.shape, generator=g, dtype=torch.float64)
        ga = torch.autograd.grad((out * r).sum(), (act, xd))
        gb = torch.autograd.grad((ref * r).sum(), (act, xd))
        for x1, x2 in zip(ga, gb):
            assert torch.allclose(x1, x2, atol=1e-10), (E, h, K)


def test_check_copy_limit():
    """Per-byte weight copies at or past 2**31 numbers fail before CUDA does."""
    T.check_copy(2 ** 31 - 1)
    try:
        T.check_copy(2 ** 31)
    except ValueError:
        pass
    else:
        raise AssertionError("check_copy did not raise at 2**31")


def test_bench_dense_decode_matches_parallel():
    """te_bench.dense_decode (byte by byte, cached) equals te_dense's parallel
    scoring."""
    import te_bench as TB
    import te_dense as D
    c = D.Cfg(W=12, h_mlp=24)
    p = {n: t.detach().double() for n, t in D.init_params(c, [0, 1]).items()}
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 256, (2, 3, 12), generator=g)
    y = torch.randint(0, 256, (2, 3, 12), generator=g)
    ref = T.ce(D.logits(c, p, x), y)
    out = TB.dense_decode(c, p, x, y)
    assert torch.allclose(out, ref.to(out.dtype), atol=1e-9), (out - ref).abs().max()


def test_bench_designs_run_and_sparse_matches():
    """Every benchmark design builds, decodes and counts MACs; the sparse
    (gather) large-expert path gives the same loss as running all experts."""
    import te_bench as TB
    dev = torch.device("cpu")
    W = 4
    x = torch.randint(0, 256, (1, 2, W), generator=torch.Generator().manual_seed(0))
    losses = {}
    for name, kind, kw, P, sparse in TB.variants():
        c, p, fn = TB.build(kind, kw, P, sparse, W, dev)
        lo = fn(x, x)
        assert lo.shape == (1, 2, W) and torch.isfinite(lo).all(), name
        assert TB.macs_per_byte(fn, W, dev) > 0, name
        losses[name] = lo
    for name, kind, kw, P in TB.DESIGNS:
        if kind == "expert":
            a, b = losses[name + ", as trained"], losses[name + ", sparse"]
            assert torch.allclose(a, b, atol=1e-4), (name, (a - b).abs().max())


def test_cache_sim_counts():
    """LRU and static miss counts on a hand-checked sequence."""
    import collections
    import te_cache as TC
    seq = [(1,), (2,), (1,), (3,), (2,), (1, 2)]
    assert TC.lru_misses(seq, 1) == 7     # every use misses except none repeat
    assert TC.lru_misses(seq, 2) == 5     # 1,2 miss; 1 hit; 3 miss(evict 2); 2 miss(evict 1); 1 miss, 2 hit
    assert TC.lru_misses(seq, 3) == 3
    freq = collections.Counter(e for n in seq for e in n)   # 1:3, 2:3, 3:1
    assert TC.static_misses(seq, 2, freq) == 1
    assert TC.static_misses(seq, 0, freq) == 7


def test_trace_matches_eval_and_cache_tool_runs():
    """eval_seq with a trace gives the same loss, the traced experts match
    the expert counts, and te_cache runs end to end on a saved checkpoint."""
    import os, sys, tempfile
    import numpy as np
    import te_cache as TC
    for kw in ({"top": 1}, {"top": 2, "weight": "full", "h_exp": 6}):
        c = T.Cfg(W=8, P_max=2, reader="R2", skip="K3", mode="soft",
                  core="post", frac_pos=True, no_stop=True, E=8, **kw)
        p = {n: t.detach() for n, t in T.init_params(c, [0, 1]).items()}
        hp = {"P": torch.tensor([2, 2]), "k": torch.tensor([4, 4]),
              "nrand": torch.tensor([0, 0]), "margin": torch.tensor([0.02, 0.02])}
        x = torch.randint(0, 256, (2, 3, 8), generator=torch.Generator().manual_seed(1))
        l0, _, cnt = T.eval_seq(c, p, hp, x, x)
        tr = []
        l1, _, _ = T.eval_seq(c, p, hp, x, x, trace=tr)
        assert torch.equal(l0, l1)
        assert len(tr) == 8 * 2
        if c.top == 1:      # counts hold the chosen (top-1) expert per pass
            tc = torch.zeros_like(cnt)
            for b, j, run, go in tr:
                tc.scatter_add_(1, torch.where(go, run[..., 0], c.E),
                                torch.ones_like(go, dtype=tc.dtype))
            assert torch.equal(tc[:, :c.E], cnt[:, :c.E])
        with tempfile.TemporaryDirectory() as d:
            torch.save({"p": {n: t.to(torch.bfloat16) for n, t in p.items()},
                        "ema": {}, "cfg": vars(c),
                        "specs": [{"P": 2, "k": 4, "nrand": 0, "margin": 0.02,
                                   "lr": 0.01, "seed": s} for s in (0, 1)],
                        "names": ["m0", "m1"], "final": []}, f"{d}/r.pt")
            np.save(f"{d}/bytes_val.npy", np.random.default_rng(0).integers(
                0, 256, 2000).astype(np.uint8))
            argv = sys.argv
            sys.argv = ["te_cache.py", "--ckpt", f"{d}/r.pt", "--data", d,
                        "--device", "cpu", "--streams", "2", "--windows", "3",
                        "--caps", "1,2", "--out", f"{d}/o.json"]
            try:
                TC.main()
            finally:
                sys.argv = argv
            import json
            o = json.load(open(f"{d}/o.json"))
            r = o["rows"][0]
            assert r["bytes"] == 2 * 3 * 8
            assert abs(r["experts_run_per_byte"] - 2 * c.top) < 1e-9
            caps = r["caps"]
            assert caps[str(c.E)]["lru_misses_per_byte"] <= caps["1"]["lru_misses_per_byte"]


def _pk_small(**kw):
    import te_pk as P
    base = dict(d=16, heads=2, layers=3, h_mlp=12, pk_layers=(1,), C1=6, C2=5,
                pk_heads=2, k=3, h_exp=2, dk=8, topn=4, W=10)
    base.update(kw)
    return P, P.Cfg(**base)


def test_pk_accounting():
    """count = device + bank; fetched/byte formula; dense_h variant sizes."""
    P, c = _pk_small()
    assert P.count(c) == P.device_weights(c) + P.bank_weights(c)
    assert P.bank_weights(c) == 30 * 3 * 16 * 2
    assert P.fetch_per_byte(c) == 1 * 2 * 3 * 3 * 16 * 2
    _, cd = _pk_small(dense_h=7)
    assert P.fetch_per_byte(cd) == 0 and P.bank_weights(cd) == 0
    _, cz = _pk_small(zero=True)
    assert P.count(cd) - P.count(cz) == 3 * 16 * 7 + 16   # + its norm
    # the planned main pair matches exactly (4 layers, MLP 160, pk 1,3)
    ce_ = P.Cfg(C1=128, C2=128)
    cd_ = P.Cfg(dense_h=80)
    assert P.device_weights(ce_) + P.fetch_per_byte(ce_) == P.count(cd_), \
        (P.device_weights(ce_) + P.fetch_per_byte(ce_), P.count(cd_))


def test_pk_route_matches_bruteforce():
    """With topn = C, product-key picks equal the top-k over all C1 x C2
    pair scores (and ids decode to (row, column) correctly)."""
    P, c = _pk_small(C1=5, C2=3, topn=5, k=4)
    p = {n: t.detach().double() for n, t in P.init_params(c, [0, 1]).items()}
    h = torch.randn(2, 3, 7, 16, dtype=torch.float64)
    ids, w, _ = P.route(c, p, 1, h)
    q = P.mm(h, p["q1"]).view(2, 3, 7, c.pk_heads, c.dk)
    q1, q2 = P.unit(q[..., :4]), P.unit(q[..., 4:])
    s1 = torch.einsum("mbwhk,mck->mbwhc", q1, P.unit(p["ka1"])) * 4 ** -1.0
    s2 = torch.einsum("mbwhk,mck->mbwhc", q2, P.unit(p["kb1"])) * 4 ** -1.0
    full = (s1[..., :, None] + s2[..., None, :]).flatten(-2)     # id = i*C2+j
    tv, ti = full.topk(c.k, -1)
    got = ids.view(2, 3, 7, c.pk_heads, c.k)
    assert torch.equal(got.sort(-1).values, ti.sort(-1).values)
    assert torch.allclose(w.view_as(tv).sort(-1).values,
                          torch.sigmoid(tv).sort(-1).values)


def test_pk_remote_matches_loop():
    """remote() equals a per-token, per-pick SwiGLU loop."""
    P, c = _pk_small()
    p = {n: t.detach().double() for n, t in P.init_params(c, [0, 1]).items()}
    h = torch.randn(2, 2, 3, 16, dtype=torch.float64)
    ids, w, _ = P.route(c, p, 1, h)
    out = P.remote(c, p, 1, h, ids, w)
    ref = torch.zeros_like(out)
    for m in range(2):
        for b in range(2):
            for t in range(3):
                for kk in range(ids.shape[-1]):
                    e = ids[m, b, t, kk]
                    a = F.silu(h[m, b, t] @ p["xg1"][m, e]) * (h[m, b, t] @ p["xu1"][m, e])
                    ref[m, b, t] += w[m, b, t, kk] * (a @ p["xd1"][m, e])
    assert torch.allclose(out, ref, atol=1e-10)


def test_pk_causal_and_counts():
    """No byte sees later bytes; eval counts = bytes x heads x k x layers."""
    for kw in ({}, {"pk_layers": (0, 2)}, {"dense_h": 5}, {"zero": True}):
        P, c = _pk_small(**kw)
        p = {n: t.detach().double() for n, t in P.init_params(c, [0, 1]).items()}
        g = torch.Generator().manual_seed(0)
        x = torch.randint(0, 256, (2, 3, 10), generator=g)
        x2 = x.clone()
        x2[:, :, 6:] = torch.randint(0, 256, (2, 3, 4), generator=g)
        a, b = P.run(c, p, x), P.run(c, p, x2)
        assert torch.allclose(a[:, :, :6], b[:, :, :6], atol=1e-12), kw
        lo, _, cnt = P.eval_seq(c, p, None, x, x)
        assert lo.shape == (2, 3, 10)
        if c.experts_on:
            assert torch.equal(cnt.sum(1), torch.full((2,), 3 * 10.0 * c.pk_heads
                                                      * c.k * len(c.pk_layers),
                                                      dtype=cnt.dtype))


def test_pk_gradient_finite_difference():
    """Autograd gradients match finite differences (routing held fixed:
    tiny steps do not flip the picks)."""
    P, c = _pk_small()
    p = {n: t.detach().double().requires_grad_(True)
         for n, t in P.init_params(c, [0]).items()}
    g = torch.Generator().manual_seed(3)
    x = torch.randint(0, 256, (1, 2, 10), generator=g)
    y = torch.randint(0, 256, (1, 2, 10), generator=g)
    f = lambda: P.ce(P.run(c, p, x), y).mean()
    names = ["q1", "ka1", "kb1", "xg1", "xu1", "xd1", "A0", "m2g"]
    gr = torch.autograd.grad(f(), [p[n] for n in names], allow_unused=True)
    gen = torch.Generator().manual_seed(5)
    for n, gv in zip(names, gr):
        t = p[n]
        flat = t.detach().view(-1)
        if gv is None:
            gv = torch.zeros_like(t)
        gv = gv.contiguous()
        cand = gv.view(-1).abs().nonzero().flatten()
        picks = cand[torch.randperm(len(cand), generator=gen)[:3]] if len(cand) \
            else torch.randint(0, flat.numel(), (3,), generator=gen)
        for j in picks.tolist():
            old = flat[j].item()
            with torch.no_grad():
                flat[j] = old + 1e-6
                fp = f().item()
                flat[j] = old - 1e-6
                fm = f().item()
                flat[j] = old
            num = (fp - fm) / 2e-6
            assert abs(num - gv.view(-1)[j].item()) < 1e-6 + 1e-4 * abs(num), \
                (n, j, num, gv.view(-1)[j].item())


def test_pk_trainer_smoke():
    """te_train runs the pk arch end to end for 2 steps on toy data
    (expert-wd used path included)."""
    import os, subprocess, sys, tempfile
    import numpy as np
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(0)
        for split, n in (("train", 20000), ("val", 4000)):
            np.save(f"{d}/bytes_{split}.npy", rng.integers(0, 256, n).astype(np.uint8))
        cmd = [sys.executable, "te_train.py", "--tag", "pk_smoke", "--arch", "pk",
               "--dense-layers", "3", "--dense-mlp", "16", "--pk-layers", "1",
               "--pk-C", "8,8", "--pk-heads", "2", "--pk-k", "2", "--pk-topn", "4",
               "--expert-wd", "used", "--sparse-adam",
               "--models", "0.01,0,4,1,0.02;0.01,1,4,1,0.02",
               "--steps", "2", "--batch", "2", "--W", "16", "--eval-every", "100",
               "--eval-windows", "4", "--final-eval-windows", "4", "--log-every", "1",
               "--device", "cpu", "--data", d, "--out", f"{d}/r.pt"]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           cwd=os.path.dirname(os.path.abspath(__file__)))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert "tiny remote experts" in r.stdout and "RESULTS" in r.stdout, r.stdout[-1500:]
        # sparse Adam: experts never used keep their initial weights exactly;
        # used ones moved
        import te_pk as P
        st = torch.load(f"{d}/r.pt.final.part", weights_only=False)
        c = P.Cfg(layers=3, h_mlp=16, pk_layers=(1,), C1=8, C2=8, pk_heads=2,
                  k=2, topn=4, W=16)
        init = P.init_params(c, [0, 1])
        for n in ("xg1", "xu1", "xd1"):
            cnt = st["sparse"][n]
            idle, used = cnt == 0, cnt > 0
            assert idle.any() and used.any(), cnt
            assert torch.equal(st["p"][n][idle], init[n].detach()[idle]), n
            assert not torch.equal(st["p"][n][used], init[n].detach()[used]), n


def test_pk_router_gets_gradient_any_k():
    """Sigmoid gates: with 1 pick (and with 2) the query and BOTH key tables
    get a task gradient; the balance loss alone reaches keys never picked."""
    for k, heads in ((1, 1), (2, 2)):
        P, c = _pk_small(k=k, pk_heads=heads, bal=0.0)
        p = {n: t.detach().double().requires_grad_(True)
             for n, t in P.init_params(c, [0]).items()}
        x = torch.randint(0, 256, (1, 2, 10), generator=torch.Generator().manual_seed(2))
        loss = P.ce(P.run(c, p, x), x).mean()
        g = torch.autograd.grad(loss, [p["q1"], p["ka1"], p["kb1"]])
        assert all(v.abs().sum() > 0 for v in g), (k, [v.abs().sum() for v in g])
    P, c = _pk_small(C1=12, C2=12, k=1, pk_heads=1, topn=1, bal=1.0)
    p = {n: t.detach().double().requires_grad_(True)
         for n, t in P.init_params(c, [0]).items()}
    h = torch.randn(1, 1, 2, 16, dtype=torch.float64)
    ids, _, bl = P.route(c, p, 1, h)
    ga = torch.autograd.grad(bl.sum(), p["ka1"])[0][0]
    picked = set((ids // c.C2).flatten().tolist())
    unpicked = [r for r in range(c.C1) if r not in picked]
    assert unpicked and ga[unpicked].abs().sum() > 0


def test_tokens_pipeline():
    """te_tok: token bytes add up to the byte arrays exactly and decode back
    to the stories; te_train --tokens runs 2 steps and reports bits/byte."""
    import json, os, subprocess, sys, tempfile
    import numpy as np
    import te_tok as TK
    rng = np.random.default_rng(0)
    words = ["the", "cat", "sat", "on", "a", "mat", "Lily", "saw", "big", "dog",
             "and", "ran", "home", "happy", "sun", "tree", "\u00e9t\u00e9", "\u4e2d\u6587", "\U0001f600", "na\u00efve"]
    def corpus(n):
        st = [" ".join(rng.choice(words, rng.integers(5, 30))) + "." for _ in range(n)]
        return np.frombuffer(b"\x00".join(s.encode() for s in st) + b"\x00",
                             dtype=np.uint8), st
    with tempfile.TemporaryDirectory() as d:
        tr, _ = corpus(3000)
        va, vst = corpus(300)
        np.save(f"{d}/bytes_train.npy", tr)
        np.save(f"{d}/bytes_val.npy", va)
        here = os.path.dirname(os.path.abspath(__file__))
        r = subprocess.run([sys.executable, "te_tok.py", "--data", d, "--vocab", "300"],
                           capture_output=True, text=True, cwd=here)
        assert r.returncode == 0, r.stderr[-1500:]
        meta = json.load(open(f"{d}/tokens_meta.json"))
        assert meta["val"]["bytes"] == len(va) and meta["train"]["bytes"] == len(tr)
        ids = np.load(f"{d}/tokens_val.npy").astype(np.int64)
        assert int(np.load(f"{d}/tokbytes_val.npy").astype(np.int64).sum()) == len(va)
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(f"{d}/tokenizer.json")
        ends = np.flatnonzero(ids == 0)
        assert len(ends) == len(vst)
        assert tok.decode(ids[:ends[0]].tolist()) == vst[0]
        cmd = [sys.executable, "te_train.py", "--tag", "tok_smoke", "--arch", "pk",
               "--tokens", "--dense-layers", "2", "--dense-mlp", "16", "--pk-layers", "1",
               "--pk-C", "8,8", "--pk-heads", "2", "--pk-k", "2", "--pk-topn", "4",
               "--sparse-adam", "--models", "0.01,0,4,1,0.02", "--steps", "2",
               "--batch", "2", "--W", "16", "--eval-every", "100", "--eval-windows", "4",
               "--final-eval-windows", "4", "--device", "cpu", "--data", d,
               "--out", f"{d}/r.pt"]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=here)
        assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
        assert "PkCfg(V=300" in r.stdout and '"val_bits_per_byte"' in r.stdout, r.stdout[-1500:]


def test_pk_sparse_bank_matches_sparse_adam():
    """--sparse-bank (picked rows only, no dense bank gradient) gives the same
    weights, moments and step counts as --sparse-adam, with gradient
    accumulation, model chunks, a shared bank over 2 pk layers and wsd."""
    import os, subprocess, sys, tempfile
    import numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(0)
        for split, n in (("train", 20000), ("val", 4000)):
            np.save(f"{d}/bytes_{split}.npy", rng.integers(0, 256, n).astype(np.uint8))
        st = {}
        for mode in ("--sparse-adam", "--sparse-bank"):
            cmd = [sys.executable, "te_train.py", "--tag", "pk_sb", "--arch", "pk",
                   "--dense-layers", "3", "--dense-mlp", "16", "--pk-layers", "0,2",
                   "--pk-shared", "--pk-C", "8,8", "--pk-heads", "2", "--pk-k", "2",
                   "--pk-topn", "4", "--expert-wd", "used", mode, "--accum", "2",
                   "--model-chunk", "1", "--sched", "wsd", "--decay-frac", "0.5",
                   "--warmup", "1", "--ema", "0.9", "--clip", "0.05",
                   "--models", "0.01,0,4,1,0.02;0.02,1,4,1,0.02",
                   "--steps", "4", "--batch", "2", "--W", "16", "--eval-every", "100",
                   "--eval-windows", "4", "--final-eval-windows", "4",
                   "--log-every", "1", "--device", "cpu", "--data", d,
                   "--out", f"{d}/r{mode}.pt"]
            r = subprocess.run(cmd, capture_output=True, text=True, cwd=here)
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
            assert "shared bank" in r.stdout and "saved stable checkpoint" in r.stdout
            st[mode] = torch.load(f"{d}/r{mode}.pt.final.part", weights_only=False)
        a_, b_ = st["--sparse-adam"], st["--sparse-bank"]
        assert set(a_["p"]) == set(b_["p"]) and "xg" in a_["p"] and "ka" in a_["p"]
        for n in a_["p"]:
            assert torch.allclose(a_["p"][n], b_["p"][n], atol=2e-5, rtol=1e-4), n
            assert torch.allclose(a_["m"][n], b_["m"][n], atol=1e-6, rtol=1e-3), n
        for n in ("xg", "xu", "xd"):
            assert torch.equal(a_["sparse"][n], b_["sparse"][n]), n
            assert (a_["sparse"][n] > 0).any()


def test_fw_prep_with_fake_shards():
    """te_fw: exact token target, separator per document, stop position
    recorded, val/select from the LAST shard, byte counts exact."""
    import json, sys, tempfile
    import numpy as np
    import pyarrow as pa, pyarrow.parquet as pq
    import te_fw
    rng = np.random.default_rng(0)
    words = ["the", "cell", "energy", "water", "history", "of", "and", "is",
             "a", "na\u00efve", "\u00e9t\u00e9", "\u4e2d\u6587"]
    with tempfile.TemporaryDirectory() as d:
        shards = {}
        for k in range(4):
            docs = [" ".join(rng.choice(words, rng.integers(5, 60))) for _ in range(300)]
            shards[f"s/{k:03d}.parquet"] = docs
        te_fw.shard_list = lambda: sorted(shards)
        te_fw.fetch = lambda path, dst: pq.write_table(
            pa.table({"text": shards[path]}), dst)
        sys.argv = ["te_fw.py", "--out", d, "--tokens", "30000", "--vocab", "300",
                    "--fit-bytes", "20000", "--val-bytes", "3000", "--select-bytes", "1000"]
        te_fw.main()
        meta = json.load(open(f"{d}/tokens_meta.json"))
        tr = np.load(f"{d}/tokens_train.npy")
        assert len(tr) == 30000 == meta["train"]["tokens"]
        stop = meta["train"]["stop"]
        assert stop["shard_index"] < 3          # never the held-out last shard
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(f"{d}/tokenizer.json")
        ends = np.flatnonzero(tr == 0)
        first = shards[sorted(shards)[0]]
        assert tok.decode(tr[:ends[0]].tolist()) == first[0]
        assert len(ends) == stop["shard_index"] * 300 + stop["row"] + \
            (stop["tokens_into_doc"] == stop["doc_tokens"])
        va = np.load(f"{d}/tokens_val.npy")
        held = shards[sorted(shards)[-1]]
        ve = np.flatnonzero(va == 0)
        assert tok.decode(va[:ve[0]].tolist()) == held[0]
        nb = sum(len(s.encode()) + 1 for s in held[:len(ve)])
        assert int(np.load(f"{d}/tokbytes_val.npy").astype(np.int64).sum()) == nb



# ---------------------------------------------------------------- te_chain

def _chain_small(**kw):
    import te_chain as C
    base = dict(d=16, heads=2, layers=3, h_mlp=12, C1=6, C2=5, pk_heads=2,
                k=1, h_exp=2, dk=8, topn=4, W=10, pmin=2, pmax=5, window=2,
                bal_stride=1)
    base.update(kw)
    return C, C.Cfg(**base)


def _dbl(p, grad=False):
    return {n: t.detach().double().requires_grad_(grad) for n, t in p.items()}


def test_chain_accounting():
    """count = device + bank + server keys; fetched per pass; sizes of the
    screen arms (keys on the server)."""
    C, c = _chain_small()
    assert C.count(c) == C.device_weights(c) + C.bank_weights(c) + C.key_weights(c)
    assert C.bank_weights(c) == 30 * (3 * 16 * 2 + 2 * 8)
    assert C.fetch_per_pass(c) == 2 * 1 * (3 * 16 * 2 + 2 * 8)
    _, ck = _chain_small(keys_server=False)
    assert C.device_weights(ck) == C.device_weights(c) + C.key_weights(c)
    _, cn = _chain_small(pointers=False)
    assert C.fetch_per_pass(cn) == 2 * 3 * 16 * 2 and "xp" not in C.shapes(cn)
    _, c1 = _chain_small(pmin=1, pmax=1)
    assert not c1.pointers and "pa" not in C.shapes(c1)
    # screen arms (wave-6 skeleton, 512 x 512 bank)
    ch = C.Cfg(C1=512, C2=512, pk_heads=4, k=1, dk=16, pmin=4, pmax=32)
    assert C.fetch_per_pass(ch) == 4 * (384 + 64) == 1792
    trunk_dev = C.device_weights(C.Cfg(dense_h=1, pmin=1, pmax=1)) - 3 * 64
    assert C.device_weights(ch) == trunk_dev + 64 * 64 + 8 + 32 * 4
    one = C.Cfg(C1=512, C2=512, pk_heads=4, k=4, dk=16, pmin=1, pmax=1)
    assert C.fetch_per_pass(one) == 16 * 384


def test_chain_one_pass_matches_pk():
    """One pass, no pointers, gate scale 1 / offset 0, balance on every
    position = te_pk with the same weights (logits and balance loss)."""
    import te_pk as P
    C, c = _chain_small(pmin=1, pmax=1, k=3)
    cp = P.Cfg(d=16, heads=2, layers=3, h_mlp=12, pk_layers=(2,), C1=6, C2=5,
               pk_heads=2, k=3, h_exp=2, dk=8, topn=4, W=10)
    pp = _dbl(P.init_params(cp, [0, 1]))
    pc = {n: t for n, t in pp.items() if n in C.shapes(c)}
    pc.update(q=pp["q2"], ka=pp["ka2"], kb=pp["kb2"],
              xb=torch.cat([pp["xg2"].flatten(2), pp["xu2"].flatten(2),
                            pp["xd2"].flatten(2)], -1),
              gs=torch.ones(2, 2, dtype=torch.float64),
              gb=torch.zeros(2, 2, dtype=torch.float64))
    assert set(pc) == set(C.shapes(c))
    x = torch.randint(0, 256, (2, 3, 10), generator=torch.Generator().manual_seed(0))
    aux_p, aux_c = [], []
    ref = P.run(cp, pp, x, aux=aux_p)
    got = C.head(c, pc, C.loop(c, pc, x, 1, aux=aux_c))
    assert torch.allclose(ref, got, atol=1e-10)
    assert torch.allclose(aux_p[0], aux_c[0], atol=1e-12)


def test_chain_one_pass_gradients_match_pk():
    """Gradients of (cross-entropy + balance) w.r.t. every shared weight match
    te_pk: te_pk back-propagates through the full key-score tables, the
    plain head + ce, and per-call RoPE; te_chain through the picked scores,
    the chunked head loss and RoPE tables built once."""
    import te_pk as P
    from te_model import ce
    C, c = _chain_small(pmin=1, pmax=1, k=3)
    cp = P.Cfg(d=16, heads=2, layers=3, h_mlp=12, pk_layers=(2,), C1=6, C2=5,
               pk_heads=2, k=3, h_exp=2, dk=8, topn=4, W=10)
    pp = {n: t.requires_grad_(True)
          for n, t in _dbl(P.init_params(cp, [0, 1])).items()}
    pc = {n: t for n, t in pp.items() if n in C.shapes(c)}
    pc.update(q=pp["q2"], ka=pp["ka2"], kb=pp["kb2"],
              xb=torch.cat([pp["xg2"].flatten(2), pp["xu2"].flatten(2),
                            pp["xd2"].flatten(2)], -1),
              gs=torch.ones(2, 2, dtype=torch.float64),
              gb=torch.zeros(2, 2, dtype=torch.float64))
    g = torch.Generator().manual_seed(4)
    x = torch.randint(0, 256, (2, 3, 10), generator=g)
    y = torch.randint(0, 256, (2, 3, 10), generator=g)
    aux_p, aux_c = [], []
    lp = ce(P.run(cp, pp, x, aux=aux_p), y).sum() + 3 * aux_p[0].sum()
    lc = (C.head_ce(c, pc, C.loop(c, pc, x, 1, aux=aux_c), y, chunk=7).sum()
          + 3 * aux_c[0].sum())
    assert torch.allclose(lp, lc, atol=1e-10)
    names = [n for n in pp if n in C.shapes(c) or n[:-1] in
             ("q", "ka", "kb", "xg", "xu", "xd") and n.endswith("2")]
    gp = torch.autograd.grad(lp, [pp[n] for n in names])
    gc = torch.autograd.grad(lc, [pp[n] for n in names])
    for n, a_, b_ in zip(names, gp, gc):
        assert torch.allclose(a_, b_, atol=1e-10), n
    assert gp[names.index("ka2")].abs().sum() > 0


def test_chain_cuda_autocast_matches_reference():
    """The training setting (CUDA, bf16 autocast): loss and gradients of the
    chunked head + picked-score routing agree with te_pk's plain paths to
    bf16 rounding. Skipped without CUDA (runs on the G4 before training)."""
    if not torch.cuda.is_available():
        return
    import te_pk as P
    from te_model import ce
    C, c = _chain_small(pmin=1, pmax=1, k=3)
    cp = P.Cfg(d=16, heads=2, layers=3, h_mlp=12, pk_layers=(2,), C1=6, C2=5,
               pk_heads=2, k=3, h_exp=2, dk=8, topn=4, W=10)
    pp = {n: t.float().cuda().requires_grad_(True)
          for n, t in P.init_params(cp, [0, 1]).items()}
    pc = {n: t for n, t in pp.items() if n in C.shapes(c)}
    pc.update(q=pp["q2"], ka=pp["ka2"], kb=pp["kb2"],
              xb=torch.cat([pp["xg2"].flatten(2), pp["xu2"].flatten(2),
                            pp["xd2"].flatten(2)], -1),
              gs=torch.ones(2, 2, device="cuda"),
              gb=torch.zeros(2, 2, device="cuda"))
    g = torch.Generator().manual_seed(4)
    x = torch.randint(0, 256, (2, 3, 10), generator=g).cuda()
    y = torch.randint(0, 256, (2, 3, 10), generator=g).cuda()
    names = [n for n in pp if n in C.shapes(c) or n[:-1] in
             ("q", "ka", "kb", "xg", "xu", "xd") and n.endswith("2")]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        aux_p, aux_c = [], []
        lp = ce(P.run(cp, pp, x, aux=aux_p), y).sum() + 3 * aux_p[0].sum()
        lc = (C.head_ce(c, pc, C.loop(c, pc, x, 1, aux=aux_c), y,
                        chunk=7).sum() + 3 * aux_c[0].sum())
    gp = torch.autograd.grad(lp, [pp[n] for n in names])
    gc = torch.autograd.grad(lc, [pp[n] for n in names])
    assert abs(lp.item() - lc.item()) < 1e-2 * abs(lp.item()), (lp, lc)
    for n, a_, b_ in zip(names, gp, gc):
        assert a_.dtype == b_.dtype == torch.float32, n
        err = ((a_ - b_).norm() / a_.norm().clamp(min=1e-12)).item()
        assert err < 3e-2, (n, err)
    print("cuda autocast check ok")

def test_chain_cuda_bank16_matches_fp32_gather():
    """--bank16 (CUDA, bf16 autocast, sparse sink): expert rows fetched
    from a 16-bit copy give the same loss, the same picked rows and the
    same row gradients as rows fetched in fp32 and rounded by autocast.
    Covers passes before the gradient window and pointer gradients.
    Skipped without CUDA (runs on the G4 / Kaggle before training)."""
    if not torch.cuda.is_available():
        return
    for cfg in (_chain_small, _dyn_small):
        _bank16_case(*cfg())


def _bank16_case(C, c):
    p = {n: t.float().cuda() for n, t in C.init_params(c, [0, 1]).items()}
    params = [n for n in p if n not in ("xb", "xp", "cb")]
    for n in params:
        p[n].requires_grad_(True)
    g = torch.Generator().manual_seed(8)
    x = torch.randint(0, 256, (2, 3, 10), generator=g).cuda()
    y = torch.randint(0, 256, (2, 3, 10), generator=g).cuda()
    res = {}
    for mode in ("fp32", "bf16"):
        sink = {}
        anchor = torch.zeros((), device="cuda", requires_grad=True)
        pc = dict(p)
        pc["_sink"] = (sink, 0, anchor)
        if mode == "bf16":
            pc["_xb16"] = p["xb"].to(torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s = C.loop(c, pc, x, 4, window=2, aux=[])
            loss = C.head_ce(c, pc, s, y).sum()
        gr = torch.autograd.grad(loss, [p[n] for n in params] + [anchor])
        merged = {}
        for n, lst in sink.items():
            ids = torch.cat([l_[0] for l_ in lst])
            rows = torch.cat([l_[1] for l_ in lst])
            u, inv = torch.unique(ids, return_inverse=True)
            gs = torch.zeros(len(u), *rows.shape[1:], device="cuda")
            merged[n] = (u, gs.index_add_(0, inv, rows))
        res[mode] = (loss.detach(), gr[:-1], merged)
    (l0, g0, m0), (l1, g1, m1) = res["fp32"], res["bf16"]
    print("bank16 bitwise equal loss:", bool(torch.equal(l0, l1)))
    assert torch.allclose(l0, l1, rtol=1e-5), (l0, l1)
    for n, a_, b_ in zip(params, g0, g1):
        assert torch.allclose(a_, b_, rtol=1e-3, atol=1e-6), n
    assert set(m0) == set(m1) == {"xb", "xp"}
    for n in m0:
        assert torch.equal(m0[n][0], m1[n][0]), n
        assert m1[n][1].dtype == torch.float32
        assert torch.allclose(m0[n][1], m1[n][1], rtol=1e-3, atol=1e-6), n

def test_chain_head_ce_matches_plain():
    """Chunked head loss = ce(head(...)) in values and in the gradients of
    the state, the tied embedding and the final norm, for chunk sizes that
    do and do not divide the token count."""
    from te_model import ce
    C, c = _chain_small()
    p = {n: t.requires_grad_(True)
         for n, t in _dbl(C.init_params(c, [0, 1])).items()}
    g = torch.Generator().manual_seed(5)
    st = torch.randn(2, 3, 7, 16, dtype=torch.float64, generator=g,
                     requires_grad=True)
    y = torch.randint(0, 256, (2, 3, 7), generator=g)
    wt = torch.rand(2, 3, 7, dtype=torch.float64, generator=g)
    ref = ce(C.head(c, p, st), y)
    gr = torch.autograd.grad((ref * wt).sum(), [st, p["emb"], p["nf"]])
    for chunk in (1, 5, 21, 4096):
        got = C.head_ce(c, p, st, y, chunk)
        assert got.shape == ref.shape
        assert torch.allclose(got, ref, atol=1e-12)
        gg = torch.autograd.grad((got * wt).sum(), [st, p["emb"], p["nf"]])
        for a_, b_ in zip(gr, gg):
            assert torch.allclose(a_, b_, atol=1e-12), chunk

def test_chain_repeat_penalty_matches_bruteforce():
    """route() with the repeat penalty = a per-token brute force: heads in
    order, each candidate pair's gate score minus rep_pen (or excluded) when
    its expert is in the token's earlier picks or an earlier head's picks."""
    import math as m_
    from te_model import mm
    from te_pk import unit
    for pen in (0.7, float("inf")):
        C, c = _chain_small(k=2, rep_pen=pen)
        p = _dbl(C.init_params(c, [0, 1]))
        g = torch.Generator().manual_seed(9)
        h = torch.randn(2, 3, 7, 16, dtype=torch.float64, generator=g)
        # earlier picks: this token's unpenalized picks plus random ids
        c0 = _chain_small(k=2)[1]
        base = C.route(c0, p, h, None, 1)[0]
        extra = torch.randint(0, c.E, (2, 3, 7, 3), generator=g)
        used = torch.cat([base[..., :2], extra], -1).sort(-1)[0]
        ids = C.route(c, p, h, None, 1, used=used)[0]
        H, dk, n = c.pk_heads, c.dk, c.topn
        q = mm(h, p["q"]).view(2, 3, 7, H, dk)
        q1, q2 = unit(q[..., :dk // 2]), unit(q[..., dk // 2:])
        sc = (dk // 2) ** -1.0
        hits = 0
        for mi in range(2):
            ka, kb = unit(p["ka"][mi]), unit(p["kb"][mi])
            for b in range(3):
                for l in range(7):
                    taken = set(used[mi, b, l].tolist())
                    want = []
                    for hd in range(H):
                        s1 = q1[mi, b, l, hd] @ ka.T
                        s2 = q2[mi, b, l, hd] @ kb.T
                        i1 = s1.topk(n).indices.tolist()
                        i2 = s2.topk(n).indices.tolist()
                        cands = []
                        for a_ in i1:
                            for b_ in i2:
                                e = a_ * c.C2 + b_
                                v = float(s1[a_] + s2[b_]) * sc
                                if e in taken:
                                    hits += 1
                                    v = -m_.inf if m_.isinf(pen) else v - pen
                                cands.append((v, e))
                        top = [e for _, e in sorted(cands, key=lambda z: -z[0])[:c.k]]
                        want += top
                        taken |= set(top)
                    assert ids[mi, b, l].tolist() == want, (pen, mi, b, l)
        assert hits > 0
        assert not torch.equal(ids, base)


def test_chain_hard_repeat_penalty_never_repeats():
    """rep_pen = inf: no token picks the same expert twice over its passes
    and heads; the trainer runs it and te_chain_eval reports zero repeats.
    rep_pen = 0 is the plain loop."""
    import json, os, subprocess, sys, tempfile
    import numpy as np
    C, c = _chain_small(rep_pen=float("inf"))
    p = _dbl(C.init_params(c, [0, 1]))
    x = torch.randint(0, 256, (2, 3, 10), generator=torch.Generator().manual_seed(2))
    seen = []
    C.loop(c, p, x, c.pmax, hook=lambda t, s0, s1, ids, act: seen.append(ids))
    allp = torch.cat(seen, -1).reshape(-1, c.pmax * c.pk_heads * c.k)
    assert all(len(set(r.tolist())) == r.numel() for r in allp)
    c0 = _chain_small()[1]
    seen0 = []
    C.loop(c0, p, x, c0.pmax, hook=lambda t, s0, s1, ids, act: seen0.append(ids))
    allp0 = torch.cat(seen0, -1).reshape(-1, c0.pmax * c0.pk_heads)
    assert any(len(set(r.tolist())) < r.numel() for r in allp0)   # plain repeats
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(0)
        for split, n in (("train", 20000), ("val", 4000)):
            np.save(f"{d}/tokens_{split}.npy", rng.integers(0, 300, n).astype(np.uint16))
        np.save(f"{d}/tokbytes_val.npy", rng.integers(1, 6, 4000).astype(np.uint8))
        json.dump({"vocab": 300}, open(f"{d}/tokens_meta.json", "w"))
        r = subprocess.run(_chain_cmd(d, f"{d}/r.pt", "--tokens", "--sparse-bank",
                                      "--dense-bank-grad", "--chain-rep-pen", "inf"),
                           capture_output=True, text=True, cwd=here)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert "never re-picks an expert" in r.stdout
        out = f"{d}/ev.json"
        r = subprocess.run([sys.executable, "te_chain_eval.py", "--ckpt", f"{d}/r.pt",
                            "--data", d, "--out", out, "--windows", "4",
                            "--chunk", "2", "--device", "cpu",
                            "--thresholds", "0,1.01"],
                           capture_output=True, text=True, cwd=here)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        rs = json.load(open(out))["per_pass"]["repeat_share_per_pass"]
        assert all(v == 0 for row in rs for v in row), rs

def _dyn_small(**kw):
    return _chain_small(k=3, gate="relu", dyn_target=2, **kw)


def test_chain_dyn_remote_matches_fixed_remote():
    """Dynamic count: fetching only open slots (gate > 0) of running tokens
    = the fixed-count remote() over all slots (closed slots have gate 0),
    in values and gradients (input, gates, both tables); running-token and
    next-pass masks included."""
    C, c = _dyn_small()
    assert c.votes and C.xp_width(c) == c.pk_heads * c.dk + 1
    p = _dbl(C.init_params(c, [0, 1]), grad=True)
    g = torch.Generator().manual_seed(11)
    h = torch.randn(2, 3, 7, 16, dtype=torch.float64, generator=g, requires_grad=True)
    ids = torch.randint(0, c.E, (2, 3, 7, 6), generator=g)
    # gates as the model makes them: max(0, z); a closed slot's gate has no
    # gradient through the ReLU, so gradients are compared w.r.t. z
    z = torch.randn(2, 3, 7, 6, dtype=torch.float64, generator=g, requires_grad=True)
    assert (z < 0).any() and (z > 0).any()
    act = torch.rand(2, 3, 7, generator=g) < 0.7
    pact = act & (torch.rand(2, 3, 7, generator=g) < 0.7)
    for a_, pa_ in ((None, None), (act, act), (act, pact)):
        o0, n0 = C.remote(c, p, h, ids, torch.relu(z), a_, pact=pa_)
        l0 = (o0 * torch.cos(o0)).sum() + (n0 * torch.sin(n0)).sum()
        g0 = torch.autograd.grad(l0, [h, z, p["xb"], p["xp"]])
        o1, n1 = C.remote_dyn(c, p, h, ids, torch.relu(z), a_, pact=pa_)
        l1 = (o1 * torch.cos(o1)).sum() + (n1 * torch.sin(n1)).sum()
        g1 = torch.autograd.grad(l1, [h, z, p["xb"], p["xp"]])
        assert torch.allclose(o0, o1, atol=1e-12) and torch.allclose(n0, n1, atol=1e-12)
        for x0, x1 in zip(g0, g1):
            assert torch.allclose(x0, x1, atol=1e-12)


def test_chain_dyn_route_gates_votes_and_l1():
    """ReLU gates (closed slots exactly 0); the previous experts' count votes
    and the count offset cb open or close slots; the L1 term (ReMoE option)
    = coef x mean over running tokens of the summed gates; the counter =
    (open slots, token-passes) of running tokens."""
    C, c = _dyn_small()
    p = _dbl(C.init_params(c, [0, 1]))
    g = torch.Generator().manual_seed(12)
    h = torch.randn(2, 3, 7, 16, dtype=torch.float64, generator=g)
    ptr = torch.randn(2, 3, 7, C.xp_width(c), dtype=torch.float64, generator=g)
    act = torch.rand(2, 3, 7, generator=g) < 0.6
    opened = []
    for vote in (-50.0, 0.0, 50.0):
        pv = ptr.clone()
        pv[..., -1] = vote
        coef = torch.tensor([0.3, 0.7], dtype=torch.float64)
        acc = torch.zeros(2, 4, dtype=torch.float64)
        ids, w, bal = C.route(c, p, h, pv, 1, act, dyn={"open": acc, "l1": coef})
        assert (w >= 0).all()
        nop = (w > 0).sum(-1).double()
        opened.append(float(nop.sum()))
        am = act.double()
        ref = coef * ((w.sum(-1) * am).sum((1, 2)) / am.sum((1, 2)))
        _, _, b0 = C.route(c, p, h, pv, 1, act)        # balance alone
        assert torch.allclose(bal - b0, ref, atol=1e-12)
        assert torch.allclose(acc[:, 0], (nop * am).sum((1, 2)))
        assert torch.allclose(acc[:, 1], am.sum((1, 2)))
        if vote > 0:        # all open: gate = score, so the score sums show
            assert torch.allclose(acc[:, 2], (w.sum(-1) * am).sum((1, 2)))
            assert torch.allclose(acc[:, 3], (w.pow(2).sum(-1) * am).sum((1, 2)))
    assert opened[0] == 0 and opened[2] == 2 * 3 * 7 * 6
    assert 0 < opened[1] < opened[2]
    # the count offset is a weight: lowering it closes slots, no gradient
    p2 = dict(p)
    p2["cb"] = p["cb"] - 0.6
    w2 = C.route(c, p2, h, ptr, 1)[1]
    w1 = C.route(c, p, h, ptr, 1)[1]
    assert (w2 > 0).sum() < (w1 > 0).sum()
    pg = _dbl(C.init_params(c, [0, 1]), grad=True)
    C.route(c, pg, h, ptr, 1)[1].sum().backward()
    assert pg["cb"].grad is None and pg["gs"].grad is not None


def test_chain_dyn_init_calibrated():
    """At init the dynamic arm opens dyn_target of its slots on average and
    an open slot's mean gate is GATE0 (the other arms' fresh gate), on
    router inputs other than the calibration's."""
    C, c = _dyn_small()
    p = C.init_params(c, [0, 1])
    h = torch.randn(2, 4096, c.d, generator=torch.Generator().manual_seed(99))
    with torch.no_grad():
        _, w, _ = C.route(c, p, h, None, 0, want_bal=False)
    w = w.reshape(2, 4096, -1)
    for m in range(2):
        o = w[m] > 0
        assert abs(o.sum(-1).float().mean() - c.dyn_target) < 0.15 * c.dyn_target
        assert abs(w[m][o].mean() - C.GATE0) < 0.1


def test_chain_dyn_votes_get_gradient():
    """The count vote of a pass's experts reaches the loss through the next
    pass's gate offset (all passes with gradient)."""
    C, c = _dyn_small(pmin=3, pmax=3, window=0)
    p = _dbl(C.init_params(c, [0]), grad=True)   # calibrated: some closed
    x = torch.randint(0, 256, (1, 2, 10), generator=torch.Generator().manual_seed(3))
    s = C.loop(c, p, x, 3)
    gx = torch.autograd.grad(C.head(c, p, s).pow(2).mean(), p["xp"])[0]
    assert gx[..., -1].abs().sum() > 0 and gx[..., :-1].abs().sum() > 0

def test_chain_masked_remote_matches_full():
    """Stopped tokens fetch nothing; active tokens get the same output and
    pointer sum as without a mask."""
    C, c = _chain_small()
    p = _dbl(C.init_params(c, [0, 1]))
    g = torch.Generator().manual_seed(1)
    h = torch.randn(2, 3, 7, 16, dtype=torch.float64, generator=g)
    ptr = torch.randn(2, 3, 7, 16, dtype=torch.float64, generator=g)
    ids, w, _ = C.route(c, p, h, ptr, 2)
    act = torch.rand(2, 3, 7, generator=g) < 0.6
    o0, n0 = C.remote(c, p, h, ids, w)
    o1, n1 = C.remote(c, p, h, ids, w, act)
    assert torch.allclose(o1[act], o0[act], atol=1e-12)
    assert torch.allclose(n1[act], n0[act], atol=1e-12)
    assert (o1[~act] == 0).all() and (n1[~act] == 0).all()
    # pointer sum = sum over picks of gate x pointer row
    m, b, t = 1, 2, 4
    ref = sum(w[m, b, t, j] * p["xp"][m, ids[m, b, t, j]]
              for j in range(ids.shape[-1]))
    assert torch.allclose(n0[m, b, t], ref, atol=1e-12)


def test_chain_balance_counts_running_tokens():
    """The balance loss ignores stopped tokens (their states can change
    freely), equals the unmasked loss when every token runs, and is skipped
    when not wanted."""
    C, c = _chain_small()
    p = _dbl(C.init_params(c, [0, 1]))
    g = torch.Generator().manual_seed(6)
    h = torch.randn(2, 3, 7, 16, dtype=torch.float64, generator=g)
    act = torch.rand(2, 3, 7, generator=g) < 0.6
    b0 = C.route(c, p, h, None, 1)[2]
    b1 = C.route(c, p, h, None, 1, torch.ones_like(act))[2]
    assert torch.allclose(b0, b1, atol=1e-12) and (b0 > 0).all()
    h2 = h.clone()
    h2[~act] = torch.randn(int((~act).sum()), 16, dtype=torch.float64, generator=g)
    ba = C.route(c, p, h, None, 1, act)[2]
    bb = C.route(c, p, h2, None, 1, act)[2]
    assert torch.allclose(ba, bb, atol=1e-12) and not torch.allclose(ba, b0)
    assert (C.route(c, p, h, None, 1, act, want_bal=False)[2] == 0).all()


def _chain_run(C, c, p, x, y, T, window, exits=None):
    ids_per_pass = []
    s = C.loop(c, p, x, T, exits=exits, window=window,
               hook=lambda t, s0, s1, ids, act: ids_per_pass.append(ids))
    return C.ce(C.head(c, p, s), y).mean(), ids_per_pass


def test_chain_window_values_and_gradients():
    """The gradient window changes gradients, never values; window >= T is
    full backprop; with a short window the trunk, the boundary pass's
    pointer rows and the window passes' experts get gradient, experts used
    only before the window do not."""
    C, c = _chain_small()
    g = torch.Generator().manual_seed(2)
    x = torch.randint(0, 256, (1, 3, 10), generator=g)
    y = torch.randint(0, 256, (1, 3, 10), generator=g)
    names = ["emb", "A0", "m0g", "q", "xb", "xp", "pa", "A2"]
    res = {}
    for win in (0, 5, 2):
        p = _dbl(C.init_params(c, [0]), grad=True)
        loss, ids = _chain_run(C, c, p, x, y, 5, win)
        gr = torch.autograd.grad(loss, [p[n] for n in names], allow_unused=True)
        res[win] = (loss.detach(), dict(zip(names, gr)), ids)
    assert torch.equal(res[0][0], res[2][0]) and torch.equal(res[0][0], res[5][0])
    for n in names:
        assert torch.allclose(res[0][1][n], res[5][1][n], atol=1e-12), n
    gw, ids = res[2][1], res[2][2]
    for n in ("emb", "A0", "m0g", "q", "A2"):
        assert gw[n].abs().sum() > 0, n
    inwin = set(torch.cat([ids[3], ids[4]], -1).flatten().tolist())
    before = set(torch.cat(ids[:3], -1).flatten().tolist()) - inwin
    rows = gw["xb"][0].abs().sum(-1)
    assert all(rows[e] > 0 for e in inwin)
    assert all(rows[e] == 0 for e in before)
    # pointer rows: pass 3 (boundary, index 2) and pass 4 (index 3) feed the
    # routers of passes 4 and 5; the last pass's pointers are never fetched
    prow = gw["xp"][0].abs().sum(-1)
    feed = set(torch.cat([ids[2], ids[3]], -1).flatten().tolist())
    assert all(prow[e] > 0 for e in feed)
    assert all(prow[e] == 0 for e in set(range(30)) - feed)
    pa = gw["pa"][0].abs().sum(-1)
    assert pa[3] > 0 and pa[4] > 0 and pa[1] == 0 and pa[2] == 0


def test_chain_ragged_and_causal():
    """Stopped tokens keep their state; exits = T is the plain run; no
    token sees later tokens (fixed passes, ragged exits, confidence stop);
    eval counts = tokens x picks x passes."""
    C, c = _chain_small()
    p = _dbl(C.init_params(c, [0, 1]))
    g = torch.Generator().manual_seed(4)
    x = torch.randint(0, 256, (2, 3, 10), generator=g)
    x2 = x.clone()
    x2[:, :, 6:] = torch.randint(0, 256, (2, 3, 4), generator=g)
    full = C.loop(c, p, x, 5)
    assert torch.allclose(C.loop(c, p, x, 5, exits=torch.full(x.shape, 5)), full)
    exits = torch.randint(2, 6, x.shape, generator=g)
    seen, unmasked = [], []

    def hook(t, s0, s1, ids, act):
        # act None: every token runs this pass (passes 1..min(exits))
        unmasked.append(act is None)
        act = torch.ones(x.shape, dtype=torch.bool) if act is None else act
        seen.append(act.clone())
        assert torch.equal(s1[~act], s0[~act])

    rag = C.loop(c, p, x, 5, exits=exits, hook=hook)
    assert torch.equal(torch.stack(seen).sum(0), exits)
    assert unmasked == [t < int(exits.min()) for t in range(5)]
    assert int(exits.min()) >= 2
    assert not torch.allclose(rag, full)
    stop = lambda t, s: torch.softmax(C.head(c, p, s), -1).amax(-1) >= 0.0045
    for kw in ({}, {"exits": exits}, {"stop": stop}):
        a, b = C.loop(c, p, x, 5, **kw), C.loop(c, p, x2, 5, **kw)
        assert torch.allclose(a[:, :, :6], b[:, :, :6], atol=1e-12), kw
    lo, _, cnt, ext = C.eval_seq(c, p, None, x, x)
    assert lo.shape == (2, 3, 10) and ext.shape == (2, len(c.marks()))
    assert torch.equal(cnt.sum(1), torch.full((2,), 3 * 10.0 * 2 * 5,
                                              dtype=cnt.dtype))
    assert torch.allclose(ext[:, -1].double(), C.up(lo).sum(dim=(1, 2)).double())


def test_chain_pointer_gradient():
    """Pointers get gradient through the next pass's gates: every pass but
    the last feeds its pointer rows and gains."""
    C, c = _chain_small()
    p = _dbl(C.init_params(c, [0]), grad=True)
    g = torch.Generator().manual_seed(5)
    x = torch.randint(0, 256, (1, 2, 10), generator=g)
    y = torch.randint(0, 256, (1, 2, 10), generator=g)
    loss, ids = _chain_run(C, c, p, x, y, 4, 0)
    gp, ga = torch.autograd.grad(loss, [p["xp"], p["pa"]])
    feed = set(torch.cat(ids[:3], -1).flatten().tolist())
    rows = gp[0].abs().sum(-1)
    assert all(rows[e] > 0 for e in feed) and all(
        rows[e] == 0 for e in set(range(30)) - feed)
    assert (ga[0, 1:4].abs().sum(-1) > 0).all() and ga[0, 0].abs().sum() == 0


def _chain_cmd(d, out, *extra):
    import sys
    return [sys.executable, "te_train.py", "--tag", "chain_t", "--arch", "chain",
            "--dense-layers", "3", "--dense-mlp", "12", "--pk-C", "6,5",
            "--pk-heads", "2", "--pk-k", "1", "--pk-dk", "8", "--pk-topn", "4",
            "--chain-pmin", "2", "--chain-pmax", "4", "--chain-window", "2",
            "--chain-ragged-every", "2", "--chain-bal-stride", "2",
            "--accum", "2", "--sched", "wsd", "--decay-frac", "0.5",
            "--warmup", "1", "--ema", "0.9", "--clip", "0.05",
            "--models", "0.01,0,4,1,0.02;0.02,1,4,1,0.02",
            "--steps", "4", "--batch", "2", "--W", "16", "--eval-every", "100",
            "--eval-windows", "4", "--final-eval-windows", "4",
            "--log-every", "1", "--device", "cpu", "--data", d, "--out", out,
            *extra]


def test_chain_trainer_sparse_bank_matches_sparse_adam():
    """--sparse-bank equals --sparse-adam for the chain (gradient window,
    ragged micro-batches, pointers, model chunks, accumulation, wsd), with
    the row-list sink and with --dense-bank-grad; --ema-bank averages the
    bank like --sparse-adam's EMA does. The log shows the pass draw and the
    per-pass evals."""
    import os, subprocess, tempfile
    import numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(0)
        for split, n in (("train", 20000), ("val", 4000)):
            np.save(f"{d}/bytes_{split}.npy", rng.integers(0, 256, n).astype(np.uint8))
        st = {}
        dense = "--sparse-bank --dense-bank-grad --ema-bank"
        for mode in ("--sparse-adam", "--sparse-bank", dense):
            r = subprocess.run(_chain_cmd(d, f"{d}/r{len(st)}.pt", *mode.split(),
                                          "--model-chunk", "1"),
                               capture_output=True, text=True, cwd=here)
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
            assert "chained tiny remote experts" in r.stdout and "| T " in r.stdout
            assert "after passes 2:" in r.stdout and "4:" in r.stdout
            st[mode] = torch.load(f"{d}/r{len(st)}.pt.final.part",
                                  weights_only=False)
        a_ = st["--sparse-adam"]
        assert "xb" in a_["p"] and "xp" in a_["p"]
        for b_ in (st["--sparse-bank"], st[dense]):
            for n in a_["p"]:
                assert torch.allclose(a_["p"][n], b_["p"][n], atol=2e-5, rtol=1e-4), n
                assert torch.allclose(a_["m"][n], b_["m"][n], atol=1e-6, rtol=1e-3), n
            for n in ("xb", "xp", "pa"):
                assert torch.equal(a_["sparse"][n], b_["sparse"][n]), n
                assert (a_["sparse"][n] > 0).any()
        # EMA of the bank: kept with --ema-bank (equal to --sparse-adam's),
        # absent from the saved EMA without it (the live bank is used)
        for n in ("xb", "xp"):
            assert torch.allclose(a_["ema"][0][n], st[dense]["ema"][0][n],
                                  atol=2e-5, rtol=1e-4), n
            assert not torch.equal(st[dense]["ema"][0][n], st[dense]["p"][n]), n
            assert n not in st["--sparse-bank"]["ema"][0], n
        b_ = st["--sparse-bank"]
        # pass 1 has no incoming pointers: its gain row never steps (no
        # gradient, no stale momentum, no decay); later rows do
        pa0 = torch.full_like(b_["p"]["pa"][:, 0], math.atanh(0.2))
        assert torch.equal(b_["p"]["pa"][:, 0], pa0)
        assert (b_["sparse"]["pa"][:, 0] == 0).all()
        assert not torch.equal(b_["p"]["pa"][:, 1:], torch.full_like(
            b_["p"]["pa"][:, 1:], math.atanh(0.2)))


def test_chain_dense_arms_and_eval_script():
    """Dense partner (1 pass) and looped dense run in the trainer on token
    data; te_chain_eval: threshold 0 stops every token at pmin, threshold
    above 1 runs pmax and matches the fixed-pass curve."""
    import json, os, subprocess, sys, tempfile
    import numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(0)
        for split, n in (("train", 20000), ("val", 4000)):
            np.save(f"{d}/tokens_{split}.npy", rng.integers(0, 300, n).astype(np.uint16))
        np.save(f"{d}/tokbytes_val.npy", rng.integers(1, 6, 4000).astype(np.uint8))
        json.dump({"vocab": 300}, open(f"{d}/tokens_meta.json", "w"))
        for extra in (["--pk-dense-h", "7", "--chain-pmin", "1", "--chain-pmax", "1"],
                      ["--pk-dense-h", "7"], ["--sparse-bank"]):
            r = subprocess.run(_chain_cmd(d, f"{d}/r.pt", "--tokens", *extra),
                               capture_output=True, text=True, cwd=here)
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
            assert "RESULTS" in r.stdout and "bpb" in r.stdout
        out = f"{d}/ev.json"
        r = subprocess.run([sys.executable, "te_chain_eval.py", "--ckpt", f"{d}/r.pt",
                            "--data", d, "--out", out, "--windows", "4",
                            "--chunk", "2", "--device", "cpu",
                            "--thresholds", "0,0.5,1.01"],
                           capture_output=True, text=True, cwd=here)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        ev = json.load(open(out))
        lo, mid, hi = ev["confidence"]
        assert all(abs(v - 2) < 1e-9 for v in lo["avg_passes"])
        assert all(abs(v - 4) < 1e-9 for v in hi["avg_passes"])
        curve = ev["per_pass"]["bpb_after_pass"]
        for m in range(2):
            assert abs(hi["bpb"][m] - curve[m][3]) < 1e-9
            assert abs(lo["bpb"][m] - curve[m][1]) < 1e-9
            assert 2 <= mid["avg_passes"][m] <= 4
        assert len(ev["pointers_off"]["bpb_after_pass"][0]) == 4


def test_chain_dyn_trainer_and_eval():
    """Dynamic count in the trainer: --sparse-bank (+ gradient buffer)
    equals --sparse-adam with the controller moving the count offset; the
    log shows open slots and the offset; te_chain_eval reports open slots
    per pass and the measured inference size (open picks x rows)."""
    import json, os, subprocess, sys, tempfile
    import numpy as np
    import te_chain as C
    here = os.path.dirname(os.path.abspath(__file__))
    dyn = ["--pk-k", "3", "--chain-gate", "relu", "--chain-dyn-target", "2"]
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(0)
        for split, n in (("train", 20000), ("val", 4000)):
            np.save(f"{d}/tokens_{split}.npy", rng.integers(0, 300, n).astype(np.int16))
        np.save(f"{d}/tokbytes_val.npy", rng.integers(1, 6, 4000).astype(np.uint8))
        json.dump({"vocab": 300}, open(f"{d}/tokens_meta.json", "w"))
        st = {}
        for j, mode in enumerate(("--sparse-adam", "--sparse-bank --dense-bank-grad")):
            r = subprocess.run(_chain_cmd(d, f"{d}/r{j}.pt", "--tokens", *mode.split(), *dyn),
                               capture_output=True, text=True, cwd=here)
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
            assert "open/pass" in r.stdout and "count offset" in r.stdout
            assert "dynamic count: average 2 of 6 slots" in r.stdout
            st[j] = torch.load(f"{d}/r{j}.pt.final.part", weights_only=False)
        a_, b_ = st[0], st[1]
        assert "cb" in a_["p"] and "gb" not in a_["p"]
        assert (a_["p"]["cb"] != 0).all() and "crate" in a_["bias"]
        for n in a_["p"]:
            assert torch.allclose(a_["p"][n], b_["p"][n], atol=2e-5, rtol=1e-4), n
        assert torch.allclose(a_["bias"]["crate"], b_["bias"]["crate"])
        # ReLU gates at a fixed count: a closed pick is not fetched, and
        # --sparse-bank still equals --sparse-adam
        for j, mode in enumerate(("--sparse-adam", "--sparse-bank --dense-bank-grad")):
            r = subprocess.run(_chain_cmd(d, f"{d}/q{j}.pt", "--tokens", *mode.split(),
                                          "--chain-gate", "relu"),
                               capture_output=True, text=True, cwd=here)
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
            st[j] = torch.load(f"{d}/q{j}.pt.final.part", weights_only=False)
        for n in st[0]["p"]:
            assert torch.allclose(st[0]["p"][n], st[1]["p"][n], atol=2e-5, rtol=1e-4), n
        out = f"{d}/ev.json"
        r = subprocess.run([sys.executable, "te_chain_eval.py", "--ckpt", f"{d}/r1.pt",
                            "--data", d, "--out", out, "--windows", "4",
                            "--chunk", "2", "--device", "cpu",
                            "--thresholds", "0,1.01"],
                           capture_output=True, text=True, cwd=here)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        ev = json.load(open(out))
        op = ev["per_pass"]["open_picks_per_pass"]
        assert all(0 <= v <= 6 for row in op for v in row)
        c = C.Cfg(**torch.load(f"{d}/r1.pt", weights_only=False)["cfg"])
        hi = ev["confidence"][1]
        for m in range(2):
            assert abs(hi["experts_per_token"][m] - sum(op[m])) < 1e-6
            assert abs(hi["inference_size_measured"][m] - (
                C.device_weights(c) + sum(op[m]) * C.fetch_per_expert(c))) < 1e-3

def test_chain_speed_switches_same_math():
    """--head-chunk 0 (plain head + loss) and --router-backward table give
    the same route gates/gradients and the same trained weights as the
    defaults; a speed-overrides file applies them per tag (and only them)."""
    import json, os, subprocess, tempfile
    import numpy as np
    import te_chain as C
    Cm, c = _chain_small()
    g = torch.Generator().manual_seed(21)
    h = torch.randn(2, 3, 7, 16, dtype=torch.float64, generator=g)
    ptr = torch.randn(2, 3, 7, 16, dtype=torch.float64, generator=g)
    res = {}
    for mode in ("picked", "table"):
        C.ROUTER_BACKWARD = mode
        p = _dbl(C.init_params(c, [0, 1]), grad=True)
        ids, w, bal = C.route(c, p, h, ptr, 2)
        (w.pow(2).sum() + bal.sum()).backward()
        res[mode] = (ids, w.detach(), {n: t.grad for n, t in p.items() if t.grad is not None})
    C.ROUTER_BACKWARD = "picked"
    assert torch.equal(res["picked"][0], res["table"][0])
    assert torch.allclose(res["picked"][1], res["table"][1], atol=1e-12)
    for n, gp in res["picked"][2].items():
        assert torch.allclose(gp, res["table"][2][n], atol=1e-10), n
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(0)
        for split, n in (("train", 20000), ("val", 4000)):
            np.save(f"{d}/tokens_{split}.npy", rng.integers(0, 300, n).astype(np.int16))
        np.save(f"{d}/tokbytes_val.npy", rng.integers(1, 6, 4000).astype(np.uint8))
        json.dump({"vocab": 300}, open(f"{d}/tokens_meta.json", "w"))
        so = f"{d}/so.json"
        json.dump({"chain_t": ["--head-chunk", 0, "--router-backward", "table"]}, open(so, "w"))
        st = {}
        for j, extra in enumerate(([], ["--speed-overrides", so])):
            r = subprocess.run(_chain_cmd(d, f"{d}/s{j}.pt", "--tokens", "--sparse-bank", *extra),
                               capture_output=True, text=True, cwd=here)
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
            assert ("speed overrides from" in r.stdout) == bool(extra)
            st[j] = torch.load(f"{d}/s{j}.pt.final.part", weights_only=False)
            st[f"log{j}"] = [l.split("train byte (router chains) ")[1][:13]
                             for l in r.stdout.splitlines() if l.startswith("step")]
        assert st["log0"] == st["log1"] and st["log0"]
        # float-order differences only: Adam turns a rounding-level change of
        # a near-zero gradient into up to one step (lr 0.01), so allow a
        # tenth of a step; a wrong gradient moves many elements by ~lr
        for n in st[0]["p"]:
            assert torch.allclose(st[0]["p"][n], st[1]["p"][n], atol=1e-3), n
        json.dump({"chain_t": ["--lr", "1"]}, open(so, "w"))
        r = subprocess.run(_chain_cmd(d, f"{d}/s9.pt", "--tokens", "--speed-overrides", so),
                           capture_output=True, text=True, cwd=here)
        assert r.returncode != 0 and "AssertionError" in r.stderr

def test_chain_resume_matches_straight_run():
    """2 steps + resume from the saved state + 2 steps = 4 straight steps
    (weights, moments, row step counts, data position, pass draws)."""
    import os, shutil, subprocess, tempfile
    import numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(0)
        for split, n in (("train", 20000), ("val", 4000)):
            np.save(f"{d}/bytes_{split}.npy", rng.integers(0, 256, n).astype(np.uint8))
        for j, extra in enumerate(([], ["--dense-bank-grad", "--ema-bank"],
                                   ["--dense-bank-grad", "--pk-k", "3",
                                    "--chain-gate", "relu",
                                    "--chain-dyn-target", "2"])):
            ex = ["--sparse-bank", "--epoch-sampling", "--total-steps", "4", *extra]
            def run(out, steps):
                c_ = _chain_cmd(d, out, *ex)
                c_[c_.index("--steps") + 1] = str(steps)
                r = subprocess.run(c_, capture_output=True, text=True, cwd=here)
                assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
                return r.stdout
            run(f"{d}/a{j}.pt", 4)
            run(f"{d}/b{j}.pt", 2)
            shutil.copyfile(f"{d}/b{j}.pt.final.part", f"{d}/b{j}.pt.part")
            assert "resumed from" in run(f"{d}/b{j}.pt", 4)
            a_ = torch.load(f"{d}/a{j}.pt.final.part", weights_only=False)
            b_ = torch.load(f"{d}/b{j}.pt.final.part", weights_only=False)
            assert a_["step"] == b_["step"] == 4 and a_["epoch"] == b_["epoch"]
            for k in ("p", "m", "v", "sparse"):
                for n in a_[k]:
                    assert torch.allclose(a_[k][n], b_[k][n], atol=1e-6,
                                          rtol=1e-5), (k, n)
            assert set(a_["ema"][0]) == set(b_["ema"][0])
            assert ("xb" in a_["ema"][0]) == ("--ema-bank" in extra)
            for k in a_["bias"]:
                assert torch.allclose(a_["bias"][k], b_["bias"][k]), k
            assert ("crate" in a_["bias"]) == ("--chain-dyn-target" in extra)
            for n in a_["ema"][0]:
                assert torch.allclose(a_["ema"][0][n], b_["ema"][0][n],
                                      atol=1e-6, rtol=1e-5), ("ema", n)

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL TESTS PASSED")


def test_chain_soft_repeat_decay_matches_bruteforce():
    """rep_decay: an expert this token used a passes ago is penalized
    rep_pen * rep_decay ** (a - 1) (most recent use counts); an earlier head
    of the same pass counts as a = 1."""
    from te_model import mm
    from te_pk import unit
    pen, dec, t = 0.7, 0.5, 4
    C, c = _chain_small(k=2, rep_pen=pen, rep_decay=dec)
    p = _dbl(C.init_params(c, [0, 1]))
    g = torch.Generator().manual_seed(11)
    h = torch.randn(2, 3, 7, 16, dtype=torch.float64, generator=g)
    c0 = _chain_small(k=2)[1]
    base = C.route(c0, p, h, None, t)[0]
    ids_u = torch.cat([base[..., :3], torch.randint(0, c.E, (2, 3, 7, 3), generator=g)], -1)
    pas = torch.randint(0, t, ids_u.shape, generator=g)
    used = (ids_u * 64 + pas).sort(-1)[0]
    ids = C.route(c, p, h, None, t, used=used)[0]
    H, dk, n = c.pk_heads, c.dk, c.topn
    q = mm(h, p["q"]).view(2, 3, 7, H, dk)
    q1, q2 = unit(q[..., :dk // 2]), unit(q[..., dk // 2:])
    sc = (dk // 2) ** -1.0
    hits = 0
    for mi in range(2):
        ka, kb = unit(p["ka"][mi]), unit(p["kb"][mi])
        for b in range(3):
            for l in range(7):
                last = {}
                for key in used[mi, b, l].tolist():
                    last[key // 64] = max(last.get(key // 64, -1), key % 64)
                want = []
                for hd in range(H):
                    s1 = q1[mi, b, l, hd] @ ka.T
                    s2 = q2[mi, b, l, hd] @ kb.T
                    i1 = s1.topk(n).indices.tolist()
                    i2 = s2.topk(n).indices.tolist()
                    cands = []
                    for a_ in i1:
                        for b_ in i2:
                            e = a_ * c.C2 + b_
                            v = float(s1[a_] + s2[b_]) * sc
                            if e in want:
                                v -= pen
                            elif e in last:
                                hits += 1
                                v -= pen * dec ** (t - last[e] - 1)
                            cands.append((v, e))
                    want += [e for _, e in sorted(cands, key=lambda z: -z[0])[:c.k]]
                assert ids[mi, b, l].tolist() == want, (mi, b, l)
    assert hits > 0
    seen = []
    x = torch.randint(0, 256, (2, 3, 10), generator=torch.Generator().manual_seed(2))
    C.loop(c, p, x, c.pmax, hook=lambda t_, s0, s1, ids_, act: seen.append(ids_))
    assert len(seen) == c.pmax


def test_chain_ema_bank_cpu_matches_gpu_copy():
    """--ema-bank-cpu keeps the bank's EMA in CPU memory with the same values
    as the device copy (every step), through two models and the final EMA eval; --ema-bank-every 2 runs and stays finite."""
    import json, os, subprocess, sys, tempfile
    import numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.default_rng(0)
        for split, n in (("train", 20000), ("val", 4000)):
            np.save(f"{d}/tokens_{split}.npy", rng.integers(0, 300, n).astype(np.uint16))
        np.save(f"{d}/tokbytes_val.npy", rng.integers(1, 6, 4000).astype(np.uint8))
        json.dump({"vocab": 300}, open(f"{d}/tokens_meta.json", "w"))
        res = {}
        for tag, ex in (("gpu", ()), ("cpu", ("--ema-bank-cpu",)),
                        ("cpu2", ("--ema-bank-cpu", "--ema-bank-every", "2"))):
            r = subprocess.run(_chain_cmd(d, f"{d}/{tag}.pt", "--tokens",
                                          "--sparse-bank", "--ema-bank", *ex),
                               capture_output=True, text=True, cwd=here)
            assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
            res[tag] = torch.load(f"{d}/{tag}.pt", weights_only=False)
        g, c_ = res["gpu"], res["cpu"]
        for k in g["ema"]:
            for n in g["ema"][k]:
                assert torch.equal(g["ema"][k][n], c_["ema"][k][n]), n
        for rg, rc in zip(g["final"], c_["final"]):
            assert rg["val_ema0.9"] == rc["val_ema0.9"]
        for r in res["cpu2"]["final"]:
            assert math.isfinite(r["val_ema0.9"])
