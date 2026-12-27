"""Checks for loop_model.py (checks run before any G4 spend).
CPU, fp32, tiny shapes. Run one: python test_loop_model.py 3; all: no arg.

Check 7 (the TokenModel.trunk refactor leaves the dense model unchanged)
was a one-time before/after comparison: seven option sets, bit-identical
outputs (2026-10-15)."""
import sys

import torch
import torch.nn.functional as F

from build_token_model import TokenModel, adamw_param_groups
from loop_model import Bank, LoopModel

SMALL = dict(slots=2, block_heads=4, dq=8, ff_mult=2, swiglu=True,
             nope_heads=1, canon=True, tie=True, qk_norm=True, vres=True,
             init_scale=0.02, final_norm=True)


def fill_zeros(m, std=0.05):
    """Give every all-zero tensor (zero-init outputs, gates, round vectors)
    random values, so no path is trivially silent."""
    with torch.no_grad():
        for p in m.parameters():
            if p.abs().sum() == 0:
                p.normal_(0, std)
    return m


def test_1_dense_equivalence():
    """share=False, 1 expert per round (width = the dense MLP's), weights
    copied from an 8-block TokenModel: identical logits."""
    torch.manual_seed(0)
    dense = fill_zeros(TokenModel(64, 32, 32, 64, blocks=8, **SMALL)).eval()
    torch.manual_seed(1)
    loop = LoopModel(64, 32, 32, 64, rounds=6, bank=1, bank_k=1, bank_ff=64,
                     share=False, **SMALL).eval()
    lp = dict(loop.named_parameters())
    done = set()
    with torch.no_grad():
        for k, v in dense.named_parameters():
            if not k.startswith("blocks."):
                lp[k].copy_(v); done.add(k)
                continue
            i, rest = int(k.split(".")[1]), k.split(".", 2)[2]
            if i in (0, 7):
                t = f"blocks.{0 if i == 0 else 1}.{rest}"
                lp[t].copy_(v); done.add(t)
                continue
            r = i - 1
            mlp = {"ff1.weight": "w1", "ff1.bias": "b1", "ffg.weight": "wg",
                   "ffg.bias": "bg", "ff2.weight": "w2", "ff2.bias": "b2"}
            if rest in mlp:
                t = f"banks.{r}.{mlp[rest]}"
                lp[t][0].copy_(v)
            elif rest.startswith("n2."):
                t = f"bnorm.{r}.{rest[3:]}"
                lp[t].copy_(v)
            else:
                t = f"cores.{r}.{rest}"
                lp[t].copy_(v)
            done.add(t)
    left = sorted(set(lp) - done)
    # not copied: the round vectors (stay 0) and the 1-expert routers
    # (softmax over one score is exactly 1 whatever the weights)
    assert all(k in ("rva", "rvb") or ".router." in k for k in left), left
    assert not loop.rva.any() and not loop.rvb.any()
    torch.manual_seed(2)
    x = torch.randint(0, 64, (3, 40))
    with torch.no_grad():
        a, b = dense(x), loop(x)
    d = (a - b).abs().max().item()
    print(f"  logits {tuple(a.shape)}, max |dense - loop| = {d:.2e}, "
          f"bit-identical: {torch.equal(a, b)}")
    assert d < 1e-5, d


def count(m, prefix=""):
    return sum(p.numel() for n, p in m.named_parameters()
               if n.startswith(prefix))


def test_2_param_counts():
    """Full-size variants: weight counts match the spec table, the shared
    variant holds ONE bank, every bank/core matrix gets weight decay."""
    full = dict(slots=4, block_heads=4, dq=32, ff_mult=5, swiglu=True,
                nope_heads=1, canon=True, tie=True, qk_norm=True, vres=True,
                final_norm=True)
    torch.manual_seed(0)
    dense = TokenModel(32000, 512, 512, 2048, blocks=8, **full)
    shared = LoopModel(32000, 512, 512, 2048, rounds=6, bank=128, bank_k=2,
                       bank_ff=1280, share=True, **full)
    unshared = LoopModel(32000, 512, 512, 2048, rounds=6, bank=21, bank_k=2,
                         bank_ff=1280, share=False, **full)
    expert = 3 * 512 * 1280 + 2 * 1280 + 512
    block = count(dense, "blocks.0")
    attn = count(shared, "cores.0")
    router = 512 * 128 + 128
    print(f"  dense block {block:,}  core (no MLP) {attn:,}  expert {expert:,}")
    for name, m in (("dense", dense), ("standard MoE", unshared),
                    ("looped shared", shared)):
        print(f"  {name:<14} stored {count(m):>12,}")
    assert count(dense) == 52_125_696, count(dense)
    assert len(shared.banks) == 1 and len(shared.cores) == 1
    assert len(unshared.banks) == 6 and len(unshared.cores) == 6
    assert count(shared, "banks.") == 128 * expert + router
    assert count(unshared, "banks.") == 6 * (21 * expert + 512 * 21 + 21)
    ptrs = {p.data_ptr() for p in shared.banks.parameters()}
    assert len(ptrs) == len(list(shared.banks.parameters()))
    # weights used per token: blocks/cores/experts/router (head excluded)
    act_dense = 8 * block
    act_loop = (2 * block + 6 * (attn + count(shared, "bnorm.0")
                                 + 2 * expert + router) + 2 * 6 * 512)
    print(f"  used per token: dense {act_dense:,}  looped {act_loop:,} "
          f"(+{act_loop / act_dense - 1:.1%})")
    groups = {g["name"]: {id(p) for p in g["params"]}
              for g in adamw_param_groups(shared, wd=0.1)}
    for n, p in shared.named_parameters():
        want = (n.startswith("banks.") and n.endswith(
            ("w1", "wg", "w2", "router.weight"))) or (
            n.startswith(("cores.", "blocks.")) and p.ndim == 2
            and ".cv." not in n)
        assert (id(p) in groups["matrix"]) == want, n
    print("  weight decay: every bank and core matrix in the decayed group")


def test_3_causality():
    """Changing tokens from position t on never changes an output or an
    expert pick before t (both variants). float64: in float32 earlier rows
    move by ~1e-7, because the rows each expert receives (and so the CPU
    matmul shapes and their rounding) change with later tokens; in float64
    that falls to ~1e-16, which a real leak would not."""
    for share in (True, False):
        torch.manual_seed(0)
        m = fill_zeros(LoopModel(64, 32, 32, 64, rounds=3, bank=8, bank_k=2,
                                 bank_ff=16, share=share, **SMALL)
                       ).double().eval()
        m.record = True
        torch.manual_seed(1)
        x = torch.randint(0, 64, (2, 40))
        worst = 0.0
        for t in (1, 10, 25, 39):
            x2 = x.clone()
            x2[:, t:] = torch.randint(0, 64, x2[:, t:].shape)
            with torch.no_grad():
                a = m(x)
                pa = [p.view(2, 40, -1) for p in m.round_picks]
                b = m(x2)
                pb = [p.view(2, 40, -1) for p in m.round_picks]
            worst = max(worst, (a[:, :t] - b[:, :t]).abs().max().item())
            assert all(torch.equal(u[:, :t], v[:, :t])
                       for u, v in zip(pa, pb)), t
            assert (a[:, t:] - b[:, t:]).abs().max() > 0     # later DO move
        print(f"  share={share}: max change before the edit point "
              f"{worst:.1e} (float64); earlier picks identical")
        assert worst < 1e-12, worst


def test_4_dispatch():
    """The sorted, batched top-2 dispatch equals a plain per-row loop."""
    torch.manual_seed(0)
    bank = fill_zeros(Bank(32, 8, 16, 2))
    x = torch.randn(50, 32)
    y, (c, psum, rows), _ = bank(x)
    ref = torch.zeros_like(y)
    for i in range(50):
        p = torch.softmax(bank.router(x[i]), -1)
        pk, e = p.topk(2)
        for wgt, j in zip(pk / pk.sum(), e.tolist()):
            h = (F.silu(F.linear(x[i], bank.wg[j], bank.bg[j]))
                 * F.linear(x[i], bank.w1[j], bank.b1[j]))
            ref[i] += wgt * F.linear(h, bank.w2[j], bank.b2[j])
    d = (y - ref).abs().max().item()
    print(f"  50 rows x top-2 of 8: max |batched - loop| = {d:.1e}; "
          f"picks per expert {c.long().tolist()} (sum {int(c.sum())})")
    assert d < 1e-5 and int(c.sum()) == 100 and rows == 50


def test_5_gradients():
    """The router and every picked expert get gradient; unpicked experts
    get exactly zero. In the full model the core, the round vectors and
    the shared bank all get gradient from the loss."""
    torch.manual_seed(0)
    bank = fill_zeros(Bank(32, 8, 16, 2))
    x = torch.randn(3, 32)                     # 3 rows x 2 picks <= 6 of 8
    y, _, e = bank(x)
    y.pow(2).sum().backward()
    picked = set(e.flatten().tolist())
    print(f"  picked experts {sorted(picked)}")
    assert bank.router.weight.grad.abs().sum() > 0
    for j in range(8):
        g = sum(t.grad[j].abs().sum().item() for t in
                (bank.w1, bank.wg, bank.w2, bank.b1, bank.bg, bank.b2))
        assert (g > 0) == (j in picked), (j, g)
    print("  router has gradient; picked experts nonzero; unpicked exactly 0")
    torch.manual_seed(0)
    m = fill_zeros(LoopModel(64, 32, 32, 64, rounds=3, bank=8, bank_k=2,
                             bank_ff=16, share=True, **SMALL))
    x = torch.randint(0, 64, (2, 30))
    m.with_aux = True
    lg, (bal, f) = m(x)
    (F.cross_entropy(lg[:, :-1].reshape(-1, 64), x[:, 1:].reshape(-1))
     + 0.01 * bal).backward()
    for n in ("cores.0.Wqkv.weight", "rva", "rvb", "banks.0.router.weight",
              "banks.0.w1", "blocks.0.Wqkv.weight", "blocks.1.ff1.weight"):
        g = dict(m.named_parameters())[n].grad
        assert g is not None and g.abs().sum() > 0, n
    print(f"  full model: core, round vectors, bank, prelude, coda all get "
          f"gradient; balance loss {bal.item():.3f} (1.0 = uniform)")


def test_6_overfit():
    """Tiny shared model memorises one batch."""
    torch.manual_seed(0)
    m = LoopModel(64, 32, 32, 64, rounds=3, bank=8, bank_k=2, bank_ff=32,
                  share=True, **SMALL)
    m.record = True
    x = torch.randint(0, 64, (4, 33))
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    m.with_aux = True
    for s in range(301):
        lg, (bal, f) = m(x[:, :-1])
        loss = F.cross_entropy(lg.reshape(-1, 64), x[:, 1:].reshape(-1))
        if s in (0, 100, 200, 300):
            used = sorted(set(torch.cat(m.round_picks).flatten().tolist()))
            print(f"  step {s:>3}: loss {loss.item():.3f}  balance "
                  f"{bal.item():.3f}  experts used {len(used)}/8")
        if s == 0:
            first = loss.item()
        opt.zero_grad()
        (loss + 0.01 * bal).backward()
        opt.step()
    assert first > 3.5 and loss.item() < 0.3, (first, loss.item())


def test_7_fused_weight_grad():
    """--bank-fused-wgrad: (1) fp32, 3 rounds of the three multiplies with
    per-round routing: _Defer + _DMM give the same weight and input
    gradients as plain grouped multiplies (one expert never picked: its
    weight gradient exactly 0). (2) the whole shared model on the bf16
    grouped path: every gradient matches the per-round path to bf16
    rounding (the fused sum is rounded once, the per-round one 3 times)."""
    import loop_model
    from loop_model import _Defer, _DMM
    torch.manual_seed(0)
    n, H, Fw, P, R = 6, 16, 24, 40, 3
    W = [torch.randn(n, H, Fw, requires_grad=True),
         torch.randn(n, H, Fw, requires_grad=True),
         torch.randn(n, Fw, H, requires_grad=True)]
    x0 = torch.randn(P, H, requires_grad=True)
    es = [torch.randint(0, n - 1, (P,)).sort().values for _ in range(R)]

    def run(fused):
        dmy = _Defer.apply(*W, R, P) if fused else None
        x, out = x0, 0
        for r in range(R):
            offs = torch.bincount(es[r], minlength=n).cumsum(0).to(torch.int32)
            if fused:
                d = dmy[6 * r:6 * r + 6]
                g = _DMM.apply(x, W[0], offs, d[0], d[1], d[5], es[r])
                u = _DMM.apply(x, W[1], offs, None, d[2], None, es[r])
                hh = F.silu(g) * u
                y = _DMM.apply(hh, W[2], offs, d[3], d[4], None, es[r])
            else:
                g = torch._grouped_mm(x, W[0], offs=offs)
                u = torch._grouped_mm(x, W[1], offs=offs)
                y = torch._grouped_mm(F.silu(g) * u, W[2], offs=offs)
            x = x + 0.1 * y
            out = out + y.square().mean()
        gs = torch.autograd.grad(out, W + [x0])
        return gs
    a, b = run(False), run(True)
    worst = max(((p - q).abs().max() / p.abs().max()).item()
                for p, q in zip(a, b))
    zero = all(torch.equal(t[n - 1], torch.zeros_like(t[n - 1])) for t in b[:3])
    print(f"  fp32, 3 rounds: max rel diff fused vs per round {worst:.1e}; "
          f"unpicked expert's weight gradient exactly 0: {zero}")
    assert worst < 1e-5 and zero, worst

    # whole model, grouped bf16 path forced on CPU
    grads = []
    keep = Bank.grouped_ok
    Bank.grouped_ok = lambda self, x: True
    try:
        for fused in (False, True):
            loop_model.FUSED_WGRAD = fused
            torch.manual_seed(0)
            m = fill_zeros(LoopModel(64, 32, 32, 64, rounds=3, bank=8,
                                     bank_k=2, bank_ff=16, share=True,
                                     **SMALL))
            m.record = True
            x = torch.randint(0, 64, (2, 30))
            lg = m(x)
            F.cross_entropy(lg[:, :-1].reshape(-1, 64),
                            x[:, 1:].reshape(-1)).backward()
            grads.append({k: p.grad.clone() for k, p in m.named_parameters()
                          if p.grad is not None})
            picks = [e.clone() for e in m.round_picks]
            if fused:
                assert all(torch.equal(u, v) for u, v in zip(picks0, picks))
            picks0 = picks
    finally:
        Bank.grouped_ok = keep
        loop_model.FUSED_WGRAD = False
    assert grads[0].keys() == grads[1].keys()
    rel = {k: ((grads[0][k] - grads[1][k]).abs().max()
               / grads[0][k].abs().max().clamp_min(1e-12)).item()
           for k in grads[0]}
    bankw = max(rel[k] for k in rel if k.startswith("banks.0.w"))
    rest = max(rel[k] for k in rel if not k.startswith("banks.0.w"))
    print(f"  whole model, bf16 grouped path: same picks; max rel diff of the "
          f"bank weight gradients {bankw:.1e}, of every other gradient "
          f"{rest:.1e}")
    assert bankw < 2e-2 and rest < 2e-2, (bankw, rest)


TESTS = [test_1_dense_equivalence, test_2_param_counts, test_3_causality,
         test_4_dispatch, test_5_gradients, test_6_overfit,
         test_7_fused_weight_grad]

if __name__ == "__main__":
    pick = [int(a) for a in sys.argv[1:]] or range(1, len(TESTS) + 1)
    for i in pick:
        t = TESTS[i - 1]
        print(f"check {i}: {t.__name__}")
        t()
        print(f"check {i} passed")
