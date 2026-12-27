"""Speed of the expert bank's pieces on one G4 (32-expert shared bank).
Where do the shared 128 bank's extra ~47 ms/step go, and which fix helps?

Per bank shape (16 windows x 2048 tokens, width 512, experts 1280 wide,
random even routing), each expert matrix (gate, up, down) needs three
multiplies per round; timed separately, all three matrices together:

  forward          picked rows x expert weights
  input gradient   output gradient x weights, sent back to the round before
  weight gradient  rows x output gradient, summed over the expert's rows

two ways:
  grouped   torch._grouped_mm on the sorted rows (what training uses now)
  padded    every expert's rows copied into a fixed-size slot (the largest
            group, rounded up to 64), one batched matmul; the copy in and
            out is counted

and, for the shared bank only, the weight gradient of all 6 rounds as ONE
multiply (6 x the rows per expert) vs 6 multiplies plus the 5 adds that
sum them now. Then the real Bank module's 6-round forward + backward, and
the optimizer + EMA step for each model's stored weight count.

    python loop_bank_bench.py            (G4, queue PROBE_BANK)
    nice -n 10 env OMP_NUM_THREADS=4 .venv/bin/python loop_bank_bench.py --tiny
"""
import argparse
import statistics
import time

import torch

import loop_model
from loop_model import Bank

ROUNDS = 6
# (name, experts per bank, picks per token, banks, stored weights)
CONFIGS = [("shared 128, top-2", 128, 2, 1, 278_631_488),
           ("shared 32, top-2", 32, 2, 1, 89_543_648),
           ("standard MoE 21/round, top-2", 21, 2, ROUNDS, 276_682_878),
           ("1B plan: shared 512, top-4", 512, 4, 1, 0)]


def timer(dev):
    def run(setup, fn, reps, warm):
        out = []
        for i in range(warm + reps):
            args = setup()
            if dev == "cuda":
                torch.cuda.synchronize()
                a, b = (torch.cuda.Event(enable_timing=True) for _ in "ab")
                a.record()
                fn(args)
                b.record()
                torch.cuda.synchronize()
                ms = a.elapsed_time(b)
            else:
                t = time.perf_counter()
                fn(args)
                ms = (time.perf_counter() - t) * 1000
            if i >= warm:
                out.append(ms)
        return statistics.median(out)
    return run


def routing(n, P, dev, g):
    """P picks spread at random over n experts -> (sorted expert ids,
    group offsets int32, counts)"""
    e = torch.randint(n, (P,), device=dev, generator=g).sort().values
    c = torch.bincount(e, minlength=n)
    return e, c.cumsum(0).to(torch.int32), c


def slots(e, c, n, dev):
    """padded layout: slot of each sorted row in an (n, C) grid"""
    C = int((c.max().item() + 63) // 64 * 64)
    start = torch.cumsum(c, 0) - c
    rank = torch.arange(len(e), device=dev) - start[e]
    return e * C + rank, C


def mm_grouped(x, w, offs, _):
    return torch._grouped_mm(x, w, offs=offs)


def mm_padded(x, w, _, lay):
    idx, C = lay
    n = w.shape[0]
    xp = x.new_zeros(n * C, x.shape[1]).index_copy(0, idx, x)
    return torch.bmm(xp.view(n, C, -1), w).view(n * C, -1).index_select(0, idx)


def three(mm, P, H, F, n, dt, dev, offs, lay, grad):
    """leaves + the three multiplies (gate, up from x; down from h)"""
    x = torch.randn(P, H, device=dev, dtype=dt, requires_grad=grad)
    h = torch.randn(P, F, device=dev, dtype=dt, requires_grad=grad)
    ws = [(torch.randn(n, H, F, device=dev, dtype=dt) * 0.02).requires_grad_(grad)
          for _ in range(2)]
    wd = (torch.randn(n, F, H, device=dev, dtype=dt) * 0.02).requires_grad_(grad)
    with torch.set_grad_enabled(grad):
        outs = [mm(x, ws[0], offs, lay), mm(x, ws[1], offs, lay),
                mm(h, wd, offs, lay)]
    return x, h, ws + [wd], outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true",
                    help="CPU dry run at tiny shapes (checks the code only)")
    a = ap.parse_args()
    dev = "cpu" if a.tiny else "cuda"
    TOK, H, F = (256, 32, 48) if a.tiny else (16 * 2048, 512, 1280)
    reps, warm = (2, 1) if a.tiny else (20, 5)
    dt = torch.float32 if a.tiny else torch.bfloat16
    configs = ([(nm, max(2, n // 16), k, b, 0) for nm, n, k, b, _ in CONFIGS]
               if a.tiny else CONFIGS)
    t = timer(dev)
    g = torch.Generator(dev).manual_seed(0)
    if dev == "cuda":
        print(f"ENV torch {torch.__version__}, GPU "
              f"{torch.cuda.get_device_name()}", flush=True)
    summary = []
    for name, n, k, banks, stored in configs:
        P = TOK * k
        e, offs, c = routing(n, P, dev, g)
        lay = slots(e, c, n, dev)
        print(f"\n== {name}: {P:,} picks per round over {n} experts, "
              f"rows per expert {c.min().item()}-{c.max().item()} "
              f"(padded slot {lay[1]})", flush=True)
        row = {"name": name}
        for meth, mm in (("grouped", mm_grouped), ("padded", mm_padded)):
            fw = t(lambda: three(mm, P, H, F, n, dt, dev, offs, lay, False),
                   lambda s: [mm(s[0], s[2][0], offs, lay),
                              mm(s[0], s[2][1], offs, lay),
                              mm(s[1], s[2][2], offs, lay)], reps, warm)

            def grads(wrt):
                def setup():
                    x, h, ws, outs = three(mm, P, H, F, n, dt, dev, offs,
                                           lay, True)
                    return outs, [torch.randn_like(o) for o in outs], \
                        ([x, h] if wrt == "x" else ws)
                return t(setup, lambda s: torch.autograd.grad(
                    s[0], s[2], s[1]), reps, warm)
            gx, gw = grads("x"), grads("w")
            # per step: every round (6) runs each multiply once
            print(f"  {meth:<8} per round: forward {fw:6.2f}  input grad "
                  f"{gx:6.2f}  weight grad {gw:6.2f} ms   -> per step "
                  f"{ROUNDS * (fw + gx + gw):6.1f} ms", flush=True)
            row[meth] = (fw, gx, gw)
        # check: padded == grouped
        x, h, ws, og = three(mm_grouped, P, H, F, n, dt, dev, offs, lay,
                             False)
        op = [mm_padded(x, ws[0], offs, lay), mm_padded(x, ws[1], offs, lay),
              mm_padded(h, ws[2], offs, lay)]
        d = max(((u.float() - v.float()).abs().max()
                 / v.float().abs().max()).item() for u, v in zip(op, og))
        print(f"  check padded vs grouped: max rel diff {d:.1e}", flush=True)

        if banks == 1:
            # weight gradient of all rounds in ONE multiply vs per round + adds
            e6, offs6, c6 = routing(n, ROUNDS * P, dev, g)
            lay6 = slots(e6, c6, n, dev)
            for meth, mm, o6, l6 in (("grouped", mm_grouped, offs6, lay6),
                                     ("padded", mm_padded, offs6, lay6)):
                def setup6():
                    x, h, ws, outs = three(mm, ROUNDS * P, H, F, n, dt, dev,
                                           o6, l6, True)
                    return outs, [torch.randn_like(o) for o in outs], ws
                fused = t(setup6, lambda s: torch.autograd.grad(
                    s[0], s[2], s[1]), reps, warm)
                acc = [torch.zeros(n, H, F, device=dev, dtype=dt)
                       for _ in range(2)] + [torch.zeros(n, F, H, device=dev,
                                                         dtype=dt)]
                add = t(lambda: [torch.randn_like(z) for z in acc],
                        lambda s: [z.add_(y) for z, y in zip(acc, s)],
                        reps, warm)
                now = ROUNDS * row["grouped"][2] + (ROUNDS - 1) * add
                print(f"  weight grad of 6 rounds, {meth}: one multiply "
                      f"{fused:6.2f} ms vs now (6 grouped + 5 adds of "
                      f"{add:.2f}) {now:6.2f} ms", flush=True)
                row[f"fused_{meth}"] = fused
            row["now_wgrad"] = now
            # exactness: one multiply == sum of per-round multiplies (fp32)
            P0 = min(P, 4096)
            ee, oo, _ = routing(n, ROUNDS * P0, dev, g)
            x6 = torch.randn(ROUNDS * P0, H, device=dev)
            dy6 = torch.randn(ROUNDS * P0, F, device=dev)
            w = torch.zeros(n, H, F, device=dev, requires_grad=True)
            one, = torch.autograd.grad(
                torch._grouped_mm(x6, w, offs=oo), w, dy6) if dev == "cpu" \
                else (None,)
            if one is not None:
                tot = torch.zeros_like(w)
                rr = torch.arange(ROUNDS * P0) % ROUNDS
                for r in range(ROUNDS):
                    m = rr == r
                    er = ee[m]
                    o = torch.bincount(er, minlength=n).cumsum(0).to(
                        torch.int32)
                    gr, = torch.autograd.grad(
                        torch._grouped_mm(x6[m], w, offs=o), w, dy6[m])
                    tot += gr
                print(f"  check one multiply vs sum of rounds (fp32): max rel "
                      f"diff {((one - tot).abs().max() / tot.abs().max()).item():.1e}",
                      flush=True)

        # the real Bank module: 6 rounds forward + backward, autocast bf16
        torch.manual_seed(0)
        bk = [Bank(H, n, F, k).to(dev) for _ in range(banks)]
        for b in bk:
            torch.nn.init.normal_(b.w2, std=0.02)
        u = torch.randn(TOK, H, device=dev)

        def step(_):
            with torch.autocast(dev, dtype=torch.bfloat16,
                                enabled=dev == "cuda"):
                wc = bk[0].cast() if banks == 1 else None
                y, ui = 0.0, u.clone().requires_grad_()
                for r in range(ROUNDS):
                    b = bk[0] if banks == 1 else bk[r]
                    y = y + b(ui + 0.01 * r,
                              wc if banks == 1 else b.cast())[0]
            y.float().square().mean().backward()
            for b in bk:
                for p in b.parameters():
                    p.grad = None
        whole = t(lambda: None, step, reps, warm)
        mm_part = ROUNDS * sum(row["grouped"])
        print(f"  Bank module, 6 rounds fwd+bwd: {whole:6.1f} ms "
              f"(of which the multiplies above ~{mm_part:.1f})", flush=True)
        row["whole"] = whole

        # optimizer + EMA on the stored weights (fp32, fused AdamW)
        nb = sum(p.numel() for b in bk for p in b.parameters())
        total = stored or nb + 26_514_368
        if not a.tiny:
            ps = [p.detach().clone().requires_grad_() for b in bk
                  for p in b.parameters()]
            ps.append(torch.zeros(total - nb, device=dev, requires_grad=True))
            for p in ps:
                p.grad = torch.randn_like(p) * 1e-3
            opt = torch.optim.AdamW(ps, lr=1e-3, fused=True)
            ema = [p.detach().clone() for p in ps]
            ot = t(lambda: None, lambda _: opt.step(), reps, warm)
            et = t(lambda: None, lambda _: torch._foreach_lerp_(
                ema, [p.detach() for p in ps], 2e-4), reps, warm)
            print(f"  optimizer {ot:6.2f} ms + EMA {et:6.2f} ms for "
                  f"{total:,} stored weights", flush=True)
            row["opt"] = ot + et
            del ps, opt, ema
            torch.cuda.empty_cache()
        summary.append(row)
        del bk
        if dev == "cuda":
            torch.cuda.empty_cache()

    print("\nSUMMARY (ms per training step; multiplies = 6 rounds x "
          "(forward + input grad + weight grad))")
    for r in summary:
        gsum = ROUNDS * sum(r["grouped"])
        psum = ROUNDS * sum(r["padded"])
        f = (f"  fused weight grad saves {r['now_wgrad'] - r['fused_grouped']:.1f}"
             f" (grouped) / {r['now_wgrad'] - r['fused_padded']:.1f} (padded)"
             if "fused_grouped" in r else "")
        print(f"  {r['name']:<30} multiplies grouped {gsum:6.1f} padded "
              f"{psum:6.1f}  Bank module {r['whole']:6.1f}  optimizer+EMA "
              f"{r.get('opt', 0):5.1f}{f}", flush=True)
    print("done: bank bench", flush=True)


if __name__ == "__main__":
    main()
