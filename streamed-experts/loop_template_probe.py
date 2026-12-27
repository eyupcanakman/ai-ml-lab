"""Does torch.compile's Triton grouped-matmul template run our bank's
multiplies on the G4 (sm_120), and how fast? (speed work).

2026-10-16 smoke (LOOP_SMOKE_MAT): every max-autotune arm failed with
"Tensor descriptor last dim must be 1 but got 512" inside the template;
the default path runs torch._grouped_mm's fallback (one cuBLAS call per
expert). Here each multiply form is compiled ALONE, so a failure names the
form and layout:

  forward        rows (P, in) x weights (n, in, out)
  input grad     output grad (P, out) x weights transposed (n, out, in)
  weight grad    rows^T (in, P) x output grad (P, out) -> (n, in, out)

weights as the trainer passes them now ("view": stored (n, out, in), cast
to bf16 and transposed) or copied contiguous ("contig"). For gate/up
(512 -> 1280) and down (1280 -> 512), banks 128 / 32 / 512 (top-4).
Per form: compiled ms vs the default (eager fallback) ms, max rel diff.

    python loop_template_probe.py            (G4, queue PROBE_TEMPLATE)
    nice -n 10 env OMP_NUM_THREADS=4 .venv/bin/python loop_template_probe.py --tiny
"""
import argparse
import statistics
import time

import torch

CONFIGS = [("shared 128, top-2", 128, 2), ("shared 32, top-2", 32, 2),
           ("1B plan 512, top-4", 512, 4)]


def timed(fn, args, dev, reps, warm):
    out = []
    for i in range(warm + reps):
        if dev == "cuda":
            torch.cuda.synchronize()
            a, b = (torch.cuda.Event(enable_timing=True) for _ in "ab")
            a.record()
            y = fn(*args)
            b.record()
            torch.cuda.synchronize()
            ms = a.elapsed_time(b)
        else:
            t = time.perf_counter()
            y = fn(*args)
            ms = (time.perf_counter() - t) * 1000
        if i >= warm:
            out.append(ms)
    return statistics.median(out), y


def fwd(x, w, offs):
    return torch._grouped_mm(x, w, offs=offs)


def gin(g, w, offs):
    return torch._grouped_mm(g, w.transpose(-2, -1), offs=offs)


def gw(x, g, offs):
    return torch._grouped_mm(x.t(), g, offs=offs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    dev = "cpu" if a.tiny else "cuda"
    TOK, H, F = (256, 32, 48) if a.tiny else (16 * 2048, 512, 1280)
    reps, warm = (2, 1) if a.tiny else (20, 5)
    mode = None if a.tiny else "max-autotune-no-cudagraphs"
    if dev == "cuda":
        print(f"ENV torch {torch.__version__}, GPU "
              f"{torch.cuda.get_device_name()}, capability "
              f"{torch.cuda.get_device_capability()}", flush=True)
        import triton
        print(f"ENV triton {triton.__version__}", flush=True)
    g = torch.Generator(dev).manual_seed(0)
    dt = torch.bfloat16
    rows = []
    for name, n, k in CONFIGS:
        n = max(2, n // 16) if a.tiny else n
        P = TOK * k
        e = torch.randint(n, (P,), device=dev, generator=g).sort().values
        offs = torch.zeros(n, dtype=torch.long, device=dev).scatter_add_(
            0, e, torch.ones_like(e)).cumsum(0).to(torch.int32)
        print(f"\n== {name}: {P:,} rows over {n} experts", flush=True)
        for mat, din, dout in (("gate/up", H, F), ("down", F, H)):
            store = torch.randn(n, dout, din, device=dev) * 0.02
            x = torch.randn(P, din, device=dev, dtype=dt)
            gr = torch.randn(P, dout, device=dev, dtype=dt)
            forms = []
            for lay in ("view", "contig"):
                w = store.to(dt).transpose(1, 2)            # (n, in, out)
                if lay == "contig":
                    w = w.contiguous()
                forms += [(f"forward ({lay})", fwd, (x, w, offs)),
                          (f"input grad ({lay})", gin, (gr, w, offs))]
            forms.append(("weight grad", gw, (x, gr, offs)))
            for fname, fn, args in forms:
                base, ref = timed(fn, args, dev, reps, warm)
                torch._dynamo.reset()
                cf = torch.compile(fn, dynamic=False, mode=mode)
                try:
                    ms, y = timed(cf, args, dev, reps, warm)
                    d = ((y.float() - ref.float()).abs().max()
                         / ref.float().abs().max()).item()
                    res = f"compiled {ms:7.3f} ms  rel diff {d:.1e}"
                except Exception as ex:
                    ms = None
                    msg = [s for s in str(ex).splitlines() if s.strip()]
                    err = next((s for s in msg if "Error" in s), msg[-1]
                               if msg else type(ex).__name__)
                    res = f"FAILED: {err.strip()[:110]}"
                print(f"  {mat:<7} {fname:<20} default {base:7.3f} ms  "
                      f"{res}", flush=True)
                rows.append((name, mat, fname, base, ms))
    print("\nSUMMARY per round, both matrices (gate/up counted twice):")
    for name, _, _ in CONFIGS:
        for f in ("forward (view)", "forward (contig)", "input grad (view)",
                  "input grad (contig)", "weight grad"):
            r = [x for x in rows if x[0] == name and x[2] == f]
            b = sum(x[3] * (2 if x[1] == "gate/up" else 1) for x in r)
            c = (sum(x[4] * (2 if x[1] == "gate/up" else 1) for x in r)
                 if all(x[4] is not None for x in r) else None)
            print(f"  {name:<20} {f:<20} default {b:7.2f} ms  compiled "
                  + (f"{c:7.2f} ms" if c is not None else "FAILED"),
                  flush=True)
    print("done: template probe", flush=True)


if __name__ == "__main__":
    main()
