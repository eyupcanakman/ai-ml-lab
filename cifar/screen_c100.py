"""Config screen for CIFAR-100, starting from the CIFAR-10 champion.

The champion transfers unchanged and already scores 0.7207 +/- 0.0031 here. What makes
this sweep worth running is the train/test gap: +0.182 on CIFAR-100 against +0.058 on
CIFAR-10. The CIFAR-10 model was STEP-limited, which is why every regularizer tested
against it did nothing; this one is OVERFIT-limited, the exact regime those tools exist
for. So `reg` is the hypothesis and everything else is support.

Two numbers differ from screen_acc.py and both change how you read the report:

  noise floor  CIFAR-100 seeds spread 0.0031 (0.7172 / 0.7225 / 0.7225) against
               CIFAR-10's 0.0010. A single-seed difference under ~0.010 means NOTHING.
  head size    the classifier went 10 -> 100 outputs. Bracketed 2026-08-08: lr is FLAT
               from 0.35 to 0.50 and only 0.30 loses, so 0.4 stays.

Same rule as before, learned the expensive way: a big single-seed screen can only
ELIMINATE. Anything that looks like a winner goes through seeds.py before you believe it.

SPEED. Two things make this much faster than one-config-at-a-time:

  --jobs N   The training step on this GPU is launch-bound, not compute- or
             bandwidth-bound: measured effective bandwidth was ~23 GB/s against a
             264 GB/s peak, and per-image cost sat 9-11x above the compute floor. A
             single process leaves the GPU mostly idle waiting on kernel dispatch, so
             running several configs at once costs far less than N times one config.
             Start with 3 and read the throughput line at the end.
  bench gate Only configs that actually change the cost (width, epochs, blocks, kernel,
             stage-mult, resolution plan, batch size, TTA views) get a --bench-only
             timing pass. For a dose change like `--mixup 0.4` the cost is identical to
             the baseline, so paying 20s to re-measure it was pure waste: that is 28 of
             the 35 configs here.

    python screen_c100.py --list
    python screen_c100.py --jobs 3            # all 35
    python screen_c100.py --jobs 3 reg wd     # the main event
"""
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

PY = ".venv/bin/python"
BUDGET = 122.0          # bench-est seconds, same 2-minute budget as the CIFAR-10 target

# Champion config, dataset switched. Baseline 3 seeds = 0.7207 +/- 0.0031, gap +0.182.
REF_ACC = 0.7172        # seed 0, the directly comparable number
REF_MEAN = 0.7207
NOISE = 0.010           # single-seed threshold: below this, a difference is not evidence
BASE = ["--device", "mps", "--dataset", "cifar100",
        "--width", "32", "--blocks", "1,2,2", "--kernel", "3,3,3/5",
        "--epochs", "24", "--nesterov", "1",
        "--lowres", "8,16,20,24,28", "--lowres-epochs", "2,2,2,9,2",
        "--batch-size", "256", "--lr", "0.4", "--shift", "2", "--bn-lr-scale", "4",
        "--freeze-after", "19", "--freeze-upto", "stage1", "--label-smoothing", "0.1",
        "--eval-every", "99", "--tta-views", "4"]

# Flags that change how long a run takes. Anything whose overrides touch none of these
# costs exactly what the baseline costs, so it skips the timing pass entirely.
COST_FLAGS = {"--width", "--epochs", "--blocks", "--kernel", "--stage-mult",
              "--lowres", "--lowres-epochs", "--batch-size", "--tta-views", "--groups"}

CONFIGS = [
    # lr was bracketed 2026-08-08: flat 0.35-0.50, only 0.30 loses. Kept for the record;
    # skip this group unless something changes the model's size again.
    ("lr", "lr 0.30", ["--lr", "0.30"]),
    ("lr", "lr 0.35", ["--lr", "0.35"]),
    ("lr", "lr 0.45", ["--lr", "0.45"]),
    ("lr", "lr 0.50", ["--lr", "0.50"]),

    # THE hypothesis. Every one of these was measured as dead or harmful on CIFAR-10;
    # all of them are being given a second trial in the regime they were designed for.
    ("reg", "mixup 0.2", ["--mixup", "0.2"]),
    ("reg", "mixup 0.4", ["--mixup", "0.4"]),
    ("reg", "mixup 0.8", ["--mixup", "0.8"]),
    ("reg", "cutmix 0.5", ["--cutmix", "0.5"]),
    ("reg", "cutmix 1.0", ["--cutmix", "1.0"]),
    ("reg", "cutout 4", ["--cutout", "4"]),
    ("reg", "cutout 8", ["--cutout", "8"]),
    ("reg", "rotate 5", ["--rotate", "5"]),
    ("reg", "rotate 10", ["--rotate", "10"]),
    ("reg", "shift 3", ["--shift", "3"]),
    ("reg", "shift 4", ["--shift", "4"]),
    ("reg", "dropout 0.1", ["--dropout", "0.1"]),
    ("reg", "dropout 0.2", ["--dropout", "0.2"]),
    ("reg", "dropout 0.3", ["--dropout", "0.3"]),
    ("reg", "ls off", ["--label-smoothing", "0"]),
    ("reg", "ls 0.05", ["--label-smoothing", "0.05"]),
    ("reg", "ls 0.2", ["--label-smoothing", "0.2"]),

    # With BatchNorm, weight decay throttles the effective lr rather than regularizing
    # (measured on CIFAR-10), so treat any win here as an lr result, not a reg result.
    ("wd", "wd 1e-3", ["--weight-decay", "1e-3"]),
    ("wd", "wd 2e-3", ["--weight-decay", "2e-3"]),
    ("wd", "wd 5e-3", ["--weight-decay", "5e-3"]),

    # 100 classes out of 1.21M weights. Under a fixed clock extra width was NEUTRAL on
    # CIFAR-10 (w48 tied at 2.25x the params); with 10x the classes that may not hold.
    # Epochs are pre-cut so the bigger nets still fit the budget.
    ("cap", "w40 20ep", ["--width", "40", "--epochs", "20",
                         "--lowres-epochs", "2,2,2,7,2", "--freeze-after", "17"]),
    ("cap", "w48 16ep", ["--width", "48", "--epochs", "16",
                         "--lowres-epochs", "1,1,2,6,2", "--freeze-after", "13"]),
    ("cap", "mult 1,2,6 20ep", ["--stage-mult", "1,2,6", "--epochs", "20",
                                "--lowres-epochs", "2,2,2,7,2", "--freeze-after", "17"]),
    ("cap", "k 3,3,5 21ep", ["--kernel", "3,3,5", "--epochs", "21",
                             "--lowres-epochs", "2,2,2,8,2", "--freeze-after", "18"]),
    ("cap", "blocks 1,3,3 19ep", ["--blocks", "1,3,3", "--kernel", "3,3,3/3/5",
                                  "--epochs", "19", "--lowres-epochs", "2,2,2,7,2",
                                  "--freeze-after", "16"]),

    ("sched", "26ep", ["--epochs", "26", "--lowres-epochs", "2,2,2,10,2",
                       "--freeze-after", "21"]),
    ("sched", "3 epochs at 28x28", ["--lowres-epochs", "2,2,2,8,3"]),
    ("sched", "no tiny rungs", ["--lowres", "16,20,24,28", "--lowres-epochs", "3,3,9,2"]),

    # On CIFAR-10 the freeze ladder was monotone (less freezing scored higher) but every
    # step sat inside the noise. A bigger gap may separate them here.
    ("freeze", "no freeze", ["--freeze-after", "0"]),
    ("freeze", "freeze later (21)", ["--freeze-after", "21"]),

    # TTA is worth ~+0.013 on CIFAR-100 against ~+0.006 on CIFAR-10, so more views may pay.
    ("tta", "tta 6 views", ["--tta-views", "6"]),
]

ACC = re.compile(r"^  (?:plain|\+ TTA \d views)\s+(0\.\d+)", re.M)
GAP = re.compile(r"gap ([+-]\d\.\d+)")
BENCH = re.compile(r"BENCH params=(\d+) epochs=(\d+) est=([\d.]+)")


def call(extra, mode, tag):
    p = subprocess.run([PY, "train_resnet.py"] + BASE + extra + mode +
                       ["--model-file", f"/tmp/screen_c100_{tag}.pt"],
                       capture_output=True, text=True)
    return p.stdout, p.stderr


def main():
    argv = sys.argv[1:]
    jobs = 1
    if "--jobs" in argv:
        i = argv.index("--jobs")
        jobs = int(argv[i + 1])
        del argv[i:i + 2]
    sel = [a for a in argv if not a.startswith("--")]
    if "--list" in argv:
        for i, (g, lab, ex) in enumerate(CONFIGS, 1):
            timed = "timed" if COST_FLAGS & set(ex) else "     "
            print(f"{i:3d}  {g:7s} {timed} {lab:22s} {' '.join(ex)}")
        return
    todo = [c for c in CONFIGS if not sel or c[0] in sel]

    # Timing pass, SERIAL and first: a --bench-only number measured while N other configs
    # are hammering the same GPU would be meaningless, and only these few need one.
    timed = [c for c in todo if COST_FLAGS & set(c[2])]
    free = [c for c in todo if not (COST_FLAGS & set(c[2]))]
    print(f"screening {len(todo)} configs on CIFAR-100 with {jobs} job(s)")
    print(f"  {len(free)} cost the same as the baseline and skip the timing pass")
    print(f"  {len(timed)} change the cost and get a serial --bench-only gate first\n")
    est_of, over = {}, []
    for g, lab, ex in timed:
        o, _ = call(ex, ["--bench-only", "12"], "bench")
        b = BENCH.search(o)
        est_of[lab] = float(b.group(3)) if b else 0.0
        if b and float(b.group(3)) > BUDGET:
            over.append((None, None, float(b.group(3)), int(b.group(1)), g, lab))
            print(f"  gate  {lab:22s} est {float(b.group(3)):5.1f}s  OVER BUDGET, skipped")
    todo = [c for c in todo if not any(c[1] == r[5] for r in over)]

    rows, t0, done = list(over), time.time(), 0

    def run_one(item):
        i, (g, lab, ex) = item
        # Printed when a worker PICKS UP the config, not when it was queued: with N jobs
        # you see exactly N of these at a time, so the screen is never silent while busy.
        print(f"    ...    {lab:22s} started")
        sys.stdout.flush()
        o, e = call(ex, [], f"w{i}")
        accs = [float(v) for v in ACC.findall(o)]
        gm = GAP.findall(o)
        err = (e.strip().splitlines() or ["?"])[-1][:50]
        return g, lab, ex, accs, (float(gm[-1]) if gm else 0.0), err

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(run_one, it) for it in enumerate(todo)]
        for f in as_completed(futs):
            g, lab, ex, accs, gap, err = f.result()
            done += 1
            if not accs:
                print(f"[{done:2d}/{len(todo)}] {lab:22s} RUN FAILED  {err}")
                continue
            rows.append((max(accs), gap, est_of.get(lab, 0.0), 0, g, lab))
            el = time.time() - t0
            print(f"[{done:2d}/{len(todo)}] {lab:22s} acc {max(accs):.4f}  "
                  f"gap {gap:+.3f}   {el / done:5.1f}s/config, {el / 60:.0f}m elapsed")
            sys.stdout.flush()

    print("\n" + "=" * 84)
    print(f"{'acc':>7s} {'vs ref':>7s} {'gap':>7s} {'est':>7s}  {'group':7s} "
          f"{'config':22s} verdict")
    print("=" * 84)
    for acc, gap, est, _nw, g, lab in sorted(rows, key=lambda r: -(r[0] or 0)):
        if acc is None:
            print(f"{'--':>7s} {'--':>7s} {'--':>7s} {est:6.1f}s  {g:7s} "
                  f"{lab:22s} over budget")
            continue
        d = acc - REF_ACC
        v = ("REAL: run seeds.py on it" if d > NOISE
             else "noise, ignore" if d > -NOISE else "loses")
        e = f"{est:6.1f}s" if est else "     -"
        print(f"{acc:7.4f} {d:+7.4f} {gap:+7.3f} {e}  {g:7s} {lab:22s} {v}")
    el = time.time() - t0
    print(f"\n{len(todo)} runs in {el / 60:.0f}m at {jobs} job(s) = {el / max(done,1):.1f}s "
          f"per config wall-clock (a lone run is ~116s; anything below that is the win)")
    print(f"Baseline: seed 0 = {REF_ACC}, 3-seed mean {REF_MEAN} +/- 0.0031, gap +0.182.")
    print(f"CIFAR-100 seed noise is ~3x CIFAR-10's, so |d| < {NOISE} is not evidence.")
    print("Watch the GAP column: a regularizer that shrinks the gap WITHOUT raising acc")
    print("is removing train fit and test fit together, which is what happened on CIFAR-10.")


if __name__ == "__main__":
    main()
