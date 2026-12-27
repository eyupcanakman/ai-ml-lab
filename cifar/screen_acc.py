"""Accuracy screen for the 2-minute budget: ~45 configs, full runs, budget-gated.

Unlike screen.py (speed target: rank by TIME, epoch-3 loss as health check), an
accuracy target has no cheap early ranker -- epoch-3 loss can't order competitive
configs (r=+0.01, measured). So this screen is honest about the cost: every config
gets a full seed-0 run, and the only shortcut is a --bench-only gate that kills
over-budget configs for 20s instead of 2 minutes.

Reading the report: champion reference is 0.9310 +/- 0.0010 (3 seeds). Single-seed
gaps under ~0.004 are noise; over ~0.006 are real. Anything promising still needs
its own 3 seeds (and its own lr bracket if it changes the architecture).

    python screen_acc.py              # everything (~1.5-2h)
    python screen_acc.py reg wd      # only those groups
    python screen_acc.py --list
"""
import re
import subprocess
import sys

PY = ".venv/bin/python"
BUDGET = 122.0          # bench-est seconds; champion is 104.8

# The 2-minute champion: 0.9310 +/- 0.0010 (seeds 0/1/2), bench 104.8s.
REF_ACC = 0.9317        # its seed-0 value, the comparable number
BASE = ["--device", "mps", "--width", "32", "--blocks", "1,2,2", "--kernel", "3,3,3/5",
        "--epochs", "24", "--nesterov", "1",
        "--lowres", "8,16,20,24,28", "--lowres-epochs", "2,2,2,9,2",
        "--batch-size", "256", "--lr", "0.4", "--shift", "2", "--bn-lr-scale", "4",
        "--freeze-after", "19", "--freeze-upto", "stage1", "--label-smoothing", "0.1",
        "--eval-every", "99", "--tta-views", "4",
        "--model-file", "/tmp/screen_acc_scratch.pt"]

# Every entry keeps the freeze AFTER stage1 has trained at 28x28 (the measured rule),
# and epochs are pre-shrunk so wider/deeper nets have a chance of fitting the budget.
# All inherit lr 0.4 + ls 0.1 unless overridden -- known bias against configs whose
# lr optimum moved (the composability rule); winners get their own bracket later.
CONFIGS = [
    ("width", "w40 20ep", ["--width", "40", "--epochs", "20",
                           "--lowres-epochs", "2,2,2,7,2", "--freeze-after", "17"]),
    ("width", "w40 18ep", ["--width", "40", "--epochs", "18",
                           "--lowres-epochs", "1,2,2,7,2", "--freeze-after", "15"]),
    ("width", "w48 16ep", ["--width", "48", "--epochs", "16",
                           "--lowres-epochs", "1,1,2,6,2", "--freeze-after", "13"]),
    ("width", "w24 30ep (cheap+ls)", ["--width", "24", "--epochs", "30",
                                      "--lowres-epochs", "2,2,2,12,3",
                                      "--freeze-after", "23"]),

    ("mult", "mult 1,2,5 22ep", ["--stage-mult", "1,2,5", "--epochs", "22",
                                 "--lowres-epochs", "2,2,2,8,2", "--freeze-after", "18"]),
    ("mult", "mult 1,2,6 20ep", ["--stage-mult", "1,2,6", "--epochs", "20",
                                 "--lowres-epochs", "2,2,2,7,2", "--freeze-after", "17"]),
    ("mult", "mult 1,3,4 21ep", ["--stage-mult", "1,3,4", "--epochs", "21",
                                 "--lowres-epochs", "2,2,2,8,2", "--freeze-after", "18"]),
    ("mult", "mult 1,1,4 26ep", ["--stage-mult", "1,1,4", "--epochs", "26",
                                 "--lowres-epochs", "2,2,2,10,2", "--freeze-after", "21"]),

    ("kernel", "k 3,3,5 21ep", ["--kernel", "3,3,5", "--epochs", "21",
                                "--lowres-epochs", "2,2,2,8,2", "--freeze-after", "18"]),
    ("kernel", "k 3,3,3/7 22ep", ["--kernel", "3,3,3/7", "--epochs", "22",
                                  "--lowres-epochs", "2,2,2,8,2", "--freeze-after", "18"]),
    ("kernel", "k 3,5,3/5 19ep", ["--kernel", "3,5,3/5", "--epochs", "19",
                                  "--lowres-epochs", "2,2,2,7,2", "--freeze-after", "16"]),

    ("blocks", "blocks 1,3,2 22ep", ["--blocks", "1,3,2", "--epochs", "22",
                                     "--lowres-epochs", "2,2,2,8,2", "--freeze-after", "18"]),
    ("blocks", "blocks 2,2,2 21ep", ["--blocks", "2,2,2", "--epochs", "21",
                                     "--lowres-epochs", "2,2,2,8,2", "--freeze-after", "18"]),
    ("blocks", "blocks 1,2,3 20ep", ["--blocks", "1,2,3", "--kernel", "3,3,3/3/5",
                                     "--epochs", "20", "--lowres-epochs", "2,2,2,7,2",
                                     "--freeze-after", "17"]),
    ("blocks", "blocks 1,3,3 19ep", ["--blocks", "1,3,3", "--kernel", "3,3,3/3/5",
                                     "--epochs", "19", "--lowres-epochs", "2,2,2,7,2",
                                     "--freeze-after", "16"]),

    ("sched", "3 epochs at 28x28", ["--lowres-epochs", "2,2,2,8,3"]),
    ("sched", "extra rung 30", ["--lowres", "8,16,20,24,28,30",
                                "--lowres-epochs", "2,2,2,8,2,2", "--freeze-after", "20"]),
    ("sched", "start at 12x12", ["--lowres", "12,16,20,24,28"]),
    ("sched", "no tiny rungs", ["--lowres", "16,20,24,28", "--lowres-epochs", "3,3,9,2"]),
    ("sched", "26ep squeeze", ["--epochs", "26", "--lowres-epochs", "2,2,2,10,2",
                               "--freeze-after", "21"]),
    ("sched", "22ep (less)", ["--epochs", "22", "--lowres-epochs", "2,2,2,8,2",
                              "--freeze-after", "18"]),

    ("reg", "ls 0.05", ["--label-smoothing", "0.05"]),
    ("reg", "ls 0.15", ["--label-smoothing", "0.15"]),
    ("reg", "ls 0.2", ["--label-smoothing", "0.2"]),
    ("reg", "shift 3", ["--shift", "3"]),
    ("reg", "shift 3 + ls 0.15", ["--shift", "3", "--label-smoothing", "0.15"]),
    ("reg", "mixup 0.2", ["--mixup", "0.2"]),
    ("reg", "mixup 0.5", ["--mixup", "0.5"]),
    ("reg", "cutmix 0.5", ["--cutmix", "0.5"]),
    ("reg", "rotate 5", ["--rotate", "5"]),
    ("reg", "dropout 0.1", ["--dropout", "0.1"]),
    ("reg", "cutout 4", ["--cutout", "4"]),

    ("wd", "wd 3e-4", ["--weight-decay", "3e-4"]),
    ("wd", "wd 7e-4", ["--weight-decay", "7e-4"]),
    ("wd", "wd 1e-3", ["--weight-decay", "1e-3"]),

    ("lr", "lr 0.375", ["--lr", "0.375"]),
    ("lr", "lr 0.425", ["--lr", "0.425"]),

    ("bn", "bn-lr 2", ["--bn-lr-scale", "2"]),
    ("bn", "bn-lr 8", ["--bn-lr-scale", "8"]),
    ("opt", "momentum 0.95", ["--momentum", "0.95"]),

    ("freeze", "no freeze", ["--freeze-after", "0"]),
    ("freeze", "freeze later (21)", ["--freeze-after", "21"]),
    ("freeze", "freeze stage2, 26ep", ["--freeze-upto", "stage2", "--epochs", "26",
                                       "--lowres-epochs", "2,2,2,10,2",
                                       "--freeze-after", "21"]),

    ("misc", "tta 6 views", ["--tta-views", "6"]),
]

ACC = re.compile(r"^  (?:plain|\+ TTA \d views)\s+(0\.\d+)", re.M)
GAP = re.compile(r"gap ([+-]\d\.\d+)")
BENCH = re.compile(r"BENCH params=(\d+) epochs=(\d+) est=([\d.]+)")


def call(extra, mode):
    p = subprocess.run([PY, "train_resnet.py"] + BASE + extra + mode,
                       capture_output=True, text=True)
    return p.stdout, p.stderr


def main():
    sel = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--list" in sys.argv:
        for i, (g, lab, ex) in enumerate(CONFIGS, 1):
            print(f"{i:3d}  {g:8s} {lab:24s} {' '.join(ex)}")
        return
    todo = [c for c in CONFIGS if not sel or c[0] in sel]
    print(f"screening {len(todo)} configs, ~2.2 min each that fits the budget\n")
    rows = []
    for i, (g, lab, ex) in enumerate(todo, 1):
        o, e = call(ex, ["--bench-only", "12"])
        b = BENCH.search(o)
        if not b:
            print(f"[{i:2d}/{len(todo)}] {lab:24s} BENCH FAILED  "
                  f"{(e.strip().splitlines() or ['?'])[-1][:50]}")
            continue
        est, nw = float(b.group(3)), int(b.group(1))
        if est > BUDGET:
            print(f"[{i:2d}/{len(todo)}] {lab:24s} est {est:5.1f}s  OVER BUDGET, skipped")
            rows.append((None, None, est, nw, g, lab))
            continue
        o2, e2 = call(ex, [])
        accs = [float(v) for v in ACC.findall(o2)]
        if not accs:
            print(f"[{i:2d}/{len(todo)}] {lab:24s} RUN FAILED  "
                  f"{(e2.strip().splitlines() or ['?'])[-1][:50]}")
            continue
        gm = GAP.findall(o2)
        gap = float(gm[-1]) if gm else 0.0
        rows.append((max(accs), gap, est, nw, g, lab))
        print(f"[{i:2d}/{len(todo)}] {lab:24s} est {est:5.1f}s  acc {max(accs):.4f}  "
              f"gap {gap:+.3f}")

    print("\n" + "=" * 84)
    print(f"{'acc':>7s} {'vs ref':>7s} {'gap':>7s} {'est':>7s} {'params':>9s}  "
          f"{'group':7s} {'config':24s} verdict")
    print("=" * 84)
    for acc, gap, est, nw, g, lab in sorted(rows, key=lambda r: -(r[0] or 0)):
        if acc is None:
            print(f"{'--':>7s} {'--':>7s} {'--':>7s} {est:6.1f}s {nw:9d}  {g:7s} "
                  f"{lab:24s} over budget")
            continue
        d = acc - REF_ACC
        v = ("BEATS champion: bracket lr + 3 seeds" if d > 0.004
             else "tie: seeds only if cheap or interesting" if d > -0.004
             else "loses")
        print(f"{acc:7.4f} {d:+7.4f} {gap:+7.3f} {est:6.1f}s {nw:9d}  {g:7s} {lab:24s} {v}")
    print(f"\nReference: champion seed-0 = {REF_ACC} (3-seed mean 0.9310 +/- 0.0010).")
    print("Single-seed reads: |d| < 0.004 is noise, > 0.006 is probably real.")
    print("Architecture winners still owe their own lr bracket before the seed battery.")


if __name__ == "__main__":
    main()
