"""Screen configs cheaply: measure predicted run TIME, then check they are not broken.

WHAT ROUND 1 TAUGHT US
----------------------
Correlating loss-at-epoch-N against final accuracy on this project:

                          across ALL configs     among COMPETITIVE configs
    loss at epoch  1            -0.86                     +0.01
    loss at epoch  5            -0.98                     -0.41
    loss at epoch  9            -0.99                     -0.69

An early loss reliably separates a BROKEN config from a working one and says essentially
NOTHING about which working config wins. Round 1 proved it the hard way: the best epoch-3
loss of all 53 configs belonged to `whiten stem`, which we had already measured finishing
BELOW the champion.

So the loss is a filter, not a ranking. What actually produced round 1's two candidates was
the parameter count and a separate timing benchmark. This version measures the time itself
via --bench-only, so each config reports:

    est run time   <- the decision variable, since the goal is speed at >= 90%
    loss@3         <- only asks "is this broken"
    params         <- context

Sorted by time, because a config that is not faster cannot serve the stated goal no matter
how good its loss looks.

    python screen.py                 # everything
    python screen.py narrow depth    # only those groups
    python screen.py --list
"""
import re
import subprocess
import sys

PY = ".venv/bin/python"

# The champion as of round 3: 0.9016 +/- 0.0011 in 42.9s.
BASE = ["--device", "mps", "--width", "24", "--blocks", "1,2,2", "--kernel", "3,3,3/5",
        "--epochs", "12", "--nesterov", "1",
        "--lowres", "8,16,20,24,28", "--lowres-epochs", "1,1,1,5,1",
        "--batch-size", "256,256,256,128", "--lr", "0.3", "--shift", "2",
        "--bn-lr-scale", "4", "--freeze-after", "9", "--freeze-upto", "stage1",
        "--eval-every", "99", "--tta-views", "1", "--eval-at-train-res", "1",
        "--model-file", "/tmp/screen_scratch.pt"]

# NOTE: --freeze-after only acts from epoch 10, so freeze variants are invisible to a
# 3-epoch screen and are deliberately absent. Same for anything that only changes the tail.
CONFIGS = [
    ("_", "champion (reference)", []),

    # EPOCH BUDGET. Only ever tested on the old 7-block net, where 11 lost and 13 gained
    # nothing. This net is smaller and cheaper per epoch, so the trade may have moved. The
    # tail is held at 3 full-res epochs and the 24x24 block absorbs the change; --freeze-after
    # tracks the last low-res epoch, since freezing before stage 1 has seen 28x28 costs 0.004.
    ("epochs", "10 epochs", ["--epochs", "10", "--lowres-epochs", "1,1,1,3,1",
                             "--freeze-after", "7"]),
    ("epochs", "11 epochs", ["--epochs", "11", "--lowres-epochs", "1,1,1,4,1",
                             "--freeze-after", "8"]),
    ("epochs", "13 epochs", ["--epochs", "13", "--lowres-epochs", "1,1,1,6,1",
                             "--freeze-after", "10"]),
    ("epochs", "14 epochs", ["--epochs", "14", "--lowres-epochs", "1,1,1,7,1",
                             "--freeze-after", "11"]),
    ("epochs", "16 epochs", ["--epochs", "16", "--lowres-epochs", "1,1,1,9,1",
                             "--freeze-after", "13"]),

    # KERNEL. 5x5 in stage 3 is what made this champion; how much more is there?
    ("kernel", "k 3,3,5 (both blocks)", ["--kernel", "3,3,5"]),
    ("kernel", "k 3,3,3/7", ["--kernel", "3,3,3/7"]),
    ("kernel", "k 3,3,7", ["--kernel", "3,3,7"]),
    ("kernel", "k 3,5,3/5", ["--kernel", "3,5,3/5"]),
    ("kernel", "k 5,3,3/5", ["--kernel", "5,3,3/5"]),

    # WIDTH placement, re-asked on the shallower net.
    ("mult", "mult 1,2,6", ["--stage-mult", "1,2,6"]),
    ("mult", "mult 1,2,5", ["--stage-mult", "1,2,5"]),
    ("mult", "mult 1,1,4", ["--stage-mult", "1,1,4"]),
    ("mult", "mult 1,3,4", ["--stage-mult", "1,3,4"]),
    ("mult", "mult 1,2,3", ["--stage-mult", "1,2,3"]),

    # DEPTH around 1,2,2. Kernel spec has to match each stage-3 block count.
    ("blocks", "blocks 1,3,2", ["--blocks", "1,3,2", "--kernel", "3,3,3/5"]),
    ("blocks", "blocks 1,2,3", ["--blocks", "1,2,3", "--kernel", "3,3,3/3/5"]),
    ("blocks", "blocks 2,2,2", ["--blocks", "2,2,2", "--kernel", "3,3,3/5"]),
    ("blocks", "blocks 1,4,2", ["--blocks", "1,4,2", "--kernel", "3,3,3/5"]),

    # RESOLUTION PLAN. All of these keep epochs 1-3 at 8/16/20 so loss@3 stays comparable.
    ("~res", "2 epochs at 28x28", ["--lowres-epochs", "1,1,1,4,2"]),
    ("~res", "2 epochs at 20x20", ["--lowres-epochs", "1,1,2,4,1"]),
    ("~res", "10 low-res, 2 full", ["--lowres-epochs", "1,1,1,6,1", "--freeze-after", "10"]),
    ("~res", "extra rung at 30", ["--lowres", "8,16,20,24,28,30",
                                 "--lowres-epochs", "1,1,1,4,1,1", "--freeze-after", "9"]),
    ("res", "rungs 8,16,20,26,30", ["--lowres", "8,16,20,26,30",
                                    "--lowres-epochs", "1,1,1,5,1"]),

    # RETUNE. A shallower net has a different weight norm, and BN makes the effective step
    # size scale as lr/||W||^2, so the inherited lr and decay are not guaranteed to transfer.
    # --freeze-upto stage2 is invisible to loss@3 but its TIME is priced correctly by --bench.
    ("retune", "lr 0.35", ["--lr", "0.35"]),
    ("retune", "lr 0.25", ["--lr", "0.25"]),
    ("retune", "wd 3e-4", ["--weight-decay", "3e-4"]),
    ("retune", "shift 3", ["--shift", "3"]),
    ("retune", "bn-lr 8", ["--bn-lr-scale", "8"]),
    ("~retune", "freeze-upto stage2", ["--freeze-upto", "stage2"]),
]

EP3 = re.compile(r"^epoch\s+3\s+.*loss\s+([\d.]+).*test\s+([\d.]+)", re.M)
BENCH = re.compile(r"BENCH params=(\d+) epochs=(\d+) est=([\d.]+)")


def call(extra, mode):
    p = subprocess.run([PY, "train_resnet.py"] + BASE + extra + mode,
                       capture_output=True, text=True)
    return p.stdout, p.stderr


def bench(extra):
    o, e = call(extra, ["--bench-only", "12"])
    b = BENCH.search(o)
    return (float(b.group(3)), int(b.group(1))) if b else (None, None)


def run(extra, time_only=False):
    o, e = call(extra, ["--bench-only", "12"])
    b = BENCH.search(o)
    if not b:
        return None, None, None, None, (e.strip().splitlines() or ["?"])[-1]
    if time_only:            # identical to the reference through epoch 3: nothing to learn
        return float(b.group(3)), None, None, int(b.group(1)), ""
    o2, e2 = call(extra, ["--stop-after", "3"])
    m = EP3.search(o2)
    if not m:
        return None, None, None, None, (e2.strip().splitlines() or ["?"])[-1]
    return float(b.group(3)), float(m.group(1)), float(m.group(2)), int(b.group(1)), ""


def main():
    sel = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--list" in sys.argv:
        for i, (g, lab, ex) in enumerate(CONFIGS, 1):
            print(f"{i:3d}  {g:8s} {lab:26s} {' '.join(ex)}")
        return
    todo = [c for c in CONFIGS if not sel or c[0] in sel or c[0] == "_"]
    print(f"screening {len(todo)} configs (~{len(todo) * 19 / 60:.0f} min)\n")
    # The machine is shared. Re-bench the reference every REBENCH configs and divide every
    # measurement by the interpolated reference, so a competing process shows up as a warning
    # instead of silently inflating whichever configs happened to run while it was busy.
    REBENCH = 5
    anchors = [(0, bench([])[0])]
    print(f"reference bench: {anchors[0][1]:.1f}s")
    rows = []
    for i, (g, lab, ex) in enumerate(todo, 1):
        if i > 1 and (i - 1) % REBENCH == 0:
            r, _ = bench([])
            drift = r / anchors[0][1]
            anchors.append((i - 1, r))
            if drift > 1.15 or drift < 0.87:
                print(f"   ! reference now {r:.1f}s ({drift:.2f}x the first): "
                      f"machine is busy, normalising")
        est, loss, te, nw, err = run(ex, time_only=g.startswith("~"))
        if est is None:
            print(f"[{i:2d}/{len(todo)}] {lab:26s} FAILED  {err[:60]}")
            continue
        # linear interpolation between the two nearest reference measurements
        lo = max([a for a in anchors if a[0] <= i], key=lambda a: a[0])
        hi = min([a for a in anchors if a[0] >= i], key=lambda a: a[0], default=lo)
        f = 0 if hi[0] == lo[0] else (i - lo[0]) / (hi[0] - lo[0])
        local = lo[1] + f * (hi[1] - lo[1])
        rows.append((est / local * anchors[0][1], loss, te, nw, g, lab))
        ls = "  (time only)" if loss is None else f"  loss {loss:.3f}  test {te:.4f}"
        print(f"[{i:2d}/{len(todo)}] {lab:26s} est {est/local*anchors[0][1]:5.1f}s{ls}")

    ref = next((r for r in rows if r[5].startswith("champion")), None)
    print("\n" + "=" * 80)
    print(f"{'est run':>8s} {'vs':>6s} {'loss@3':>7s} {'test@3':>7s} {'params':>9s}  "
          f"{'group':8s} {'config':26s} verdict")
    print("=" * 80)
    for est, loss, te, nw, g, lab in sorted(rows, key=lambda r: r[0]):
        if ref is None:
            v = ""
        elif loss is None:
            v = ("FASTER, time-only: no epoch-3 signal" if est < ref[0] * 0.97
                 else "slower, time-only")
        elif loss > ref[1] * 1.12:
            v = "BROKEN, drop"
        elif est > ref[0] * 1.03:
            v = "slower: accuracy play only"
        elif est > ref[0] * 0.97:
            v = "same speed, no reason"
        elif loss > ref[1] * 1.06:
            v = "faster but lagging: risky"
        else:
            v = "FASTER + healthy -> FULL RUN"
        lt = f"{loss:7.3f} {te:7.4f}" if loss is not None else f"{'--':>7s} {'--':>7s}"
        print(f"{est:7.1f}s {est/ref[0]:5.2f}x {lt} {nw:9d}  {g:8s} {lab:26s} {v}")
    print("\nSorted by TIME, because a config that is not faster cannot serve the goal.")
    print("loss@3 only answers 'is this broken' (r=+0.01 among competitive configs).")
    print("Every survivor still needs 12 epochs on 3 seeds; that is what decides.")


if __name__ == "__main__":
    main()
