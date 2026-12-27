"""Seed battery for the screen_acc.py leaders.

The screen ran 43 single-seed configs. At sigma ~0.0015 the best of 43 noise draws
sits ~+0.0035 above the mean, and the top config came in at +0.0028 -- so NOTHING
in that report individually beats the champion. What survives is two monotone
trends, each averaging several runs:

    freeze:  none 0.9345 > @21 0.9333 > @19 (champ) 0.9317 > stage2 0.9308
    bn-lr:   8 -> 0.9345,  4 (champ) -> 0.9317,  2 -> 0.9309

Both point the same way and both mechanisms are independent (which params get
gradients vs how fast BN affines move), so this tests each on its own seeds, the
combination, and one step past the top of the bn-lr bracket.

    python -u confirm_acc.py
"""
import re
import subprocess
import sys
import time

PY = ".venv/bin/python"
BASE = ["--device", "mps", "--width", "32", "--blocks", "1,2,2", "--kernel", "3,3,3/5",
        "--epochs", "24", "--nesterov", "1",
        "--lowres", "8,16,20,24,28", "--lowres-epochs", "2,2,2,9,2",
        "--batch-size", "256", "--lr", "0.4", "--shift", "2", "--bn-lr-scale", "4",
        "--freeze-after", "19", "--freeze-upto", "stage1", "--label-smoothing", "0.1",
        "--eval-every", "99", "--tta-views", "4",
        "--model-file", "/tmp/confirm_acc_scratch.pt"]

# champion seed 0/1/2 = 0.9317 / 0.9314 / 0.9299, mean 0.9310 +/- 0.0010
CHAMP = {0: 0.9317, 1: 0.9314, 2: 0.9299}

RUNS = [
    # (label, extra flags, seeds still needed -- seed 0 came from the screen)
    ("bn-lr 8",              ["--bn-lr-scale", "8"],                        [1, 2]),
    ("no freeze",            ["--freeze-after", "0"],                       [1, 2]),
    ("bn-lr 8 + no freeze",  ["--bn-lr-scale", "8", "--freeze-after", "0"], [0, 1, 2]),
    ("bn-lr 16",             ["--bn-lr-scale", "16"],                       [0]),
]
SCREEN_SEED0 = {"bn-lr 8": 0.9345, "no freeze": 0.9345}

ACC = re.compile(r"^  (?:plain|\+ TTA \d views)\s+(0\.\d+)", re.M)


def run(extra, seed):
    t = time.time()
    p = subprocess.run([PY, "train_resnet.py"] + BASE + extra + ["--seed", str(seed)],
                       capture_output=True, text=True)
    accs = [float(v) for v in ACC.findall(p.stdout)]
    if not accs:
        print(f"    FAILED  {(p.stderr.strip().splitlines() or ['?'])[-1][:70]}")
        return None
    return max(accs), time.time() - t


def main():
    results = {}
    for lab, extra, seeds in RUNS:
        vals = []
        if lab in SCREEN_SEED0:
            vals.append(SCREEN_SEED0[lab])
            print(f"{lab:22s} seed 0  {SCREEN_SEED0[lab]:.4f}  (from the screen)")
        for s in seeds:
            r = run(extra, s)
            if r is None:
                continue
            acc, dt = r
            vals.append(acc)
            print(f"{lab:22s} seed {s}  {acc:.4f}  ({dt:.0f}s wall)")
            sys.stdout.flush()
        results[lab] = vals

    print("\n" + "=" * 66)
    print(f"{'config':22s} {'n':>2s} {'mean':>8s} {'std':>7s} {'vs champ':>9s}  verdict")
    print("=" * 66)
    cm = sum(CHAMP.values()) / len(CHAMP)
    cs = (sum((v - cm) ** 2 for v in CHAMP.values()) / (len(CHAMP) - 1)) ** 0.5
    print(f"{'CHAMPION':22s} {len(CHAMP):2d} {cm:8.4f} {cs:7.4f} {'--':>9s}")
    for lab, vals in results.items():
        if not vals:
            continue
        n = len(vals)
        m = sum(vals) / n
        sd = ((sum((v - m) ** 2 for v in vals) / (n - 1)) ** 0.5) if n > 1 else float("nan")
        d = m - cm
        # pooled-ish: champion sigma is 0.0010 over 3 seeds, so the s.e. of a
        # 3-seed mean is ~0.0006 and a real difference needs ~2x that.
        v = ("NEW CHAMPION" if d > 0.0015 else
             "tie -- keep the cheaper one" if d > -0.0015 else "loses")
        print(f"{lab:22s} {n:2d} {m:8.4f} {sd:7.4f} {d:+9.4f}  {v}")


if __name__ == "__main__":
    main()
