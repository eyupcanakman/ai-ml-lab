"""Run one CIFAR-100 config across several seeds and report mean/std against the baseline.

The single most repeated mistake in this project was believing one run. On CIFAR-100 the
seed spread is ~0.004, so a config needs to clear ~0.010 on the screen to be worth calling
this at all, and its 3-seed mean needs to clear ~0.008 to be a real winner.

Everything after the tool's own flags is passed straight to train_resnet.py, so this
composes with anything the screen turns up:

    python seeds.py --mixup 0.2
    python seeds.py --n 5 --lr 0.35 --mixup 0.2 --dropout 0.1
    python seeds.py --ref 0.7199 --cutout 8
"""
import argparse
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

PY = ".venv/bin/python"
BASE = ["--device", "mps", "--dataset", "cifar100",
        "--width", "32", "--blocks", "1,2,2", "--kernel", "3,3,3/5",
        "--epochs", "24", "--nesterov", "1",
        "--lowres", "8,16,20,24,28", "--lowres-epochs", "2,2,2,9,2",
        "--batch-size", "256", "--lr", "0.4", "--shift", "2", "--bn-lr-scale", "4",
        "--freeze-after", "19", "--freeze-upto", "stage1", "--label-smoothing", "0.1",
        "--eval-every", "99", "--tta-views", "4"]

ACC = re.compile(r"^  (?:plain|\+ TTA \d views)\s+(0\.\d+)", re.M)
GAP = re.compile(r"gap ([+-]\d\.\d+)")


def main():
    # allow_abbrev=False so a passthrough flag can never be swallowed as a prefix of ours.
    ap = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    ap.add_argument("--n", type=int, default=3, help="how many seeds (default 3)")
    ap.add_argument("--ref", type=float, default=0.7207,
                    help="baseline mean to compare against (default: champion on CIFAR-100)")
    ap.add_argument("--jobs", type=int, default=3,
                    help="seeds to run at once. The step is launch-bound on this GPU, so "
                         "concurrent runs cost far less than N times one run; 3 seeds at "
                         "--jobs 3 finish in roughly the time of one (default 3)")
    ap.add_argument("-h", "--help", action="help")
    args, extra = ap.parse_known_args()

    label = " ".join(extra) or "(baseline, no overrides)"
    print(f"{label}\n{args.n} seeds vs baseline {args.ref:.4f}, {args.jobs} at a time\n")
    t0 = time.time()

    def one(s):
        t = time.time()
        print(f"  seed {s}  started")
        sys.stdout.flush()
        p = subprocess.run([PY, "train_resnet.py"] + BASE + extra +
                           ["--seed", str(s), "--model-file", f"/tmp/seeds_{s}.pt"],
                           capture_output=True, text=True)
        found = [float(v) for v in ACC.findall(p.stdout)]
        gm = GAP.findall(p.stdout)
        return (s, max(found) if found else None,
                float(gm[-1]) if gm else 0.0, time.time() - t,
                (p.stderr.strip().splitlines() or ["?"])[-1][:70])

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        out = sorted(pool.map(one, range(args.n)))
    accs, gaps = [], []
    for s, a, g, dt, err in out:
        if a is None:
            print(f"  seed {s}  FAILED  {err}")
            continue
        accs.append(a)
        gaps.append(g)
        print(f"  seed {s}  {a:.4f}  gap {g:+.3f}  ({dt:.0f}s)")

    if not accs:
        sys.exit("every run failed")
    m = statistics.mean(accs)
    sd = statistics.stdev(accs) if len(accs) > 1 else float("nan")
    d = m - args.ref
    # s.e. of a 3-seed mean at sigma 0.004 is ~0.0023, and comparing two such means needs
    # about 2x that, so 0.008 is the honest bar for calling something a real improvement.
    v = ("REAL WINNER" if d > 0.008 else
         "tie -- keep the simpler config" if d > -0.008 else "loses")
    print(f"\nmean {m:.4f} +/- {sd:.4f}   vs baseline {d:+.4f}   {v}")
    print(f"{len(accs)} seeds in {(time.time() - t0) / 60:.1f}m wall "
          f"({(time.time() - t0) / len(accs):.0f}s each; serial would be ~116s each)")
    print(f"mean gap {statistics.mean(gaps):+.3f}  (baseline is +0.184; a winner should "
          f"shrink this AND raise accuracy)")


if __name__ == "__main__":
    main()
