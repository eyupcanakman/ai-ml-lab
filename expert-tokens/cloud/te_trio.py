"""Kaggle 2xT4 lane for the token screen (2026-12-06).

Builds the token corpus (te_prep full TinyStories + te_tok 4,096 BPE), runs a
100-step speed probe of three jobs, then the three full jobs only if the probe
projects they finish inside this session: the 16K-expert bank (GPU 0), its
dense partner (MLP 80) and the zero-expert control (GPU 1, one after the
other). Same settings as the G4 screen except fp32 (T4 has no bf16 hardware).
Everything lands in /kaggle/working (logs, results json, small checkpoints).
"""
import glob, json, os, re, shutil, subprocess, sys, time

W = "/kaggle/working"
T = f"{W}/te"
DATA = "/tmp/te_data"
BUDGET_S = 11.0 * 3600          # Kaggle GPU session limit is 12 h
t_start = time.time()
os.makedirs(T, exist_ok=True)
code = os.path.dirname(glob.glob("/kaggle/input/**/te_train.py", recursive=True)[0])
for f in glob.glob(f"{code}/te_*.py"):
    shutil.copy(f, T)
os.chdir(T)


def sh(cmd, log):
    with open(f"{W}/{log}", "a") as fh:
        return subprocess.run(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT).returncode


subprocess.run([sys.executable, "-c", "import tokenizers"]) == 0 or \
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tokenizers"])
assert sh(f"{sys.executable} te_prep.py --train-bytes 0 --select-stories 5000 --out {DATA}", "prep.log") == 0
assert sh(f"{sys.executable} te_tok.py --data {DATA} --vocab 4096", "prep.log") == 0
prep_s = time.time() - t_start
print(f"prep done in {prep_s:.0f} s", flush=True)

JOBS = {}
for line in open(glob.glob(f"{code}/te_jobs4a.txt")[0]):
    tag, args = line.rstrip("\n").split("|", 1)
    if tag in ("pk_E16K", "pk_dense_h80", "pk_zero"):
        JOBS[tag] = args
COMMON = ("--batch 512 --ema 0.999,0.9999 --log-every 100 --eval-every 1000 "
          f"--save-every 500 --device cuda --data {DATA}")


def launch(tag, gpu, steps, extra=""):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    cmd = (f"{sys.executable} te_train.py --tag {tag} --steps {steps} {COMMON} "
           f"{JOBS[tag]} {extra} --out {W}/{tag}{'_probe' if steps < 1000 else ''}.pt")
    log = open(f"{W}/{tag}{'_probe' if steps < 1000 else ''}.log", "w")
    return subprocess.Popen(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT)


def run_lanes(steps, extra=""):
    """GPU 0: the bank; GPU 1: dense partner then zero control."""
    def lane1():
        rcs = []
        for tag in ("pk_dense_h80", "pk_zero"):
            rcs.append((tag, launch(tag, 1, steps, extra).wait()))
        return rcs
    import threading
    out = {}
    th = threading.Thread(target=lambda: out.update(lane1()))
    th.start()
    out["pk_E16K"] = launch("pk_E16K", 0, steps, extra).wait()
    th.join()
    return out


def steady_ms(tag, suffix):
    txt = open(f"{W}/{tag}{suffix}.log").read()
    m = re.findall(r"steady ([\d.]+) ms/step", txt)
    return float(m[-1]) if m else None


probe = run_lanes(100, "--log-every 20 --final-eval-windows 32 --eval-windows 32")
ms = {t: steady_ms(t, "_probe") for t in JOBS}
FULL = 4000
eval_pad = 1.15                 # evals + final eval on 2,048 windows
lane0 = (ms["pk_E16K"] or 1e9) * FULL / 1000 * eval_pad
lane1 = sum((ms[t] or 1e9) for t in ("pk_dense_h80", "pk_zero")) * FULL / 1000 * eval_pad
left = BUDGET_S - (time.time() - t_start)
plan = {"prep_s": round(prep_s), "probe_exit": probe, "steady_ms": ms,
        "proj_lane0_s": round(lane0), "proj_lane1_s": round(lane1),
        "left_s": round(left), "go": max(lane0, lane1) < left}
json.dump(plan, open(f"{W}/probe.json", "w"), indent=1)
print("PROBE", json.dumps(plan), flush=True)
if plan["go"]:
    res = run_lanes(FULL)
    json.dump(res, open(f"{W}/full_exit.json", "w"))
    print("FULL", res, flush=True)
for f in glob.glob(f"{W}/*.pt.part"):
    os.remove(f)               # resume files are large; results are in the logs + .pt
print("TRIO_DONE", flush=True)
