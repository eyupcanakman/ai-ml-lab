"""Runs on the Colab VM (via `colab exec -f`). Prints a progress summary of the expert-model run,
ALERT lines for anything that looks wrong, and CKPT lines (name size) for the Mac watcher to pull."""
import glob
import os
import re
import subprocess
import time

R = os.environ.get("ESP_ROOT", "/content/esp32")
_cur = f"{R}/current_run.txt"
RUN = os.environ.get("ESP_RUN", f"{R}/runs/" + (open(_cur).read().strip() if os.path.exists(_cur) else "experts65k"))
TOTAL = 100000
TOK_PER_STEP = 65536


def tail(path, n):
    try:
        return open(path).read().splitlines()[-n:]
    except FileNotFoundError:
        return []


setup = tail(f"{R}/setup.log", 3)
log = tail(f"{RUN}/log.txt", 100000)
alerts = []
iters = [l for l in log if l.startswith("iter ")]
evals = [l for l in log if l.startswith("eval iter") or l.startswith("final")]

print("setup:", " | ".join(setup))
if iters:
    last = iters[-1].split()
    step, tps = int(last[1]), float(last[6].replace(",", ""))
    losses = [float(l.split()[3]) for l in iters]
    recent = [x for x in losses[-5:]]
    m = re.search(r"scale (\S+)", iters[-1])
    eta_h = (TOTAL - step) * TOK_PER_STEP / tps / 3600 if tps else float("nan")
    age = time.time() - os.path.getmtime(f"{RUN}/log.txt")
    print(f"step {step:,}/{TOTAL:,} ({step / TOTAL:.1%})  loss(last 5 logs) {sum(recent) / len(recent):.4f}  "
          f"{tps:,.0f} tok/s  scale {m.group(1) if m else '-'}  remaining {eta_h:.2f} h  last log {age:.0f}s ago")
    if any(x != x for x in recent):
        alerts.append("loss is NaN")
    # rise check: mean of the last 5 logs vs the best 5-log mean so far (after warmup)
    if len(losses) > 30:
        best5 = min(sum(losses[i:i + 5]) / 5 for i in range(10, len(losses) - 4))
        if sum(recent) / 5 > best5 + 0.08:
            alerts.append(f"train loss rising: last-5 mean {sum(recent) / 5:.4f} vs best {best5:.4f}")
    if m and float(m.group(1)) < 1.0:
        alerts.append(f"fp16 scale collapsed to {m.group(1)}")
    if age > 900 and not any("DONE" in l or "DIVERGED" in l for l in log[-3:]):
        alerts.append(f"no log line for {age / 60:.0f} min (stalled or dead)")
for l in log:
    if l.startswith("DIVERGED"):
        alerts.append(l)

best, best_eff = 9e9, 0
print("evals:")
for l in evals:
    v = float(re.search(r"val\(w\d+\) (\S+)", l).group(1))
    e = re.search(r"effective ([\d,]+)", l)
    eff = int(e.group(1).replace(",", "")) if e else 0
    print("  " + re.sub(r"^eval iter (\d+) val\(w128\) (\S+) \(\d+ windows\) best \S+ experts used (\S+) effective ([\d,]+) \| health ",
                        r"\1: \2  used \3 eff \4  ", l))
    if l.startswith("eval"):
        if v > best + 0.03:
            alerts.append(f"val got worse: {v:.4f} vs best {best:.4f}")
        if best_eff and eff < 0.5 * best_eff:
            alerts.append(f"expert usage dropped: effective {eff:,} vs {best_eff:,}")
        best, best_eff = min(best, v), max(best_eff, eff)
    q = re.search(r"qrms (\S+)", l)
    g = re.search(r"gate_max (\S+)", l)
    if g and float(g.group(1)) > 0.5:
        alerts.append(f"gates collapsing to one expert: gate_max {g.group(1)}")
    fn = re.search(r"fetch_norm_rms (\S+)", l)
    if fn and float(fn.group(1)) > 15:  # 8.28 at 40K was measured safe: fp16 headroom x176
        alerts.append(f"fetch-layer input norm weight large: rms {fn.group(1)} (was 8.28 at 40K with fp16 headroom x176)")
    k = re.search(r"key_norm_max/med (\S+)", l)
    if k and float(k.group(1)) > 4:
        alerts.append(f"subkey norms diverging: max/median {k.group(1)}")

for a in alerts[-6:]:
    print("ALERT", a)
for f in sorted(glob.glob(f"{RUN}/ckpt_*.pt")) + [f"{RUN}/best.pt"]:
    if os.path.exists(f) and time.time() - os.path.getmtime(f) > 60:  # skip files still being written
        print("CKPT", os.path.basename(f), os.path.getsize(f), int(os.path.getmtime(f)))
procs = subprocess.run("pgrep -fc '[t]rain.py train'", shell=True, capture_output=True, text=True).stdout.strip()
flag = "| ALL_DONE" if any("ALL_DONE" in l for l in setup) else "| TRAIN_EXITED" if any("TRAIN_EXITED" in l for l in setup) else ""
print("train processes:", procs, flag)
if flag == "| TRAIN_EXITED":
    print("ALERT training process exited without DONE (diverged or crashed); session kept for a fix")
