"""Wave 7 screen runner on one Colab G4 (runs on the VM, detached).

1. data: first 3B training tokens of the wave-6 FineWeb-Edu set, read
   sequentially from Drive (no memory map over the Drive mount) + the
   val/select files -> /content/fw. Each run draws 2B tokens without
   replacement, so a run never repeats a window.
2. chain tests on the GPU
3. probe every job that still has to train (60 steps incl. one eval chunk):
   peak memory and step time
4. run the jobs (2 seeds each, one process per job) under a GPU memory
   budget, slowest first; after each job te_chain_eval.py runs in the
   background (fp32 weights, 2,048 windows) -> Drive.
Restart-safe: a job with its evals JSON on Drive is skipped, a job with its
final .pt only gets the eval, an unfinished job resumes from its .part.
Status lines go to done7<ID>.txt; logs are copied to Drive every 10 minutes.
Two machines: TE7_ID ("" or "b") names the status/test files and TE7_JOBS the
job list, so the runners share the Drive folder without touching each other.
"""
import json, os, re, subprocess, sys, time
import numpy as np

W7 = "/content/te7"
DRV6 = "/content/drive/MyDrive/te6/fw"
OUT = "/content/drive/MyDrive/te7"
FW = "/content/fw"
STEPS = 3815                       # 2B tokens at 512 x 1024 per step
NTOK = int(os.environ.get("TE7_NTOK", 3_000_000_000))
TOK_OFF = int(os.environ.get("TE7_TOK_OFF", 0))   # first train token to copy
BUDGET = 88e9
MAXJOBS = int(os.environ.get("TE7_MAXJOBS", 3))   # expert-heavy arms share
# memory bandwidth (review 19); 1 = one arm at a time (sharing measured no
# faster in total, and each result arrives sooner)
EVAL_MEM = 9e9
ID = os.environ.get("TE7_ID", "")
STATUS = f"done7{ID}.txt"
JOBS = os.environ.get("TE7_JOBS", "jobs7.txt")
COMMON = ("--arch chain --tokens --train-on-cpu --epoch-sampling --seed-streams seed "
          "--dense-layers 4 --dense-mlp 160 --W 1024 --batch 64 --accum 8 "
          "--sched wsd --decay-frac 0.15 --warmup 400 --wd 0.2 --ema 0.999 "
          "--bf16 --device cuda --data " + FW + " --model-chunk 1 --eval-chunk 16 "
          "--dense-bank-grad --bank16 --ema-bank")
os.chdir(W7)
os.makedirs(OUT, exist_ok=True)


def say(msg):
    with open(STATUS, "a") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def jobs():
    out = []
    for line in open(JOBS):
        if "|" in line:
            t, flags = line.strip().split("|", 1)
            out.append((t, flags))
    return out


def prep():
    if os.path.exists(f"{FW}/READY"):
        return
    os.makedirs(FW, exist_ok=True)
    for f in os.listdir(DRV6):
        if f != "tokens_train.npy" and f.endswith((".npy", ".json")):
            subprocess.run(["cp", f"{DRV6}/{f}", f"{FW}/{f}"], check=True)
    fmt = np.lib.format
    with open(f"{DRV6}/tokens_train.npy", "rb") as f:
        major, _ = fmt.read_magic(f)
        shape, _, dtype = (fmt.read_array_header_1_0(f) if major == 1
                           else fmt.read_array_header_2_0(f))
        off = f.tell()
        assert shape[0] >= TOK_OFF + NTOK, shape
        off += TOK_OFF * dtype.itemsize
        f.seek(off)
        out = fmt.open_memmap(f"{FW}/tokens_train.npy", mode="w+",
                              dtype=dtype, shape=(NTOK,))
        step = 32_000_000          # tokens per read (64 MB of uint16)
        for i in range(0, NTOK, step):
            n = min(step, NTOK - i)
            buf = f.read(n * dtype.itemsize)
            assert len(buf) == n * dtype.itemsize, (i, len(buf))
            out[i:i + n] = np.frombuffer(buf, dtype=dtype)
        f.seek(off + (NTOK - 1000) * dtype.itemsize)
        tail = np.frombuffer(f.read(1000 * dtype.itemsize), dtype=dtype)
    out.flush()
    assert np.array_equal(out[-1000:], tail)
    del out
    open(f"{FW}/READY", "w").write("ok")


def cmd(tag, flags, extra):
    return (f"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python te_train.py "
            f"--tag {tag} {COMMON} {flags} {extra}")


# the main comparison runs first (my decision, 2026-12-11): the pointer arm and
# its single-pass / dense partners, then the other arms slowest first
# 2026-12-12 (my decision): the no-pointers arm next, so "do pointers help?" is
# answered before the other chain arms
CORE = ("chain_noptr", "chain_ptr", "single16", "loopdense191_lr03", "loopdense191_lr015", "loopdense191_lr015_full",
        "dense191", "dense97", "dense60", "dense321")
PROBES = f"{OUT}/probes7.json"     # probe results kept across restarts
LOOPED = ("chain_ptr", "chain_noptr", "loopdense191_lr03",
          "loopdense191_lr015", "loopdense191_lr015_full", "chain_norepeat",
          "chain_repeat1", "chain_dyn", "chain_relu4")    # share pass draws


def probe(tag, flags, mc):
    """30 steps (timed from step 10) incl. one eval chunk. mc = models per
    forward: 1 = the two seeds one after the other, 0 = both in one forward
    (half the kernel launches, twice the activation memory)."""
    log = f"probe_{tag}_mc{mc}.log"
    ex = (f"--model-chunk {mc} --steps 30 --time-from 10 --log-every 10 "
          f"--eval-every 0 --eval-windows 4 --final-eval-windows 16 "
          f"--save-every 100000 --out /content/probe/{tag}.pt")
    os.makedirs("/content/probe", exist_ok=True)
    r = subprocess.run(cmd(tag, flags, ex) + f" > {log} 2>&1", shell=True)
    subprocess.run("rm -rf /content/probe", shell=True)
    txt = open(log).read()
    ms = re.findall(r"steady ([\d.]+) ms/step", txt)
    pk = re.findall(r"peak memory ([\d.]+) GB", txt)
    if r.returncode or not pk:
        # an out-of-memory probe of model-chunk 0 is expected sometimes; the
        # wording avoids the tick's stop words
        say(f"probe {tag} model-chunk {mc}: no result (rc {r.returncode})")
        return None
    say(f"probe {tag} model-chunk {mc}: {ms[-1] if ms else '?'} ms/step, "
        f"peak {pk[-1]} GB")
    # allocator caching + a CUDA context per process
    return float(pk[-1]) * 1.3e9 + 1.5e9, float(ms[-1]) if ms else 0.0


def start_eval(tag):
    say(f"{tag} eval started")
    return subprocess.Popen(
        f"python te_chain_eval.py --ckpt {OUT}/{tag}.pt --data {FW} "
        f"--out {OUT}/evals_{tag}.json --device cuda > eval_{tag}.log 2>&1",
        shell=True)



def gpu_used():
    """memory in use on the GPU right now, all processes (bytes)"""
    r = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,"
                       "nounits", shell=True, capture_output=True, text=True)
    try:
        return float(r.stdout.split()[0]) * 2 ** 20
    except (IndexError, ValueError):
        return 0.0


def live_trainers():
    """tag -> pid of te_train processes already running (probes excluded)"""
    out = {}
    r = subprocess.run("ps -eo pid=,args=", shell=True, capture_output=True,
                       text=True)
    for line in r.stdout.splitlines():
        pid, _, args = line.strip().partition(" ")
        if (args.startswith(("python te_train.py", "python3 te_train.py"))
                and "/content/probe/" not in args):
            m = re.search(r"--tag (\S+)", args)
            if m:
                out[m.group(1)] = int(pid)
    return out


class Adopted:
    """a training process started by an earlier runner instance: done when
    its pid is gone; success = its final .pt exists"""
    def __init__(self, tag, pid):
        self.tag, self.pid, self.returncode = tag, pid, None

    def poll(self):
        if self.returncode is None and not os.path.exists(f"/proc/{self.pid}"):
            self.returncode = 0 if os.path.exists(f"{OUT}/{self.tag}.pt") else 1
        return self.returncode


def ckey(flags, tag):
    """probe-cache key: full-gradient arms are cached apart from window 8"""
    return tag + ("@w0" if "--chain-window 0" in flags else "")


def main():
    say("start")
    try:
        prep()
    except Exception as e:
        say(f"PREP_FAILED {e!r}")
        sys.exit(1)
    say("data ready")
    r = subprocess.run("python -c \"import test_te as t; [getattr(t, n)() for n in "
                       "dir(t) if n.startswith('test_chain')]; print('CHAIN TESTS OK')\" "
                       f"> tests7{ID}.log 2>&1", shell=True)
    say(f"tests exit {r.returncode}")
    if r.returncode:
        sys.exit(1)
    live = live_trainers()
    train, evals_only, running = [], [], {}
    for tag, flags in jobs():
        if os.path.exists(f"manual_{tag}.sh"):
            say(f"{tag}: started by hand, its own script trains and evaluates it")
        elif os.path.exists(f"{OUT}/evals_{tag}.json"):
            say(f"{tag} already done")
        elif tag in live:
            running[tag] = (Adopted(tag, live[tag]), 0.0, 0.0)
            say(f"{tag}: already training (pid {live[tag]}), adopted")
        elif os.path.exists(f"{OUT}/{tag}.pt"):
            evals_only.append(tag)
        else:
            train.append((tag, flags))
    cache = json.load(open(PROBES)) if os.path.exists(PROBES) else {}
    loop_mc = next((v[2] for t, v in cache.items() if t in LOOPED), 1)
    peaks, speed, chunk, unprobed, skipped = {}, {}, {}, set(), set()
    ovr = (json.load(open("speed_overrides.json"))
           if os.path.exists("speed_overrides.json") else {})

    def full_scale():
        """full-gradient / window-8 ratio (memory, time) from the pointer
        arm's two probes; a guess until the full-gradient probe has run"""
        if "chain_ptr@w0" in cache and "chain_ptr" in cache:
            a, b = cache["chain_ptr@w0"], cache["chain_ptr"]
            return a[0] / b[0], a[1] / b[1]
        return 2.5, 1.5

    def place(tag, flags):
        k = ckey(flags, tag)
        if k in cache:
            peaks[tag], speed[tag], chunk[tag] = cache[k]
            unprobed.discard(tag)
        elif k != tag and tag in cache and (tag != "chain_ptr"
                                            or "chain_ptr@w0" in cache):
            # window-8 probe scaled by the pointer arm's measured ratio
            rp, rm = full_scale()
            peaks[tag] = cache[tag][0] * rp
            speed[tag] = cache[tag][1] * rm
            chunk[tag] = cache[tag][2]
        elif k != tag and tag in cache:
            rp, rm = full_scale()          # the pointer arm itself: provisional
            peaks[tag], speed[tag] = cache[tag][0] * rp, cache[tag][1] * rm
            chunk[tag] = cache[tag][2]
            unprobed.add(tag)
        else:
            peaks[tag], speed[tag], chunk[tag] = 30e9, 1e4, (
                loop_mc if tag in LOOPED else 1)
            unprobed.add(tag)
        # the plain head (speed override) holds the whole logit table:
        # measured 18.1 GB in use for dense191 against its 4.5 GB probe
        if 0 in ovr.get(tag, []) and "--head-chunk" in ovr.get(tag, []):
            peaks[tag] += 14e9

    for tag, flags in train:
        place(tag, flags)
        say(f"{tag}: {'to probe when it is next' if tag in unprobed else 'from probes'}"
            f", memory {peaks[tag] / 1e9:.1f} GB, model-chunk {chunk[tag]}")
    for tag, flags in train:          # where the time goes (3 profiled steps)
        if tag in ("chain_ptr", "single84", "dense191") and not (
                os.path.exists(f"profile_{tag}.log")
                or os.path.exists(f"{OUT}/profile_{tag}.log")):
            subprocess.run(cmd(tag, flags, f"--model-chunk {chunk[tag]} --steps 8 "
                               f"--profile-at 4 --time-from 0 --eval-every 0 "
                               f"--final-eval-windows 4 --save-every 100000 "
                               f"--out /content/probe/{tag}.pt")
                           + f" > profile_{tag}.log 2>&1", shell=True)
            subprocess.run("rm -rf /content/probe", shell=True)
            say(f"profile {tag} saved")
    queue = sorted(train, key=lambda j: (j[0] not in CORE, -speed[j[0]]))
    evals = {}
    for tag in evals_only:
        evals[tag] = (start_eval(tag), time.time())
    last_copy = 0.0
    while queue or running or evals:
        for tag, (proc, _, _) in list(running.items()):
            if proc.poll() is not None:
                del running[tag]
                say(f"{tag} exit {proc.returncode}")
                if proc.returncode == 0:
                    evals[tag] = (start_eval(tag), time.time())
        for tag, (proc, _) in list(evals.items()):
            if proc.poll() is not None:
                del evals[tag]
                say(f"{tag} eval exit {proc.returncode}")
        while queue and len(running) < MAXJOBS:
            tag, flags = queue[0]
            now, g = time.time(), gpu_used()
            # what the GPU holds now (every process, incl. hand-started ones)
            # + the full estimate for anything started in the last 10 minutes
            used = g + sum(pk for _, pk, t0 in running.values() if now - t0 < 600) \
                + EVAL_MEM * sum(1 for _, t0 in evals.values() if now - t0 < 600)
            if used + peaks[tag] > BUDGET and (running or g > 5e9):
                break
            if tag in unprobed:
                pr = probe(tag, flags, chunk[tag])
                if pr is None:
                    say(f"PROBES_FAILED {tag}: skipped")
                    queue.pop(0)
                    unprobed.discard(tag)
                    continue
                cache[ckey(flags, tag)] = [pr[0], pr[1], chunk[tag]]
                json.dump(cache, open(PROBES, "w"), indent=1)
                for t, f in queue:
                    place(t, f)
                say(f"{tag} probed: memory {peaks[tag] / 1e9:.1f} GB; "
                    + ", ".join(f"{t} {peaks[t] / 1e9:.1f}" for t, _ in queue[1:]))
                continue                  # re-check the fit with the measurement
            queue.pop(0)
            st = "" if "--steps" in flags else f"--steps {STEPS} "
            ex = (f"--model-chunk {chunk[tag]} {st}--log-every 50 "
                  f"--eval-every 500 "
                  + ("" if "--save-every" in flags else "--save-every 500 ")
                  + f"--out {OUT}/{tag}.pt")
            proc = subprocess.Popen(cmd(tag, flags, ex) + f" > {tag}.log 2>&1",
                                    shell=True)
            running[tag] = (proc, peaks[tag], time.time())
            say(f"{tag} started (GPU {g / 1e9:.1f} GB in use + {peaks[tag] / 1e9:.1f})")
            time.sleep(60)
        if time.time() - last_copy > 600:
            subprocess.run(f"cp *.log {STATUS} {OUT}/ 2>/dev/null", shell=True)
            last_copy = time.time()
        time.sleep(30)
    subprocess.run(f"cp *.log {STATUS} {OUT}/ 2>/dev/null", shell=True)
    say("ALLDONE7")


if __name__ == "__main__":
    main()
