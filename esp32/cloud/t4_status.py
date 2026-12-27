import os, subprocess
for f in ["setup.log", "runs/dense260k.out", "runs/dense520k.out"]:
    p = "/content/esp32/" + f
    if os.path.exists(p):
        print("==", f, subprocess.run(["tail", "-n", "2", p], capture_output=True, text=True).stdout.strip())
print("procs", subprocess.run("pgrep -fc 'train.py|prep.py|curl'", shell=True, capture_output=True, text=True).stdout.strip())
