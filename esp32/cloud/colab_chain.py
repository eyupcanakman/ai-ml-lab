# Run on the VM with `colab exec -f`: (re)starts the expert-model training in the background.
# RESUME (edit before running) = "" for a fresh start, or a checkpoint path such as
# "runs/experts65k/ckpt_030000.pt" to continue after a code fix. ALL_DONE is written only when the
# run ends with DONE, so the Mac watcher stops the session only on a real finish.
import subprocess
RESUME = ""
args = "--out runs/experts65k --fetch-layer 2 --hidden 188 --compile 1" + (f" --resume-from {RESUME}" if RESUME else "")
cmd = ("cd /content/esp32 && nohup sh -c 'while ! grep -qE \"DATA_READY|MISMATCH|rror\" setup.log; do sleep 20; done; "
       f"grep -q DATA_READY setup.log && python train.py train {args} >> runs/experts65k.out 2>&1; "
       "if tail -1 runs/experts65k.out | grep -q ^DONE; then echo ALL_DONE; else echo TRAIN_EXITED; fi >> setup.log' > chain.log 2>&1 &")
subprocess.Popen(cmd, shell=True)
print("chain started:", args)
