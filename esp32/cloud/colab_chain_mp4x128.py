# Run on the VM with `colab exec -f`: continues the 4-pass x 128-expert model (mp4x128, multi-pass screen
# winner, val 0.9914 at 10K) from runs/mp4x128/last.pt (its Kaggle 10K state) to 100K steps.
# ALL_DONE is written only when the run ends with DONE.
import subprocess
open("/content/esp32/current_run.txt", "w").write("mp4x128\n")
subprocess.run("cd /content/esp32 && sed -i '/ALL_DONE\\|TRAIN_EXITED/d' setup.log", shell=True)
args = "--out runs/mp4x128 --fetch-layers 1,2,3,4 --hidden 433 --fetch-k 128 --compile 1 --iters 100000"
cmd = ("cd /content/esp32 && nohup sh -c 'while ! grep -qE \"DATA_READY|MISMATCH|rror\" setup.log; do sleep 20; done; "
       f"grep -q DATA_READY setup.log && python train.py train {args} >> runs/mp4x128.out 2>&1; "
       "if tail -1 runs/mp4x128.out | grep -q ^DONE; then echo ALL_DONE; else echo TRAIN_EXITED; fi >> setup.log' > chain.log 2>&1 &")
subprocess.Popen(cmd, shell=True)
print("chain started:", args)
