#!/bin/bash
# Colab VM: data prep, the 10K-step screen of 4x64 one-request dense 64, then the full 100K-step run of
# the chosen design: dense 64 unless its 10K val is more than 0.02 worse than dense 128's 0.9941.
cd /content/esp32
mkdir -p data/raw/shards data/tok512 runs
if [ ! -f data/tok512/data49.bin ]; then
  [ -f data/raw/shards/data49.json ] || curl -sSL -o data/raw/all.tar.gz https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories_all_data.tar.gz
  [ -f data/raw/shards/data49.json ] || { tar -xzf data/raw/all.tar.gz -C data/raw/shards && rm data/raw/all.tar.gz; }
  python prep.py 2 > data/prep.log 2>&1
fi
md5sum data/tok512/data00.bin data/tok512/data49.bin > data/md5.txt
if grep -q 0640cd1b255f59b8b2beb8a7db7e339e data/md5.txt && grep -q 3deb41846e7503eb76530ba3dc78835b data/md5.txt; then echo "$(date +%T) DATA_READY" >> setup.log; else echo "$(date +%T) MD5_MISMATCH" >> setup.log; exit 1; fi
A="--fetch-layers 1,2,3,4 --fetch-k 64 --route-from 1 --compile 1 --iters 100000"
if [ ! -f runs/g1f_4x64_d64.out ] || ! grep -q "^stopping after 10000" runs/g1f_4x64_d64.out; then
  echo "$(date +%T) START screen g1f_4x64_d64" >> setup.log
  python train.py train --out runs/g1f_4x64_d64 --hidden 64 $A --max-steps-run 10000 --keep-ckpts 0 > runs/g1f_4x64_d64.out 2>&1
fi
v=$(grep "^eval iter 10000" runs/g1f_4x64_d64.out | sed -E 's/.*val\(w128\) ([0-9.]+).*/\1/')
H=$(python -c "print(64 if '$v' and float('$v') <= 0.9941 + 0.02 else 128)")
RUN=g1_4x64_d${H}_full
echo "$(date +%T) SCREEN d64 10K val $v -> full run $RUN" >> setup.log
echo $RUN > current_run.txt
python train.py train --out runs/$RUN --hidden $H $A --keep-ckpts 1 >> runs/$RUN.out 2>&1
if tail -1 runs/$RUN.out | grep -q ^DONE; then echo ALL_DONE; else echo TRAIN_EXITED; fi >> setup.log
