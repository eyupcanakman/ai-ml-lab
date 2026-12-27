#!/bin/bash
# Colab VM: the T4 running g1_4x64_d64_full died at step ~83K (2026-12-26 23:00). Same data prep and checks as
# colab_g1final.sh, then the same run resumed from its 80K checkpoint (model, AdamW moments, scaler, best val),
# then the queued route-from-0 screen (colab_rf0_screen.sh).
cd /content/esp32
mkdir -p data/raw/shards data/tok512 runs
if [ ! -f data/tok512/data49.bin ]; then
  [ -f data/raw/shards/data49.json ] || curl -sSL -o data/raw/all.tar.gz https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories_all_data.tar.gz
  [ -f data/raw/shards/data49.json ] || { tar -xzf data/raw/all.tar.gz -C data/raw/shards && rm data/raw/all.tar.gz; }
  python prep.py 2 > data/prep.log 2>&1
fi
md5sum data/tok512/data00.bin data/tok512/data49.bin > data/md5.txt
if grep -q 0640cd1b255f59b8b2beb8a7db7e339e data/md5.txt && grep -q 3deb41846e7503eb76530ba3dc78835b data/md5.txt; then echo "$(date +%T) DATA_READY" >> setup.log; else echo "$(date +%T) MD5_MISMATCH" >> setup.log; exit 1; fi
RUN=g1_4x64_d64_full
echo "$(date +%T) SCREEN d64 10K val 1.0108 -> full run $RUN (resumed from 80K after the first VM died)" >> setup.log
echo $RUN > current_run.txt
A="--fetch-layers 1,2,3,4 --fetch-k 64 --route-from 1 --compile 1 --iters 100000"
python train.py train --out runs/$RUN --hidden 64 $A --keep-ckpts 1 --resume-from runs/resume/ckpt_080000.pt >> runs/$RUN.out 2>&1
if tail -1 runs/$RUN.out | grep -q ^DONE; then echo "$(date +%T) ALL_DONE"; else echo "$(date +%T) TRAIN_EXITED"; fi >> setup.log
bash colab_rf0_screen.sh
