#!/bin/bash
# Colab VM: full 100K-step training of the Goal 1 winner (4 fetch layers x 64 experts, all four routed
# from the state entering block 1 = one request per token), so the board can generate real text with it.
# Same data check as the screens; checkpoints every 5K steps (ckpt_*.pt), resumes from last.pt if rerun.
cd /content/esp32
RUN=g1_4x64_onereq_full
mkdir -p data/raw/shards data/tok512 runs
echo $RUN > current_run.txt
if [ ! -f data/tok512/data49.bin ]; then
  [ -f data/raw/shards/data49.json ] || curl -sSL -o data/raw/all.tar.gz https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories_all_data.tar.gz
  [ -f data/raw/shards/data49.json ] || { tar -xzf data/raw/all.tar.gz -C data/raw/shards && rm data/raw/all.tar.gz; }
  python prep.py 2 > data/prep.log 2>&1
fi
md5sum data/tok512/data00.bin data/tok512/data49.bin > data/md5.txt
if grep -q 0640cd1b255f59b8b2beb8a7db7e339e data/md5.txt && grep -q 3deb41846e7503eb76530ba3dc78835b data/md5.txt; then
  echo DATA_READY >> setup.log
else
  echo MD5_MISMATCH >> setup.log; exit 1
fi
python train.py train --out runs/$RUN --fetch-layers 1,2,3,4 --hidden 433 --fetch-k 64 --route-from 1 --compile 1 --iters 100000 --keep-ckpts 1 >> runs/$RUN.out 2>&1
if tail -1 runs/$RUN.out | grep -q ^DONE; then echo ALL_DONE; else echo TRAIN_EXITED; fi >> setup.log
