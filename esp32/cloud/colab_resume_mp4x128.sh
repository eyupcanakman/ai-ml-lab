#!/bin/bash
# Colab VM (session esp_t4d): rebuild the tok512 shards, check md5, then finish the 4-pass x 128-expert run
# from its step-95K checkpoint (uploaded to runs/mp4x128/last.pt) to 100K and its final full validation.
cd /content/esp32
mkdir -p data/raw/shards data/tok512 runs/mp4x128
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
python train.py train --out runs/mp4x128 --fetch-layers 1,2,3,4 --hidden 433 --fetch-k 128 --compile 1 --iters 100000 >> runs/mp4x128.out 2>&1
if tail -1 runs/mp4x128.out | grep -q ^DONE; then echo ALL_DONE; else echo TRAIN_EXITED; fi >> setup.log
