#!/bin/bash
# Colab VM: rebuild the tok512 shards (anonymous HF download), check md5 against the Mac copies,
# then resume the network expert model from the Kaggle checkpoint (uploaded to runs/experts65k/last.pt).
set -eu
cd /content/esp32
mkdir -p data/raw/shards data/tok512 runs/experts65k
if [ ! -f data/tok512/data49.bin ]; then
  [ -f data/raw/shards/data49.json ] || curl -sSL -o data/raw/all.tar.gz https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories_all_data.tar.gz
  [ -f data/raw/shards/data49.json ] || { tar -xzf data/raw/all.tar.gz -C data/raw/shards && rm data/raw/all.tar.gz; }
  python prep.py 2 > data/prep.log 2>&1
fi
md5sum data/tok512/data00.bin data/tok512/data49.bin > data/md5.txt
grep -q 0640cd1b255f59b8b2beb8a7db7e339e data/md5.txt && grep -q 3deb41846e7503eb76530ba3dc78835b data/md5.txt || { echo "MD5 MISMATCH" ; exit 1; }
echo "data ready"
python train.py train --out runs/experts65k --fetch-layer 2 --hidden 188 --compile 1 > runs/experts65k.out 2>&1
echo ALL_DONE
