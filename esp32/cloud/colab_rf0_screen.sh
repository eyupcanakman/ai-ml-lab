#!/bin/bash
# Colab VM: 10K-step screen of 4x64 dense 64 with every fetch layer routed from the state entering block 0
# (the token embedding), so the requests leave at the start of each token. Compare: same design routed from
# block 1, 10K val 1.0108.
cd /content/esp32
mkdir -p data/raw/shards data/tok512 runs
if [ ! -f data/tok512/data49.bin ]; then
  [ -f data/raw/shards/data49.json ] || curl -sSL -o data/raw/all.tar.gz https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories_all_data.tar.gz
  [ -f data/raw/shards/data49.json ] || { tar -xzf data/raw/all.tar.gz -C data/raw/shards && rm data/raw/all.tar.gz; }
  python prep.py 2 > data/prep.log 2>&1
fi
md5sum data/tok512/data00.bin data/tok512/data49.bin > data/md5.txt
if grep -q 0640cd1b255f59b8b2beb8a7db7e339e data/md5.txt && grep -q 3deb41846e7503eb76530ba3dc78835b data/md5.txt; then echo "$(date +%T) DATA_READY" >> status.log; else echo "$(date +%T) MD5_MISMATCH" >> status.log; exit 1; fi
echo "$(date +%T) START g1f_4x64_d64_rf0" >> status.log
python train.py train --out runs/g1f_4x64_d64_rf0 --fetch-layers 1,2,3,4 --hidden 64 --fetch-k 64 --route-from 0 --compile 1 --iters 100000 --max-steps-run 10000 --keep-ckpts 0 > runs/g1f_4x64_d64_rf0.out 2>&1
echo "$(date +%T) END g1f_4x64_d64_rf0 exit $?" >> status.log
echo "$(date +%T) ALL_DONE" >> status.log
