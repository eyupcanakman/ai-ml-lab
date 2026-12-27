#!/bin/bash
# Goal 1 screens on a Colab T4: data prep, then 10K-step screens (first 10K steps of a 100K schedule,
# same protocol as the earlier multi-pass screens) of the routing designs that cut round trips.
cd /content/esp32
mkdir -p data/raw/shards data/tok512 runs
if [ ! -f data/tok512/data49.bin ]; then
  curl -sSL -o data/raw/all.tar.gz https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories_all_data.tar.gz && tar -xzf data/raw/all.tar.gz -C data/raw/shards && rm data/raw/all.tar.gz
  python prep.py 2 > data/prep.log 2>&1
fi
md5sum data/tok512/data00.bin data/tok512/data49.bin > data/md5.txt
if grep -q 0640cd1b255f59b8b2beb8a7db7e339e data/md5.txt && grep -q 3deb41846e7503eb76530ba3dc78835b data/md5.txt; then echo "$(date +%T) DATA_READY" >> status.log; else echo "$(date +%T) MD5_MISMATCH" >> status.log; exit 1; fi
S="--iters 100000 --max-steps-run 10000 --keep-ckpts 0 --compile 1"
run() { n=$1; shift; echo "$(date +%T) START $n" >> status.log; python train.py train --out runs/$n "$@" $S > runs/$n.out 2>&1; echo "$(date +%T) END $n exit $?" >> status.log; }
run g1_4x64_onereq  --fetch-layers 1,2,3,4 --hidden 433 --fetch-k 64 --route-from 1
run g1_4x64_early   --fetch-layers 1,2,3,4 --hidden 433 --fetch-k 64 --route-from -1
run g1_4x32_onereq  --fetch-layers 1,2,3,4 --hidden 433 --fetch-k 32 --route-from 1
run g1_2x64_early   --fetch-layers 1,3 --hidden 215 --fetch-k 64 --route-from -1
echo "$(date +%T) ALL_DONE" >> status.log
