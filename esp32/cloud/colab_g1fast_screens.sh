#!/bin/bash
# Goal 1 speed designs on a Colab T4: one-request routing (from block 1) with a small dense FFN, so the
# chip time fits the stories260K bar (35.4 ms measured; dense hidden unit 16.4 us, fetch layer ~2.95 ms).
# 10K-step screens of a 100K schedule, same protocol as the earlier screens (4x64 one-request 433: 0.9893).
cd /content/esp32
mkdir -p runs
md5sum data/tok512/data00.bin data/tok512/data49.bin > data/md5.txt
if grep -q 0640cd1b255f59b8b2beb8a7db7e339e data/md5.txt && grep -q 3deb41846e7503eb76530ba3dc78835b data/md5.txt; then echo "$(date +%T) DATA_READY" >> status.log; else echo "$(date +%T) MD5_MISMATCH" >> status.log; exit 1; fi
S="--iters 100000 --max-steps-run 10000 --keep-ckpts 0 --compile 1"
run() { n=$1; shift; echo "$(date +%T) START $n" >> status.log; python train.py train --out runs/$n "$@" $S > runs/$n.out 2>&1; echo "$(date +%T) END $n exit $?" >> status.log; }
run g1f_4x64_d128 --fetch-layers 1,2,3,4 --hidden 128 --fetch-k 64 --route-from 1
run g1f_3x64_d128 --fetch-layers 1,2,3 --hidden 128 --fetch-k 64 --route-from 1
run g1f_4x64_d64  --fetch-layers 1,2,3,4 --hidden 64 --fetch-k 64 --route-from 1
echo "$(date +%T) ALL_DONE" >> status.log
