#!/bin/bash
# Colab VM: Goal 2 design B screen: width 192, 10 layers, 8 heads, 1 kv head, dense 64, 9 fetch layers x 256
# experts, one trip per layer (route_from -2). 10K steps of a 100K schedule, batch 512 x 128 (same as the
# Goal 1 screens: 4x64 dense 64 route-from-1 reached 1.0108). Gradient accumulation picked from GPU memory
# (the gathered expert rows are the big activations: 65K tokens x 256 experts x 192 per layer).
cd /content/esp32
mkdir -p data/raw/shards data/tok512 runs
if [ ! -f data/tok512/data49.bin ]; then
  [ -f data/raw/shards/data49.json ] || curl -sSL -o data/raw/all.tar.gz https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories_all_data.tar.gz
  [ -f data/raw/shards/data49.json ] || { tar -xzf data/raw/all.tar.gz -C data/raw/shards && rm data/raw/all.tar.gz; }
  python prep.py 2 > data/prep.log 2>&1
fi
md5sum data/tok512/data00.bin data/tok512/data49.bin > data/md5.txt
if grep -q 0640cd1b255f59b8b2beb8a7db7e339e data/md5.txt && grep -q 3deb41846e7503eb76530ba3dc78835b data/md5.txt; then echo "$(date +%T) DATA_READY" >> setup.log; else echo "$(date +%T) MD5_MISMATCH" >> setup.log; exit 1; fi
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$MEM" -ge 75000 ]; then MICRO=4; elif [ "$MEM" -ge 38000 ]; then MICRO=8; else MICRO=32; fi
RUN=g2b_w192l10_9x256
echo "$(date +%T) START $RUN (GPU memory $MEM MiB, micro $MICRO)" >> setup.log
echo $RUN > current_run.txt
python train.py train --out runs/$RUN --dim 192 --layers 10 --heads 8 --kv 1 --hidden 64 \
  --fetch-layers 1,2,3,4,5,6,7,8,9 --fetch-k 256 --route-from -2 --compile 1 --iters 100000 \
  --max-steps-run 10000 --micro $MICRO --keep-ckpts 1 > runs/$RUN.out 2>&1
if grep -q "^stopping after 10000" runs/$RUN.out; then echo "$(date +%T) ALL_DONE"; else echo "$(date +%T) TRAIN_EXITED"; fi >> setup.log
