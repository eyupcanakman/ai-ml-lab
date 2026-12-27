#!/bin/bash
# 2026-12-22: does the attention-expert continuation fit an A100 (40 or 80 GB)?
# MB/ACC/DBG env choose the batch split and the bank gradient buffer.
# Same model and flags as att_train.sh, but 16 windows x 32 micro-batches
# (same 512 windows per step) and no bank-sized gradient buffer
# (--dense-bank-grad off: picked rows merged by sorting, same sums).
# Runs 12 steps from a LOCAL copy of the step-7,200 checkpoint (the real
# design4m_att.pt.part on Drive is never written), then prints peak memory
# and steady ms/step. Data staging is the same as the real run, so a later
# real run on this machine reuses it.
cd /content/te7
OUT=/content/drive/MyDrive/te7
FW=/content/fw
T=/content/fit
mkdir -p $T
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2
TE7_NTOK=3000000000 TE7_TOK_OFF=0 python3 -c "import runjobs7 as R; R.prep()" && echo "data ready" || { echo "data FAILED"; exit 1; }
SRC=$OUT/design4m_rfix.pt.final.part
[ -f $T/fit.pt.part ] || cp $SRC $T/fit.pt.part
MB=${MB:-16}; ACC=${ACC:-32}; DBG=${DBG:-0}   # windows per piece, pieces, bank grad buffer
echo "test: $MB windows x $ACC pieces, gradient buffer $DBG"
COMMON=$(python3 -c "import re;s=open('runjobs7.py').read();print(eval(re.search(r'COMMON = (\(.*?\))\n', s, re.S).group(1), {'FW': '$FW'}))")
[ "$DBG" = 1 ] || COMMON=$(echo "$COMMON" | sed 's/--dense-bank-grad//')
FLAGS=$(grep '^design4m_eps|' jobs7.txt | cut -d'|' -f2 | sed 's/--steps 1000//; s/--bank-eps 1e-20/--bank-eps 1e-12/; s/--total-steps 190700//')
N=9200
DF=$(python3 -c "print(round(0.15 * ($N - 7200) / $N, 6))")
eval PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python te_train.py --tag design4m_eps $COMMON $FLAGS \
  --chain-bal-cand --chain-gs-min 1 --chain-out-bias --chain-key-unit \
  --key-eps 1e-20 --chain-pass-offset --chain-key-spread 0.05 \
  --chain-att-experts --chain-att-window 64 --chain-pass-rot \
  --rewarm-from 7200 --rewarm-steps 200 --decay-frac $DF \
  --batch $MB --accum $ACC \
  --total-steps $N --steps 7212 --time-from 7203 --model-chunk 1 --log-every 1 \
  --eval-every 0 --final-eval-windows 16 --save-every 100000 \
  --out $T/fit.pt > $T/fit.log 2>&1
echo "exit $?"
grep -E "resumed|steady|peak memory|out of memory|Error|step 72(0[0-9]|1[0-2]) " $T/fit.log | tail -25
