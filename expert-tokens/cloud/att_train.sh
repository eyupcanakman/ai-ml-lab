#!/bin/bash
# 2026-12-16: continue design4m_rfix (final, step 7,200) with attention
# experts from the same bank (4 attention + 4 MLP picks per pass), pass
# rotation, passes 12..32, attention window 64. Warm start: attention router
# copied from the MLP router, attention output scale and pass rotation at 0
# (the first step is exactly the finished model). Learning rate ramps back
# up over 200 steps, then flat, then a straight line to 0 over the last 15%
# of the continuation. N env = total step count (default 9,200).
# Then the per-pass eval, the benchmarks and the text samples.
cd /content/te7
OUT=/content/drive/MyDrive/te7
FW=/content/fw
say() { echo "$(date +%T) $*" >> done7.txt; }
N=${N:-9200}
START=7200
DF=$(python3 -c "print(round(0.15 * ($N - $START) / $N, 6))")
TE7_NTOK=3000000000 TE7_TOK_OFF=0 python3 -c "import runjobs7 as R; R.prep()" && say "data ready (tokens 0..3B)" || { say "data FAILED"; exit 1; }
[ -f $OUT/design4m_att.pt.part ] || cp $OUT/design4m_rfix.pt.final.part $OUT/design4m_att.pt.part
COMMON=$(python3 -c "import re;s=open('runjobs7.py').read();print(eval(re.search(r'COMMON = (\(.*?\))\n', s, re.S).group(1), {'FW': '$FW'}))")
FLAGS=$(grep '^design4m_eps|' jobs7.txt | cut -d'|' -f2 | sed 's/--steps 1000//; s/--bank-eps 1e-20/--bank-eps 1e-12/; s/--total-steps 190700//')
say "design4m_att started (total $N, decay frac $DF)"
eval PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python te_train.py --tag design4m_eps $COMMON $FLAGS \
  --chain-bal-cand --chain-gs-min 1 --chain-out-bias --chain-key-unit --health \
  --key-eps 1e-20 --chain-pass-offset --chain-key-spread 0.05 \
  --chain-att-experts --chain-att-window 64 --chain-pass-rot \
  --rewarm-from $START --rewarm-steps 200 --decay-frac $DF \
  --total-steps $N --steps $N --model-chunk 1 --log-every 50 --eval-every 500 \
  --out $OUT/design4m_att.pt > design4m_att.log 2>&1
rc=$?; say "design4m_att exit $rc"; cp *.log done7.txt $OUT/ 2>/dev/null
[ $rc = 0 ] || exit 1
python te_chain_eval.py --ckpt $OUT/design4m_att.pt --data $FW --out $OUT/evals_design4m_att.json --device cuda > eval_design4m_att.log 2>&1
say "design4m_att per-pass eval exit $?"; cp *.log done7.txt $OUT/ 2>/dev/null
python te_evals.py --ckpt $OUT/design4m_att.pt --tok $FW/tokenizer.json --out $OUT/bench_design4m_att.json --ema "" --device cuda > bench_design4m_att.log 2>&1
say "bench design4m_att exit $?"
python te_generate.py --ckpt $OUT/design4m_att.pt --tok $FW/tokenizer.json --tokens 120 --out $OUT/gen_design4m_att.json > gen_design4m_att.log 2>&1
say "generate design4m_att exit $?"
cp *.log done7.txt $OUT/ 2>/dev/null
say "ATT_ALL_DONE"
