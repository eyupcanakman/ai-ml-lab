#!/bin/bash
# 2026-12-15: resume design4m_rfix from step 4,000 to 7,500 (flat to 6,375,
# linear decay to 0 over 6,375-7,500), extra flags from the key measurement
# passed as arguments (e.g. --key-eps 1e-20 --chain-pass-offset), then the
# per-pass eval and the benchmarks.
cd /content/te7
OUT=/content/drive/MyDrive/te7
FW=/content/fw
say() { echo "$(date +%T) $*" >> done7.txt; }
EXTRA="$*"
N=${N:-7500}
COMMON=$(python3 -c "import re;s=open('runjobs7.py').read();print(eval(re.search(r'COMMON = (\(.*?\))\n', s, re.S).group(1), {'FW': '$FW'}))")
FLAGS=$(grep '^design4m_eps|' jobs7.txt | cut -d'|' -f2 | sed 's/--steps 1000//; s/--bank-eps 1e-20/--bank-eps 1e-12/; s/--total-steps 190700//')
say "design4m_rfix4 started (total $N, extra: $EXTRA)"
eval PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python te_train.py --tag design4m_eps $COMMON $FLAGS \
  --chain-bal-cand --chain-gs-min 1 --chain-out-bias --chain-key-unit --health $EXTRA \
  --total-steps $N --steps $N --model-chunk 1 --log-every 50 --eval-every 500 \
  --out $OUT/design4m_rfix.pt > design4m_rfix4.log 2>&1
rc=$?; say "design4m_rfix4 exit $rc"; cp *.log done7.txt $OUT/ 2>/dev/null
[ $rc = 0 ] || exit 1
python te_chain_eval.py --ckpt $OUT/design4m_rfix.pt --data $FW --out $OUT/evals_design4m_rfix.json --device cuda > eval_design4m_rfix.log 2>&1
say "design4m_rfix per-pass eval exit $?"; cp *.log done7.txt $OUT/ 2>/dev/null
python te_evals.py --ckpt $OUT/design4m_rfix.pt --tok $FW/tokenizer.json --out $OUT/bench_design4m_rfix.json --ema "" --device cuda > bench_design4m_rfix.log 2>&1
say "bench design4m_rfix exit $?"
cp *.log done7.txt $OUT/ 2>/dev/null
say "RFIX_ALL_DONE"
