#!/bin/bash
# Decay branch for design4m (run on the VM from /content/te7, detached):
# design4m.pt.final.part (step 5722, flat lr) -> design4m_decay, WSD with
# --total-steps 6732 (decay over the last 1010 steps = 15%), then evals.
cd /content/te7
OUT=/content/drive/MyDrive/te7
FW=/content/fw
say() { echo "$(date +%T) $*" >> done7.txt; }
[ -f $OUT/design4m.pt.final.part ] || { say "decay4m: no design4m final.part FAILED"; exit 1; }
[ -f $OUT/design4m_decay.pt.part ] || cp $OUT/design4m.pt.final.part $OUT/design4m_decay.pt.part
COMMON=$(python3 -c "import re;s=open('runjobs7.py').read();print(eval(re.search(r'COMMON = (\(.*?\))\n', s, re.S).group(1), {'FW': '$FW'}))")
FLAGS=$(grep '^design4m|' jobs7.txt | cut -d'|' -f2 | sed 's/--steps 5722//; s/--total-steps 190700//')
say "design4m_decay started"
eval PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python te_train.py --tag design4m_decay $COMMON $FLAGS \
  --total-steps 6732 --steps 6732 --model-chunk 1 --log-every 50 --eval-every 500 \
  --out $OUT/design4m_decay.pt > design4m_decay.log 2>&1
rc=$?; say "design4m_decay exit $rc"; cp *.log done7.txt $OUT/ 2>/dev/null
[ $rc = 0 ] || exit 1
python te_chain_eval.py --ckpt $OUT/design4m_decay.pt --data $FW --out $OUT/evals_design4m_decay.json --device cuda > eval_design4m_decay.log 2>&1
say "design4m_decay eval exit $?"
for t in design4m_decay design_512k; do
  python te_evals.py --ckpt $OUT/$t.pt --tok $FW/tokenizer.json --out $OUT/bench_$t.json --ema "" --device cuda > bench_$t.log 2>&1
  say "bench $t exit $?"
done
cp *.log done7.txt $OUT/ 2>/dev/null
say "DECAY4M_ALL_DONE"
