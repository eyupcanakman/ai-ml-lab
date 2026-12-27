#!/bin/bash
# Router repair on design4m_eps3k's step-3000 checkpoint, then continue to 6000
# on the same data stream (unseen tokens), with candidate-only balance and gate scale >= 1.
cd /content/te7
OUT=/content/drive/MyDrive/te7
FW=/content/fw
say() { echo "$(date +%T) $*" >> done7.txt; }
if [ ! -f $OUT/design4m_rfix.pt.part ]; then
  python router_surgery.py $OUT/design4m_eps3k.pt.final.part $OUT/design4m_rfix.pt.part \
    /content/wx/e4_2500/count_xb.npy all > rfix_surgery.log 2>&1 || { say "rfix surgery FAILED"; exit 1; }
  say "rfix surgery done"
fi
COMMON=$(python3 -c "import re;s=open('runjobs7.py').read();print(eval(re.search(r'COMMON = (\(.*?\))\n', s, re.S).group(1), {'FW': '$FW'}))")
FLAGS=$(grep '^design4m_eps|' jobs7.txt | cut -d'|' -f2 | sed 's/--steps 1000//')
say "design4m_rfix started"
eval PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python te_train.py --tag design4m_eps $COMMON $FLAGS \
  --chain-bal-cand --chain-gs-min 1 \
  --steps 6000 --model-chunk 1 --log-every 50 --eval-every 500 \
  --out $OUT/design4m_rfix.pt > design4m_rfix.log 2>&1
rc=$?; say "design4m_rfix exit $rc"; cp *.log done7.txt $OUT/ 2>/dev/null
