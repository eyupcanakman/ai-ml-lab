# Wave 6 on G4: 4M tiny experts (design B) vs dense MLP 224, FineWeb-Edu 20B tokens.
# prep -> 70-step probe of both together -> both full runs (together if the
# probe fit, else one after the other). Resume files live on Drive.
cd /content/te6
DRV=/content/drive/MyDrive/te6; mkdir -p $DRV
COMMON="--arch pk --tokens --train-on-cpu --epoch-sampling --seed-streams seed --dense-layers 4 --dense-mlp 160 --pk-layers 3 --W 1024 --batch 128 --accum 4 --sched wsd --decay-frac 0.15 --warmup 1000 --wd 0.2 --ema 0.999 --log-every 100 --bf16 --device cuda --data /content/fw --model-chunk 1"
if [ ! -f /content/fw/tokens_meta.json ] || ! grep -q '"stop"' /content/fw/tokens_meta.json; then
  python te_fw.py --out /content/fw --tokens 20000000000 --vocab 16384 --tokenizer $DRV/tokenizer.json > prep6.log 2>&1 || { echo "PREP_FAILED" >> done6.txt; exit 1; }
fi
cp /content/fw/tokens_meta.json $DRV/ 2>/dev/null
line() { grep "^$1|" jobs6.txt | cut -d'|' -f2-; }
run() {  # tag steps out extra
  eval "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python te_train.py --tag $1 --steps $2 $COMMON $(line $1) $4 --out $3" > $1$5.log 2>&1
  echo "$1$5 exit $?" >> done6.txt
}
if [ ! -f probe_ok ] && [ ! -f probe_seq ]; then
  run pk4m 70 /content/te6/probe_pk4m.pt "--eval-every 0 --save-every 100000 --final-eval-windows 16" _probe &
  sleep 20
  run dense224 70 /content/te6/probe_dense.pt "--eval-every 0 --save-every 100000 --final-eval-windows 16" _probe &
  wait
  if grep -q "pk4m_probe exit 0" done6.txt && grep -q "dense224_probe exit 0" done6.txt; then touch probe_ok; else touch probe_seq; fi
  rm -f /content/te6/probe_*.pt*
fi
FULL="--eval-every 1000 --save-every 2000"
if [ -f probe_ok ]; then
  run pk4m 38147 $DRV/pk4m.pt "$FULL" "" &
  sleep 60
  run dense224 38147 $DRV/dense224.pt "$FULL" "" &
  wait
else
  run pk4m 38147 $DRV/pk4m.pt "$FULL" ""
  run dense224 38147 $DRV/dense224.pt "$FULL" ""
fi
echo ALLDONE6 >> done6.txt
