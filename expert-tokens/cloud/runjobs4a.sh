# Wave 4a on G4: tiny remote experts (product keys) vs dense of the same inference size.
cd /content/te
one() {
  tag=${1%%|*}; args=${1#*|}
  eval "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python te_train.py --tag $tag --steps 4000 --batch 512 --bf16 --ema 0.999,0.9999 --log-every 100 --eval-every 1000 --save-every 500 --device cuda --data /content/te/data_full $args --out /content/te/$tag.pt" > /content/te/$tag.log 2>&1
  echo "$tag exit $?" >> /content/te/wave4a_done.txt
}
export -f one
tr '\n' '\0' < /content/te/jobs4a.txt | xargs -0 -P 4 -I{} bash -c 'one "$@"' _ {}
echo ALLJOBSDONE >> /content/te/wave4a_done.txt
# Phase 2 (wave 4b): the large banks and their dense partners, 2 at a time,
# one EMA copy, resume checkpoints every 2,000 steps (the 1M bank's is ~32 GB).
two() {
  tag=${1%%|*}; args=${1#*|}
  eval "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python te_train.py --tag $tag --steps 4000 --batch 512 --ema 0.999 --log-every 100 --eval-every 1000 --save-every 2000 --bf16 --device cuda --data /content/te/data_full $args --out /content/te/$tag.pt" > /content/te/$tag.log 2>&1
  echo "$tag exit $?" >> /content/te/wave4a_done.txt
}
export -f two
tr '\n' '\0' < /content/te/jobs4b.txt | xargs -0 -P 2 -I{} bash -c 'two "$@"' _ {}
echo ALLJOBSDONE_4B >> /content/te/wave4a_done.txt
