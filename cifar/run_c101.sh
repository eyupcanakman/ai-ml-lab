#!/bin/zsh
cd "$(dirname "$0")"
BASE=(--device mps --width 32 --blocks 1,2,2 --kernel 3,3,3/5 --epochs 24 --nesterov 1
      --lowres 8,16,20,24,28 --lowres-epochs 2,2,2,9,2
      --batch-size 256 --lr 0.4 --shift 2 --bn-lr-scale 4
      --freeze-after 19 --freeze-upto stage1 --label-smoothing 0.1
      --eval-every 99 --tta-views 4 --extra-test cifar10.1)
for s in 0 1 2; do
  echo "########## seed $s"
  .venv/bin/python train_resnet.py $BASE --seed $s --model-file /tmp/c101_$s.pt
done
