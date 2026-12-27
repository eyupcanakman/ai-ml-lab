#!/bin/zsh
cd "$(dirname "$0")"
BASE=(--device mps --dataset cifar100 --width 32 --blocks 1,2,2 --kernel 3,3,3/5
      --nesterov 1 --batch-size 256 --lr 0.4 --shift 2 --bn-lr-scale 4
      --freeze-upto stage1 --label-smoothing 0.1 --eval-every 99 --tta-views 4)
for s in 0 1; do
  echo "########## CIFAR-100 champion schedule, 24 epochs, seed $s"
  .venv/bin/python train_resnet.py $BASE --epochs 24 \
    --lowres 8,16,20,24,28 --lowres-epochs 2,2,2,9,2 --freeze-after 19 \
    --seed $s --model-file /tmp/c100_$s.pt
done
echo "########## CIFAR-100 long, 125 epochs, seed 0"
.venv/bin/python train_resnet.py $BASE --epochs 125 \
  --lowres 8,16,20,24,28 --lowres-epochs 10,10,10,47,10 --freeze-after 99 \
  --seed 0 --model-file /tmp/c100_long.pt
