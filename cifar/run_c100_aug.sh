#!/bin/zsh
# The three augmented CIFAR-100 runs behind logs/c100_best.log, c100_ra.log and c100_ra250.log.
cd "$(dirname "$0")"
BASE=(--device mps --dataset cifar100 --width 32 --blocks 1,2,2 --kernel 3,3,3/5 --nesterov 1
      --batch-size 256 --lr 0.4 --shift 2 --bn-lr-scale 4
      --freeze-upto stage1 --label-smoothing 0.1 --seed 0)
SHORT=(--epochs 125 --lowres 8,16,20,24,28 --lowres-epochs 10,10,10,47,10 --freeze-after 99 --eval-every 10)
python -u train_resnet.py $BASE $SHORT --mixup 0.2 --tta-views 4 --model-file cifar100_best.pt
python -u train_resnet.py $BASE $SHORT --mixup 0.2 --randaug 1 --tta-views 6 --model-file cifar100_ra.pt
python -u train_resnet.py $BASE --epochs 250 --lowres 8,16,20,24,28 --lowres-epochs 20,20,20,94,20 \
  --freeze-after 199 --eval-every 20 --mixup 0.2 --randaug 1 --tta-views 6 --model-file cifar100_ra250.pt
