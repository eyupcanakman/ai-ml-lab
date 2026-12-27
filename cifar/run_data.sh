#!/bin/zsh
cd "$(dirname "$0")"
BASE=(--device mps --width 32 --blocks 1,2,2 --kernel 3,3,3/5 --nesterov 1
      --batch-size 256 --lr 0.4 --shift 2 --bn-lr-scale 4
      --freeze-upto stage1 --label-smoothing 0.1
      --eval-every 99 --tta-views 4 --extra-test cifar10.1)
# A: 5.2x the DATA and 5.2x the steps. Does extra data raise the ceiling at all?
echo "########## A: 260k images (CIFAR + CINIC-ImageNet), 24 epochs"
.venv/bin/python train_resnet.py $BASE --epochs 24 \
  --lowres 8,16,20,24,28 --lowres-epochs 2,2,2,9,2 --freeze-after 19 \
  --train-extra extra_data/cinic_imagenet.pt --model-file /tmp/data_A.pt
# C: same 6.2M image presentations as A, but all from CIFAR-10's own 50k. Isolates
# "more data" from "more steps" -- A minus C is the value of the extra images alone.
echo "########## C: 50k images, 125 epochs (equal compute to A)"
.venv/bin/python train_resnet.py $BASE --epochs 125 \
  --lowres 8,16,20,24,28 --lowres-epochs 10,10,10,47,10 --freeze-after 99 \
  --model-file /tmp/data_C.pt
