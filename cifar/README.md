# CIFAR-10 from a 40% linear model in NumPy to a 93.1% ResNet with about 110 seconds of training epochs

A learning project on image classification, June 29 to August 10, 2026.

CIFAR-10 is 60,000 color photos of 32 by 32 pixels in 10 classes, 50,000 for training and 10,000 for testing.
CIFAR-100 has the same number of photos in 100 classes.

I stopped the project to work on language models, and CIFAR-100 was still overfitting when I left it.

I started with a linear classifier written from scratch, added one idea at a time up to a ResNet, and then asked how good a model can get in very little time.

The write-up is at https://lab.eyupcanakman.com/cifar/ and the weights are at https://huggingface.co/eyupcanakman/cifar-resnets.
The "Loading" section of that weights page shows how to load them.

## Results

A linear classifier on raw pixels got a test accuracy (the share of test photos labeled correctly) of 0.395.
Adding edge strength (how much each pixel differs from its right and lower neighbors) gave 0.480, and a hidden layer of 1,024 values gave 0.571.
Those three were tested on 2,000 photos.

Convolutions, BatchNorm and random flips and shifts took my NumPy network to 0.849, the PyTorch port reached 0.874, a ResNet-20 (a network with 20 layers whose blocks add their input back onto their output) reached 0.946, and a 13.6M-weight ResNet-56 reached 0.958 (one run each).

Against the clock, on an Apple M5 Pro GPU:

| Target | Weights | Epochs | Training time | Seeds | Test accuracy |
|---|---:|---:|---:|---:|---:|
| Past 90% as fast as possible | 677,122 | 12 | 40 to 44 s | 3 | 0.9023 ± 0.0014 |
| Best model within two minutes of training epochs | 1,202,346 | 24 | 109 to 113 s | 3 | 0.9310 ± 0.0010 |
| Same model, longer | 1,202,346 | 125 | about 10 min | 2 | 0.9446 |

An epoch is one pass over the training photos, a seed fixes the random start and shuffling, and ± is the standard deviation across seeds.

Training time adds up the per-epoch times the script printed, on a MacBook Pro GPU.
It leaves out data loading and the final test.

For scale, [airbench](https://github.com/KellerJordan/cifar10-airbench) reports 94.01% in 2.59 seconds on an NVIDIA A100, a much larger GPU.
I did not run it on my machine, and its README points to newer, faster code.

There is no validation set.
The test photos also picked the settings, and each run adds up scores over mirrored or shifted copies of a test photo and reports whichever number of copies scored highest.

With that number fixed at two or four, the two-minute mean is 0.9308 or 0.9296.

On [CIFAR-10.1](https://github.com/modestyachts/CIFAR-10.1) (version 6), 2,000 photos collected later that no setting was tuned on, the two-minute model scored 0.8530.

| Training photos | Epochs | CIFAR-10 | CIFAR-10.1 |
|---|---:|---:|---:|
| 50,000 | 24 | 0.9310 | 0.8530 |
| 260,000 (with ImageNet photos from CINIC-10) | 24 | 0.9434 | 0.8875 |
| 50,000 | 125 | 0.9446 | 0.8698 |

CIFAR-100 went from 0.7207 ± 0.0031 (24 epochs, three seeds) to 0.7632 (250 epochs, one seed).

The longer run adds mixup, which blends two training photos into one, and TrivialAugment, which applies one random edit to each photo.
It adds up 6 test copies, against 4 in the shorter runs, and scores 0.7623 with 4.

## Layout

| Path | What it is |
|---|---|
| `download_cifar10.py` | downloads CIFAR-10 and writes it as PNG folders |
| `train_classifier.py` | linear model and one hidden layer in NumPy |
| `train_cnn.py` | convolution network in NumPy, forward and backward written out |
| `train_torch.py` | the same network in PyTorch |
| `train_resnet.py` | ResNet trainer with every option used here |
| `classify.py`, `classify_torch.py` | label an image with a model from the earlier scripts (see below) |
| `visualize_templates.py`, `templates.png` | the linear model's weights drawn as pictures |
| `analyze.py`, `stem_filters.png` | looks inside a trained network, and first-layer filters of a width-64 ResNet |
| `screen.py`, `screen_acc.py`, `screen_c100.py` | run many settings once each |
| `seeds.py`, `confirm_acc.py` | repeat promising settings on several seeds |
| `eval_tta.py` | scores a saved `.pt` model with different numbers of test copies |
| `prep_cinic.py` | keeps only the ImageNet photos of CINIC-10 |
| `run_c101.sh`, `run_data.sh`, `run_data2.sh`, `run_c100.sh`, `run_c100_aug.sh` | the commands behind `c101.log`, `data.log`, `data2.log`, `c100.log`, `c100_best.log`, `c100_ra.log` and `c100_ra250.log` |
| `logs/` | log files, and `early_runs.tsv` for runs that only had terminal output |

`visualize_templates.py` draws linear models trained on raw pixels, with or without other features after them.

The two `classify` scripts cannot load the published weights or the two-minute network.
`classify.py` reads the NumPy linear and hidden-layer models.
`classify_torch.py` reads the PyTorch convolution network, and also ResNets that have 3 by 3 filters, the same number of blocks in every stage and 10 classes.

## Reproduce

The scripts were run with Python 3.12, NumPy, Pillow and PyTorch, the later ones on the Apple GPU (`mps`).
Package versions are not pinned.
`train_resnet.py` trains on an Apple GPU or a CPU only, and has no NVIDIA (CUDA) option.
The `run_*.sh` files other than `run_c100_aug.sh` call `.venv/bin/python`, so install into a `.venv` in this folder.

```
python -m venv .venv
source .venv/bin/activate
pip install numpy pillow torch
python download_cifar10.py
python train_classifier.py --features raw,edges --hidden 0
python train_cnn.py --filters 32 --filters2 64 --filters3 128 --hidden 256 --train-per-class 5000 --test-per-class 1000 --epochs 30 --lr 0.1 --dropout 0.1
```

This trains the fast 90% model with seed 0.

```
python train_resnet.py --device mps --width 24 --blocks 1,2,2 --kernel 3,3,3/5 --epochs 12 --nesterov 1 \
  --lowres 8,16,20,24,28 --lowres-epochs 1,1,1,5,1 --batch-size 256 --lr 0.40 --shift 2 --bn-lr-scale 4 \
  --freeze-after 9 --freeze-upto stage1 --eval-every 99 --tta-views 2 --seed 0
```

The two-minute model on three seeds is `run_c101.sh`.
It and the two data scripts also test on version 6 of CIFAR-10.1, saved without the version in the file name.

```
mkdir -p extra_data
base=https://github.com/modestyachts/CIFAR-10.1/raw/master/datasets
curl -L -o extra_data/cifar10.1_data.npy $base/cifar10.1_v6_data.npy
curl -L -o extra_data/cifar10.1_labels.npy $base/cifar10.1_v6_labels.npy
```

`run_data.sh` and `run_data2.sh` need the extra CINIC-10 photos.

```
mkdir -p extra_data/cinic10
curl -L -o extra_data/CINIC-10.tar.gz https://datashare.ed.ac.uk/bitstream/handle/10283/3192/CINIC-10.tar.gz
tar -xzf extra_data/CINIC-10.tar.gz -C extra_data/cinic10
python prep_cinic.py
```

The CIFAR-100 scripts, `run_c100.sh` and `run_c100_aug.sh` (mixup and TrivialAugment), need this archive.

```
curl -L -o extra_data/cifar-100-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
```

The ResNet-20 and ResNet-56 results above have no saved command.

## What it ran on

| What | Used for |
|---|---|
| An earlier Mac, CPU | linear, hidden-layer and first convolution runs, to mid July |
| Mac, Apple M5 Pro, 18 CPU cores, 20 GPU cores, 64 GB | everything from July 18, on the Apple GPU from July 22 |

No cloud machine was used.

## Data

No data files are included.
[CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) are by Krizhevsky, Nair and Hinton.
[CIFAR-10.1](https://github.com/modestyachts/CIFAR-10.1) is by Recht, Roelofs, Schmidt and Shankar.
[CINIC-10](https://github.com/BayesWatch/cinic-10) is by Darlow, Crowley, Antoniou and Storkey, and its extra photos come from ImageNet.

## Credit

The methods are prior work, among them ResNet (He et al., 2015), Batch Normalization (Ioffe and Szegedy, 2015), Cutout, mixup, CutMix, TrivialAugment, and label smoothing.

Fast CIFAR-10 training was done well before this project, in David Page's [cifar10-fast](https://github.com/davidcpage/cifar10-fast) for the DAWNBench speed contest, then [hlb-CIFAR10](https://github.com/tysam-code/hlb-CIFAR10) and [airbench](https://github.com/KellerJordan/cifar10-airbench).
Training on small images first is [progressive resizing as fast.ai used it](https://www.fast.ai/posts/2018-04-30-dawnbench-fastai.html), and stopping updates to early layers is the idea in [FreezeOut](https://arxiv.org/abs/1706.04983).

I directed the project, and the code and experiments were done with Claude Code.
Where this page says "from scratch", it means the NumPy code does its own arithmetic for using and training the network, without a machine learning library.
It does not mean I typed it without help.
MIT license.
