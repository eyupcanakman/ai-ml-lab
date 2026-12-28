# A small chat model's loss on pictures written as text fell from 1.56 to 0.88, and its pictures stayed patches of color

This project is paused.
I stopped work on it on June 23, 2026, before the planned training was done.

I trained a LoRA adapter on Qwen2.5-0.5B-Instruct so that a class name is answered with a 32 x 32 CIFAR-10 picture written as text.

Each of the 3,072 color values is rounded to 16 levels and written as one hex character.
A whole picture answer takes 2,623 tokens (short pieces of text) on average.

LoRA freezes a model's weight matrices and trains two thin matrices beside each chosen one.
The rank is the width of the narrow middle between the two, and the trained pair is called an adapter.

![Ten generated pictures from June 23](results/ten_classes_june23.png)

These are the last pictures, one per class, made on June 23.

The write-up is at https://lab.eyupcanakman.com/images-as-text/

## Results

The loss is the average of minus the natural logarithm of the probability given to the correct next token.
It is counted in nats, and lower is better.
Validation loss is measured on pictures kept out of training.

A step is one update made from a batch, which is a few pictures used together.
Attention is the part of each layer that mixes a token with earlier ones, and the MLP is the small network that follows it.

| Run | Trained parameters | Peak memory | Validation loss |
|---|---:|---:|---:|
| Jun 20, attention only, rank 32, 5,000 pictures, batch 1, 1,000 steps | 4.3M | 5.9 GB | 1.516 to 0.958, lowest 0.886 |
| Jun 20, attention and MLP, rank 64, 5,000 pictures, batch 8 | 35.2M | 34.3 GB | stopped at step 10 |
| Jun 21, attention and MLP, rank 16, 5,000 pictures, batch 4, 400 steps | 8.8M | 18.0 GB | 1.559 to 0.880 at step 300 |
| Jun 21, continued on 50,000 pictures, batch 5 | 8.8M | 21.9 GB | 0.838 at the start, later values not kept |

Each run used one random seed.

Each loss in this table used 25 batches, which is 25 to 200 pictures depending on batch size.
The trainer drew them at random from 500 validation pictures, so two losses, even within one run, are usually measured on different pictures.
The lowest value, 0.886, is the best of 11 such checks.

The 400-step run had been shown 1,200 pictures at step 300.
The 0.838 came after its last 100 steps and was scored on 125 pictures instead of 100.

For comparison, while writing this up I scored a table that only counts which token followed which characters.

| Predictor | Loss, nats per token |
|---|---:|
| token frequency only | 2.972 |
| given the previous three characters | 1.639 |
| the same, plus the value one row above | 1.378 |
| Qwen before adapter training | 1.50 to 1.61 |
| Qwen with the rank 16 adapter, June 21 | 0.880 |

The table rows were built from the first 5,000 pictures of the 50,000-picture file, which may not be the same 5,000 that the adapter trained on.
In `results/yardstick.log`, "the pixel to the left" means the previous three characters.

The model rows come from the validation batches in the training logs (100 pictures for the adapter row).
The table rows use all 500 pictures.
The model's score also counts about 44 easy chat-format tokens per picture, which lowers its average a little.

The adapter is about 0.5 nats per token ahead of the table that also sees the row above, yet the generated pictures are mostly flat color areas and by eye I cannot recognize any class.
A table this simple is a low bar.
I didn't compare against the average picture of each class or against a small network trained only on pixels.

Gray areas at the end of some pictures may come from the script, since `generate.py` adds 8s (mid gray) when fewer than 3,072 hex characters are written.

I haven't tested why the pictures are flat.
I also haven't done the class-name test (whether the model uses the class name at all) or made fixed-seed samples from the final adapter.

My guess is that scoring gives the model the real picture so far, while generation gives it only its own output, where a flat run can keep repeating.
Little training and the sampling settings (I assume the defaults, temperature 0.7 and top-p 0.95) could also contribute.

## Layout

| Path | What it is |
|---|---|
| `build_training_data.py` | first data format, decimal values with row tags |
| `build_training_data_hex.py` | hex format used for training |
| `prepare_for_training.py` | 500-per-class subset of the first format |
| `train.py`, `lora_config.yaml` | last training setup |
| `generate.py` | class name to picture |
| `calculate_params.py` | my parameter estimate (its adapter sizes and its recommendations are wrong) |
| `yardstick.py` | the counting table, written for this write-up |
| `count_tokens.py` | token counts, written for this write-up |
| `logs/` | the trainer output I still had |
| `results/` | generated pictures, adapter settings, script outputs |

## Reproduce

These steps run the last training setup, not the run behind the 0.880.
That run can't be rebuilt from `train.py` as shipped.
It used 5,000 pictures, 4 per step and 400 steps, while `train.py` reads the 50,000-picture file that `build_training_data_hex.py` writes, uses 5 per step and stops at 300.
No script here builds the 5,000-picture hex set.

You need an Apple silicon Mac, Python 3.12, about 22 GB of free memory and CIFAR-10 as PNG files in `cifar10_images/{train,test}/<class>/`.
[`download_cifar10.py`](../cifar/download_cifar10.py) makes that layout when run from this folder.

```
pip install mlx==0.31.2 mlx-lm==0.31.3 numpy pillow tokenizers
python ../cifar/download_cifar10.py
python build_training_data_hex.py
python train.py          # 300 steps, run again to continue
python generate.py --all --seed 7
```

The yardstick needs `tokenizer.json` from the Qwen model page.

```
python yardstick.py tokenizer.json mlx_data/train.jsonl mlx_data/valid.jsonl
```

The adapter weights are not released, a fresh run will not give identical numbers, and I have not rerun these steps from a clean folder.
The table above gives the rank, the parts adapted, the picture count and the batch size for the earlier runs.

## What it ran on

One Mac with an Apple M5 Pro (18-core CPU, 20-core GPU, 64 GB shared memory).
MLX 0.31.2 and MLX LM 0.31.3.
All training and generation ran on the Mac, with no cloud computers.

## Data

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) by Alex Krizhevsky.
Its page states no licence, so no dataset files or dataset pictures are included.
[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) is Apache 2.0.

## Credit

Eyüp Can Akman directed the project, and the code and experiments were done with Claude Code.
The prior work is [PixelRNN](https://arxiv.org/abs/1601.06759), [Generative Pretraining From Pixels](https://proceedings.mlr.press/v119/chen20s.html), [VQ-VAE](https://arxiv.org/abs/1711.00937), [VQGAN](https://arxiv.org/abs/2012.09841), [DALL-E](https://arxiv.org/abs/2102.12092), [Chameleon](https://arxiv.org/abs/2405.09818), [LlamaGen](https://arxiv.org/abs/2406.06525), [LoRA](https://arxiv.org/abs/2106.09685), [MLX LM](https://github.com/ml-explore/mlx-lm).
