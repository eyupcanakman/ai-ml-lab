# A 35B model fetched in pieces scored 0.50 on an MMLU sample with 1.14 GB per document, and a dense 1.7B model scored 0.55 on all of MMLU with 0.89 GB, an unfinished experiment

This project isn't finished.
I stopped on October 23, 2026, because I don't have GPU time for it at the moment.
The results here are where it stood that day.

A device keeps the always-needed part of a language model and fetches experts, which are small two-layer networks, from a server only when a text needs them.
A router picks a few of them for every token.

I tried this on a large model, Qwen3.5-35B-A3B, by cutting the experts into pieces and limiting what each document may fetch, and then compared it with small dense models that you download once and run whole.
The dense models won on download size.

I didn't build a browser client.
Download sizes are counted during evaluation on documents of 1,024 tokens.

Write-up: https://lab.eyupcanakman.com/streamed-experts/

Weights: https://huggingface.co/eyupcanakman/streamed-experts-qwen35
They hold the trained parts of the 0.771 run in the second table below, without the Qwen base model.

## Results

MMLU is a multiple-choice benchmark in 57 subjects where guessing scores 0.25.
I report it on the full set of 14,042 questions (standard error about 0.004) and on a sample of 100 per subject, 5,700 questions (about 0.0065).

Both MMLU and GSM8K runs are 5-shot, with five solved examples before the question.
Long prompts get cut at 2,048 tokens.
The MB are counted on separate documents of 1,024 tokens, so a longer MMLU prompt would likely need more.

When I clip, the largest values are cut off before rounding.
GPTQ rounds one weight at a time while adjusting the remaining ones to absorb the error.
The trained setup had 110 million tokens of further training after the 100 million behind the 0.771 row further down.

| Setup | MB | Full MMLU | Sample |
|---|---:|---:|---:|
| 35B, 4 experts, 4 pieces each (the trained setup) | 1,105 | 0.406 | 0.421 |
| 35B, 4 experts, 8 pieces each | 1,107 | | 0.465 |
| 35B, 8 experts, 8 pieces each | 1,107 | | 0.471 |
| 35B, 8 experts, 8 pieces each, 3-bit pieces, all 16 attention heads | 1,136 | | 0.500 |
| dense Qwen3.5 2B, 4-bit, plain rounding | 971 | 0.491 | |
| dense Qwen3.5 2B, 4-bit, clipped | 971 | 0.523 | |
| dense Qwen3.5 2B, 4-bit, GPTQ and clipped | 971 | 0.549 | |
| dense Qwen3 1.7B, 4-bit, clipped | 887 | 0.555 | |
| dense Qwen3 1.7B, 4-bit, GPTQ and clipped | 887 | 0.570 | |
| 35B with no limit per document (only expert pieces rounded) | 7,104 | | 0.598 |

I chose the 35B setups with more pieces, 3-bit pieces or more heads on the same sample they're reported on.

### Fewer experts per token

These runs came before any limit per document.
They're scored on full MMLU and on the first 400 GSM8K word problems.
Distillation here means training the small version to copy the released model's next-token probabilities.

| Setup | MMLU | GSM8K |
|---|---:|---:|
| released model, 8 experts per layer | 0.829 | 0.850 |
| top 4 experts | 0.755 | 0.788 |
| top 2 experts | 0.540 | 0.168 |
| 8 pieces of 4 per expert, before training | 0.509 | 0.173 |
| 8 pieces, after 100M tokens of distillation | 0.771 | 0.820 |

Only the expert pieces are rounded to 4 bits in the pieces rows.
I read the top 4 and top 2 numbers from a running session whose log was never saved.

### Streaming

The link here is simulated by a local server behind a rate limiter.

| Model and link | Speed | Output |
|---|---|---|
| Granite 1B, 100 Mbit/s, whole bank cached | 8.0 tokens/s | |
| Granite 1B, 100 Mbit/s, half of each layer cached | 0.24 tokens/s | |
| looped 128-expert model, 25 Mbit/s | about 6 to 9 s/token | identical to local, 2 prompts |
| 35B pieces model, 100 Mbit/s, 1 GB cache | 6.1 s/token | identical to disk, 10 prompts |
| 35B pieces model, 25 Mbit/s, 1 GB cache | 16 to 27 s/token | identical to disk, 2 prompts |

In a separate check, the Granite streaming client matched the normal model on all 24 tokens.

### A small model trained from scratch

The models got about the same GPU time, though the standard mixture of experts got 3 to 4% more.
Loss is in nats per character on text held out from training (lower is better).
A seed is the random starting point of a run.

| Model | Stored weights | Steps | Loss |
|---|---:|---:|---:|
| dense, 2 seeds | 52M | 50,000 | 0.7550, 0.7547 |
| standard mixture of experts, 3 seeds | 277M | about 33,700 | 0.7343 to 0.7354 |
| shared bank of 128, first run | 279M | 23,226 | 0.7664 |
| shared bank of 128, faster GPU routine | 279M | 35,578 | 0.7425 |
| shared bank of 32, faster GPU routine | 90M | 41,650 | 0.7520 |

### Other findings

- KL divergence measures how far apart two lists of next-token probabilities are. Across 8 setups, its average over all tokens of web text didn't order them like MMLU did (rank agreement -0.12, where 1 is the same order).
- KL over the four answer letters on MMLU development and validation questions reached 0.98, as did plain letter accuracy on them.
- The web text figure leans on the one GPTQ setup and is about 0.2 without it. I left out a ninth setup because these inputs couldn't tell it apart from the trained one. Including it gives -0.13 and 0.97.
- I tried three ways of training with 4-bit rounding. All of them lowered that average KL, but full MMLU dropped too, from 0.406 to 0.393, 0.380 and 0.396.
- Per byte, attention heads were worth far more than extra expert pieces.
- There was no small set of experts per topic in Granite or the looped models, where a text of a few hundred to a few thousand tokens used nearly every expert.

## Limits

I didn't check the answer-position KL ranking against ARC-C or HellaSwag scores.
The download size also comes from held-out documents of 1,024 tokens of web, math, code and wiki text.
I haven't counted it on MMLU prompts.

## Layout

| Path | What it is |
|---|---|
| `loop_model.py`, `test_loop_model.py` | the looped model with a shared expert bank, and its CPU checks |
| `build_token_model.py`, `test_token_model.py`, `muon.py`, `prep_stories.py`, `build_tok4.py`, `build_tokenizer.py` | the trainer and helpers the looped model plugs into |
| `loop_usage.py`, `score_ours_ref.py`, `compare_hf.py` | expert use, restriction test and scoring |
| `loop_bank_bench.py`, `loop_template_probe.py` | GPU speed probes for many small matrix multiplies |
| `remote_experts/export_bank.py`, `client.py`, `traces.py`, `replay.py`, `shaper.py`, `nginx*.conf` | Granite expert files, streaming client, routing measurements, cache replay, rate limiter |
| `remote_experts/loop_net.py`, `sticky_sweep.py` | the looped model over the network, and the bonus for loaded experts |
| `remote_experts/pieces*.py`, `smallthinker/` | SmallThinker pieces and predictors |
| `remote_experts/qwen_stage_a.py`, `qwen_pieces.py`, `qwen_ws.py` | cuts per token, 4-piece experts, per-document working sets and all later arms |
| `remote_experts/qwen_replay.py`, `qwen_net.py` | cache replay and streaming generation on a Mac |
| `remote_experts/dense_suite.py`, `gptq.py`, `rounding.py`, `lut_probe.py` | dense comparison, rounding methods, lookup-table probe |
| `remote_experts/test_*.py` | CPU checks |
| `cloud/queue_entries.txt` | the command lines of the GPU runs, as a record |
| `logs/` | run logs, one folder per run, progress bars removed |
| `results/` | result files (JSON, small logs) |

## Reproduce

The `test_*.py` checks are written for a CPU with PyTorch (the Qwen ones also want transformers 5 and lm-eval 0.4.13).
I last ran them in my private repository and haven't rerun them from this folder.

```
python test_loop_model.py
python remote_experts/test_qwen_ws.py
```

SmallThinker is the exception and wants transformers 4.53.3.

For the GPU runs you'll need a 96 GB card.
Each command line is in `cloud/queue_entries.txt`.
The data and checkpoint paths in it are from my cloud machines, so you'd have to change them.
Private dataset names show up as `<private-dataset>`.

```
python remote_experts/qwen_pieces.py --help
python remote_experts/qwen_ws.py --help
```

The looped model trained on my own English and Turkish token files, which means you can't reproduce its numbers from this folder alone.
The scripts pull the released models from Hugging Face.

## What it ran on

| What | Used for |
|---|---|
| Google Colab, G4 (RTX PRO 6000, 96 GB) | all training, and the Qwen and SmallThinker evaluation |
| Mac, Apple M5 Pro, 64 GB | Granite measurements, looped-model expert use and scoring, network and streaming tests, cache replay, CPU checks |
| nginx and a Python rate limiter | the simulated server and link |
| Kaggle private datasets | checkpoints and logs between sessions |

### Problems with the logs and weights

My private storage on Kaggle was almost full, so the weights of the rounding-aware runs were never saved.
The three head-experiment logs also report piece bytes about 40 MB too low (about 358 MB where the true figure is about 399 MB).

Before October 21, the Qwen logs rounded only the expert pieces in their benchmarks.
Working-set logs from that period also leave 352 MB of always-needed weights out of the download total.
Don't use the held-out KL numbers from the first working-set run, which were measured against a teacher (the released model) with rounded experts.

## Data

I streamed the Qwen training text from FineWeb-Edu, FineMath, codeparrot-clean and Wikipedia.
The looped model used my own token mix.
No data files are included.

## Credit

The models are [Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base), Qwen3-1.7B-Base and Qwen3.5-2B-Base (Apache-2.0).
I also used [Granite 3.0 1B-A400M](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base) (Apache-2.0) and [SmallThinker-4BA0.6B](https://huggingface.co/PowerInfer/SmallThinker-4BA0.6B-Instruct) (Apache-2.0).
SmallThinker's model code is copied in `remote_experts/smallthinker/`.

I split experts following [MoEfication](https://arxiv.org/abs/2110.01786).
The loss that keeps a text on few experts comes from [ModuleFormer](https://arxiv.org/abs/2306.04640) and [Mod-Squad](https://arxiv.org/abs/2212.08066).
Small predictors come from [Deja Vu](https://arxiv.org/abs/2310.17157), the looped shared pool from the [Sparse Universal Transformer](https://arxiv.org/abs/2310.07096) and the balance loss from [Switch Transformers](https://arxiv.org/abs/2101.03961).
I wrote my own [GPTQ](https://arxiv.org/abs/2210.17323) from the paper.

Eyüp Can Akman directed the project, with the code and experiments done in Claude Code.
MIT licence.
