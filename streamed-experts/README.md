# A 35B model cut into pieces would need 1.14 GB per document and scored 0.50 on an MMLU sample, while a 0.89 GB dense 1.7B model scored 0.57 on all of MMLU, an unfinished experiment

This project isn't finished.
I stopped on October 23, 2026, because I don't have GPU time for it at the moment.
The results here are where it stood that day.

A device keeps the always-needed part of a language model and fetches experts, which are small two-layer networks, from a server only when a text needs them.
A router picks a few of them for every token, which is a word or a piece of one.
A model built this way is called a mixture of experts (MoE).

I tried this on a large model, Qwen3.5-35B-A3B, by cutting the experts into pieces and limiting what each document may fetch, and then compared it with small dense models that you download once and run whole.
The dense models won on download size.
A dense model is one where all the weights work on every token.

I didn't build a browser client.
Download sizes are counted during evaluation on documents of 1,024 tokens.

Write-up: https://lab.eyupcanakman.com/streamed-experts/

Weights: https://huggingface.co/eyupcanakman/streamed-experts-qwen35
They hold the trained parts of the 0.771 run in the second table below, without the Qwen base model.

## The setups

A weight stored in 4 bits takes one of 16 levels, and each small group of weights shares a scale that stretches the levels to fit.
Clipping cuts off the largest values before that scale is set.
GPTQ is a rounding method that rounds one weight at a time and adjusts the remaining ones to absorb the error.

Qwen3.5-35B-A3B has 40 layers, each with 256 experts, and the released model runs 8 of them per token.
Inside an expert the token's numbers are widened to 512 values, the inner units.
I cut experts two ways, into 4 large pieces of 128 units for the first run and later into 16 small pieces of 32.

The trained download setup does this.

1. For each token the router keeps 4 experts per layer, out of the original 256 and 8 new ones, and 4 small pieces in each. That is as much expert weight as one original expert.
2. Each document gets its own set of pieces in every layer. The set starts with the 64 that score highest over the first 256 tokens, grows by 16 every 256 tokens, and no token may use a piece outside it.
3. Attention (the part that mixes in earlier tokens) is split into 16 parallel parts called heads. Each layer keeps 13 of them for the document and never downloads the other 3.
4. The output table, which turns the final numbers into a score for every possible token, is cut from 248,320 rows to 65,536 plus the prompt's own tokens.

## Results

MMLU is a multiple-choice benchmark in 57 subjects where guessing scores 0.25.
I report it on the full set of 14,042 questions (standard error about 0.004) and on a sample of 100 per subject, 5,700 questions (about 0.0065).

Both MMLU and GSM8K runs are 5-shot, with five solved examples before the question.
Long prompts get cut at 2,048 tokens.
The MB are counted on separate documents of 1,024 tokens, so a longer MMLU prompt would likely need more.

The trained setup got 100 million tokens of distillation (the 0.771 row further down) and then 110 million more with small pieces.
Distillation means training the small version to copy the released model's next-token probabilities.

All 35B rows count bytes during evaluation.
None of them was streamed.

| Setup | MB | Full MMLU | Sample |
|---|---:|---:|---:|
| 35B, 4 experts, 4 small pieces each (the trained setup) | 1,105 | 0.406 | 0.421 |
| 35B, 4 experts, 8 small pieces each | 1,107 | | 0.465 |
| 35B, 8 experts, 8 small pieces each | 1,107 | | 0.471 |
| 35B, 8 experts, 8 small pieces each, 3-bit pieces, all 16 heads | 1,136 | | 0.500 |
| dense Qwen3.5 2B, 4-bit, plain rounding | 971 | 0.491 | |
| dense Qwen3.5 2B, 4-bit, clipped | 971 | 0.523 | |
| dense Qwen3.5 2B, 4-bit, GPTQ and clipped | 971 | 0.549 | |
| dense Qwen3 1.7B, 4-bit, clipped | 887 | 0.555 | |
| dense Qwen3 1.7B, 4-bit, GPTQ and clipped | 887 | 0.570 | |
| 35B, no per-document limit (only expert pieces rounded) | 7,104 | | 0.598 |

In weight per token, the four 35B rows from the top use one, two, four and four experts.
So the 0.500 setup does four times the expert work of the trained one, and I didn't retrain it.
I chose the 35B setups with more pieces, 3-bit pieces or more heads on the same sample they're reported on.

Qwen3 1.7B with plain rounding scored 0.5555.
Without any rounding, in the 16-bit format bfloat16, Qwen3 1.7B scored 0.626 and Qwen3.5 2B scored 0.541.

### Fewer experts per token

These runs came before any limit per document.
They're scored on full MMLU and on the first 400 GSM8K word problems.

| Setup | MMLU | GSM8K |
|---|---:|---:|
| released model, 8 experts per layer | 0.829 | 0.850 |
| top 4 experts | 0.755 | 0.788 |
| top 2 experts | 0.540 | 0.168 |
| 8 large pieces per token (4 per expert), before training | 0.509 | 0.173 |
| 8 large pieces per token, after 100M tokens of distillation | 0.771 | 0.820 |
| 75% of attention heads, 8 experts | 0.669 | 0.075 |
| 50% of attention heads and top 2 experts | 0.239 | |

Only the expert pieces are rounded to 4 bits in the pieces rows.
I read the top 4, top 2 and 50% heads numbers from a running session whose log was never saved.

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

The 35B client used the older model with 4 large pieces per expert, not the per-document setups above.
It ran on a Mac CPU with 5 GB of attention and other weights held in memory.
Its 1 GB cache drops the least recently used pieces and fetches them again later.
From the Mac's disk the same model took 0.3 to 0.8 s per token.

### A small model trained from scratch

Here the looped model runs one block for 6 rounds per token, and every round picks its experts from one shared bank (pool).
In the standard mixture of experts each layer owns its experts.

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
| `remote_experts/early/` | early byte and speed estimates, not used for any result here (`token_skew.py` has a `REPO_DIR` placeholder to replace) |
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

## Prior work

Running MoE models with experts held outside the GPU is not new.
[Eliseev and Mazur](https://arxiv.org/abs/2312.17238) move experts from CPU memory when picked, [llama.cpp](https://github.com/ggml-org/llama.cpp) can memory-map a model file, and [KTransformers](https://github.com/kvcache-ai/ktransformers) splits MoE models between CPU and GPU.
Those are practical tools and this code is not.
[LLM in a flash](https://arxiv.org/abs/2312.11514), [PowerInfer-2](https://arxiv.org/abs/2406.06282) and [SmallThinker](https://arxiv.org/abs/2507.20984) stream from a device's storage.
[Petals](https://arxiv.org/abs/2209.01188) computes on remote machines, [Hierarchical memories](https://arxiv.org/abs/2510.02375) fetches memory from a large bank, [FlexOlmo](https://arxiv.org/abs/2507.07024) trains experts separately and [Routing Networks](https://arxiv.org/abs/1711.01239) is an early router.
Training with rounding inside the loop is [quantization-aware training](https://arxiv.org/abs/1712.05877).

## Credit

The models are [Qwen3.5-35B-A3B-Base](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base), Qwen3-1.7B-Base and Qwen3.5-2B-Base (Apache-2.0).
I also used [Granite 3.0 1B-A400M](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base) (Apache-2.0) and [SmallThinker-4BA0.6B](https://huggingface.co/PowerInfer/SmallThinker-4BA0.6B-Instruct) (Apache-2.0).
SmallThinker's model code is copied in `remote_experts/smallthinker/`.

I split experts following [MoEfication](https://arxiv.org/abs/2110.01786).
The loss that keeps a text on few experts comes from [ModuleFormer](https://arxiv.org/abs/2306.04640) and [Mod-Squad](https://arxiv.org/abs/2212.08066).
Small predictors come from [Deja Vu](https://arxiv.org/abs/2310.17157), the looped shared pool from the [Sparse Universal Transformer](https://arxiv.org/abs/2310.07096) and the balance loss from [Switch Transformers](https://arxiv.org/abs/2101.03961).
I wrote my own [GPTQ](https://arxiv.org/abs/2210.17323) from the paper.

Eyüp Can Akman directed the project, with the code and experiments done in Claude Code.
## Licence

My code is MIT licensed.
The model code copied into `remote_experts/smallthinker/` is Apache-2.0.
The released weights are Apache-2.0, like their Qwen base.
