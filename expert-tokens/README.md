# A small model on the device and tiny experts on a server beat dense models that use as many weights per token, on TinyStories, an unfinished experiment

This project is not finished. The next run is waiting for a large GPU, so the results here are where it stood on December 22, 2026.

A small language model keeps about 1.2 million numbers, and a server keeps a bank of up to 4,194,304 tiny experts of 384 numbers each.
For every token the model picks a few experts, fetches them and adds their output to its state.
The test is whether that beats a dense model as large as the device part plus everything fetched per token.
The bank itself does not count, because it stays on the server.

The name comes from the first design, where each chosen expert also became a token in the sequence. The later designs, including the released model, no longer do that.

The write-up is at https://lab.eyupcanakman.com/experts/.

## Results

All scores are bits per byte on held-out text, the average number of bits needed to encode one byte, so lower is better.

TinyStories, my 4,096-piece tokenizer, 4,000 steps of 512 x 256 tokens.
Two expert layers, each with its own bank of the size shown, fetch 16 experts per token (406,592 to 438,848 numbers on the device depending on the bank, plus 6,144 fetched), and each dense partner matches within 128 numbers.
Each cell is the best of four models (two learning rates, two seeds), two models for the two largest banks. The best model on each side was picked on the same validation text the table reports.

| Experts per bank | With bank (bits/byte) | Dense, same weights per token (bits/byte) | Gap |
|---|---:|---:|---:|
| no bank | 0.8467 | | |
| 64 | 0.8324 | 0.8290 | -0.0034 |
| 1,024 | 0.7885 | 0.8282 | 0.0397 |
| 4,096 | 0.7638 | 0.8248 | 0.0610 |
| 16,384 | 0.7457 | 0.8247 | 0.0790 |
| 65,536 | 0.7353 | 0.8205 | 0.0852 |
| 262,144 | 0.7433 | 0.8193 | 0.0760 |
| 1,048,576, shorter search vectors | 0.7648 | 0.8213 | 0.0565 |

FineWeb-Edu (sample-350BT), 16,384-piece tokenizer, context 1,024, 2,048 validation windows from the last shard.
Two-seed rows show the mean.

| Model | Size per token | Trained on | Bits per byte | BLiMP |
|---|---:|---:|---:|---:|
| dense, fourth-layer MLP 224 | 1,249,856 | 20B tokens | 1.4714 | 0.628 |
| one pass, 16 experts from 4.19M | 1,249,856 | 20B tokens | 1.4773 | 0.611 |
| dense, MLP 191 | 1,243,520 | 2.0B | 1.4934 | 0.624 |
| dense, MLP 321 | 1,268,480 | 2.0B | 1.4928 | 0.621 |
| the MLP 191 layer looped 16 times | 1,243,520 | 2.0B | 1.5223 | |
| chained, 4 experts per pass from 262K, with routing vectors, 16 passes | 1,239,752 | 2.0B | 1.4383 | |
| one pass, 16 experts from 262K | 1,217,096 | 2.0B | 1.4256 | |
| chained, 4.19M bank, repaired, 16 passes | 1,252,040 | 3.8B | 1.4028 | 0.633 |

The first two rows use the earlier one-pass code, the others the chained code with later fixes, so compare within each group.
A looped layer runs several times in a row, and each run is a pass. In the chained design every pass fetches new experts. Routing vectors are 64 extra numbers stored in each expert that help pick the next pass's experts, so those experts have 448 numbers instead of 384.

These FineWeb-Edu results need some care.

- The last row saw 3.8B tokens drawn from a set of 3B, so at least 0.8B were repeats. That is almost twice what the 2.0B dense models saw, and it is not a fair win over them. It is also a single run.
- The 4.19M bank has not beaten a 262K bank at an equal number of tokens. The 2.0B rows with experts that beat dense use 262K banks.
- One wide fetch from 262K (1.4256) scored better than the chain from 262K (1.4383).
- The one-pass dense models were trained at one learning rate, 0.06, so the dense side got no learning-rate sweep. The looped dense row used 0.015.
- The two 20B runs have one seed each, and their 0.006 difference is within noise.

On Paloma, a benchmark made of many text sources, the 20B expert model was worse than its dense partner on 14 of 15 sources. Most differences were below 0.02 bits per byte, but it lost by 0.34 on code, 0.26 on RedPajama, 0.14 on mC4 and 0.09 on S2ORC papers (first 100 documents per source).

`python build_tables.py` rebuilds the tables above from `logs/`. For looped and chained runs it prints the score after all 32 passes and, on the next line, the mean after 16 passes, which is the number the tables quote.

## Layout

| Path | What it is |
|---|---|
| `te_model.py` | the first design, expert tokens on bytes: readers, skips, best-of-k label routing, softmax routing, the attention-expert bank |
| `te_dense.py`, `te_moe.py` | dense and standard mixture-of-experts controls in the same byte skeleton |
| `te_pk.py` | the one-pass product-key design (tiny experts, dense partners of the same inference size) |
| `te_chain.py` | the chained design: looped layer, bank picks per pass, routing vectors, repeat penalty, ragged exits, attention experts |
| `te_train.py` | trainer for all designs (stacks of models with their own seeds and learning rates, resume from `.part`, sparse bank updates) |
| `te_prep.py`, `te_tok.py` | TinyStories bytes from Hugging Face, then my byte-level BPE tokenizer and token arrays |
| `te_fw.py` | FineWeb-Edu shards in file order to token arrays, with a manifest of where it stopped |
| `te_chain_eval.py` | bits per byte after every pass, confidence-stop sweep, expert use per pass |
| `te_evals.py` | BLiMP and Paloma |
| `te_generate.py` | samples from a checkpoint |
| `te_analyze.py`, `te_health.py`, `te_keyprobe.py`, `te_usage.py` | checkpoint readings: expert sizes and optimizer state, router health, address-row bunching, expert use |
| `te_bench.py` | per-byte cost of the byte-level models |
| `te_cache.py` | an expert-cache study that was built and then dropped, since the goal rules out caching |
| `test_te.py` | 84 CPU tests (invariants such as "the parallel pass equals the step-by-step evaluation" and "no rollout reads the answer") |
| `build_tables.py` | rebuilds the results tables from the logs |
| `requirements.txt` | the Python packages the code imports |
| `cloud/` | the scripts that ran the waves on Colab G4s, vast.ai and Kaggle, the router repair and the key-bunching probes |
| `logs/` | training logs, evaluation and benchmark JSON, job lists (the command lines are the source of truth for every run), per-wave RESULTS notes |

## Reproduce

Install the packages first. The versions are not pinned.

```
pip install -r requirements.txt
```

The unit tests run on a CPU.

```
python test_te.py
```

The next block builds the TinyStories data from the full training file and trains one row of the first table, the 65,536-expert bank with its four models. I ran it on a 96 GB G4 and have not tried a smaller card.

```
python te_prep.py --train-bytes 0 --select-stories 5000 --out data_full
python te_tok.py --data data_full --vocab 4096
python te_train.py --tag pk_E65K --steps 4000 --batch 512 --bf16 --ema 0.999 \
  --eval-every 1000 --device cuda --data data_full --out pk_E65K.pt \
  --arch pk --tokens --model-chunk 1 --dense-layers 4 --dense-mlp 160 \
  --pk-layers 1,3 --seed-streams seed --pk-C 256,256 --expert-wd used --sparse-adam \
  --models "0.015,0,4,1,0.02;0.015,1,4,1,0.02;0.03,0,4,1,0.02;0.03,1,4,1,0.02"
```

This builds the FineWeb-Edu tokens.
The 20B run used all of them, the chained runs the first 3B.

```
python te_fw.py --out fw --tokens 20000000000 --vocab 16384
```

The chained runs were started by `cloud/runjobs7.py` with the job lines in `logs/wave7/jobs*.txt`.
The repaired 4.19M run started as `design4m_eps` in `logs/wave7/jobs7_eps.txt` and was then continued by `cloud/rfix.sh` and `cloud/rfix4_train.sh` from saved states, with `cloud/router_surgery.py` applied at step 3,000.
Each restart and its flags are in the logs `logs/wave7/g4/design4m_rfix*.log`.
The scripts in `cloud/` expect Colab paths (`/content/...`, a mounted Drive) and need editing for another machine.

Checkpoints are not in this repository. The weights of the repaired 4.19M run (no optimizer state) are on Hugging Face as [eyupcanakman/expert-tokens-4m](https://huggingface.co/eyupcanakman/expert-tokens-4m).
The 4.19M training checkpoints are about 19 GB each with optimizer state, and the 262K and 1M checkpoints of the TinyStories table were lost with a Colab session.

## What it ran on

| What | Used for |
|---|---|
| vast.ai, RTX 4090 (rented) | leak probes and the first two waves of byte-level runs |
| Google Colab, G4 (RTX PRO 6000, 96 GB) | almost all later training, including the one-epoch runs, the product-key screens and all chained runs |
| Google Colab, A100 | the first part of the 20B FineWeb-Edu run |
| Kaggle notebooks (free), 2 x T4 | a token-screen lane and four rounds of CUDA checks for the chained code |
| Mac, Apple M5 Pro | unit tests and log analysis, one short GPU test on December 3, no training after that |

## Data

TinyStories (Eldan and Li) and FineWeb-Edu (Hugging Face) are downloaded by `te_prep.py` and `te_fw.py`.
No data files are included.
BLiMP and Paloma are loaded by `te_evals.py`, and Paloma is gated on Hugging Face.

## Credit

Product-key routing is from Lample et al., 2019 (Large Memory Layers with Product Keys).
Tiny experts picked by product keys at the million scale are from He, 2024 (Mixture of A Million Experts).
The balance loss is from Fedus et al., 2021 (Switch Transformers).
Close work that I did not borrow from includes looped layers in Dehghani et al., 2018 (Universal Transformers), looped layers with experts in Csordás et al., 2024 (MoEUT), and experts spread over many computers in Ryabinin and Gusev, 2020 (Decentralized Mixture-of-Experts).
The fixed exit weights with a confidence stop follow Popescu et al., 2026 (arXiv 2607.20519), and reusing the states of tokens that stopped early follows Mishra et al., 2026 (arXiv 2610.09013).
The project was directed by Eyüp Can Akman, and the code and experiments were done with Claude Code, with Gemini as a second reviewer.
MIT licence.
