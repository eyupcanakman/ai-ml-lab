# Wave 4a: tiny remote experts vs dense at equal inference size (tokens, 2026-12-06/07)

TinyStories, own BPE 4,096 tokens, scored in validation bits per byte (2,048 windows x 256 tokens, EMA weights). Batch 512 x 256 tokens, 4,000 steps (~524M tokens, 1.1 epochs of 1.89B bytes), G4, bf16. 4 models per job: lr 0.015 and 0.03 x 2 seeds (2 models at lr 0.015 for 262K/1M). Inference size = device weights + 6,144 fetched expert weights per token (upper bound: duplicate picks counted). Dense partners match inference size within 128 weights.

| Design | Experts: all models | best | Dense partner: all models | best | Gap (best vs best) |
|---|---|---|---|---|---|
| zero control | 0.8520 0.8530 0.8467 0.8475 | 0.8467 | | | |
| 64 experts | 0.8356 0.8363 0.8332 0.8324 | 0.8324 | pk_dense_h60: 0.8341 0.8359 0.8305 0.8290 | 0.8290 | -0.0034 |
| 1K experts | 0.7928 0.7947 0.7885 0.7916 | 0.7885 | pk_dense_h64: 0.8339 0.8334 0.8282 0.8293 | 0.8282 | +0.0397 |
| 4K experts | 0.7646 0.7660 0.7639 0.7638 | 0.7638 | pk_dense_h69: 0.8334 0.8329 0.8256 0.8248 | 0.8248 | +0.0610 |
| 16K experts | 0.7468 0.7464 0.7457 0.7460 | 0.7457 | pk_dense_h80: 0.8322 0.8323 0.8247 0.8288 | 0.8247 | +0.0790 |
| 65K experts | 0.7353 0.7408 0.7439 0.7458 | 0.7353 | pk_dense_h101: 0.8286 0.8259 0.8265 0.8205 | 0.8205 | +0.0852 |
| 262K experts (lr 0.015 only) | 0.7436 0.7433 | 0.7433 | pk_dense_h144: 0.8210 0.8193 | 0.8193 | +0.0760 |
| 1M experts, query width 16 (lr 0.015 only) | 0.7648 0.7965 | 0.7648 | pk_dense_h123: 0.8249 0.8213 | 0.8213 | +0.0565 |
| 1 pick of 16-neuron experts, 1K | 0.7785 0.7780 0.7889 0.7937 | 0.7780 | pk_dense_h32: 0.8418 0.8440 0.8345 0.8355 | 0.8345 | +0.0565 |
| 8 picks of 2-neuron experts, 8K | 0.7548 0.7560 0.7519 0.7540 | 0.7519 | pk_dense_h75: 0.8300 0.8328 0.8260 0.8270 | 0.8260 | +0.0741 |
| 1 remote layer, 16K | 0.7589 0.7538 0.7555 0.7548 | 0.7538 | pk_1layer_dense_h96: 0.8227 0.8254 0.8182 0.8165 | 0.8165 | +0.0627 |
| query width 16, 16K | 0.7550 0.7626 0.7581 0.7640 | 0.7550 | pk_dense_h48: 0.8376 0.8372 0.8320 0.8310 | 0.8310 | +0.0760 |

Caveats: 4,000 steps only (banks above 65K undertrained: ~4 and ~1 tokens per expert per step); expert use uneven; compute per token not measured (te_bench not adapted to pk); two EMA copies identical because the decay cap (1+s)/(10+s) stays below 0.999 at 4,000 steps.
Checkpoints: all small .pt here; pk_E1M_dk16.pt (6.4 GB) and pk_E262K.pt (1.6 GB) only on the G4 session.
