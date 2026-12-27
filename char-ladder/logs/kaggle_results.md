# Kaggle depth and learning-rate runs, August 21 and 22, 2026

The raw logs of these runs were not kept.
This table is copied from the operations log written at the time.
All scores are nats per character on the first 500,000 characters of the TinyStories held-out text, 40,000 steps, trained on the five-source mix with build_block_model.py.

| run | seed 0 | seed 1 | mean | parameters |
|---|---|---|---|---|
| 4 blocks, learning rate 0.01 | 0.6292 | 0.6374 | 0.6333 | 1,769,036 |
| 4 blocks without the story-position embedding | 0.6294 | 0.6351 | 0.6323 | 1,753,388 |
| 6 blocks | 0.6068 | 0.6146 | 0.6107 | 2,560,076 |
| 8 blocks | 0.5919 | 0.5978 | 0.5949 | 3,351,116 |
| 8 blocks, learning rate 0.005 | 0.5711 | 0.5771 | 0.5741 | 3,351,116 |
| 8 blocks, learning rate 0.02 (unstable) | 0.8947 | - | - | 3,351,116 |
| 8 blocks, learning rate 0.0025 | 0.5691 | - | - | 3,351,116 |
