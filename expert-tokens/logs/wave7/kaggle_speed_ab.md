# Wave-7 code speed A/B on Kaggle T4 (2026-12-11)

Synthetic 16K-token data, real wave-7 flags, 30 steps timed from step 10, GPU 0 alone.
- old = code before any speed-up (te_chain/te_train/te_model/te_pk as sent to review 19)
- off = round-1 speed-ups (picked-score router backward, chunked head+loss, RoPE once, CPU batch starts, no masks on early ragged passes)
- on = off + round-2 flags (--dense-bank-grad --bank16 --ema-bank, the G4 setting)

Round 3 (kernel te7-cuda-checks3, 0.85 h):

| arm (batch) | old ms/step | off | on | on vs old | peak GB old / off / on |
|---|---|---|---|---|---|
| chain_ptr (16) | 23,678 | 22,629 | 22,567 | -4.7% | 14.97 / 12.82 / 11.39 |
| single84 (8) | 5,620 | 7,293 | 6,017 | +7.1% (slower) | 12.68 / 12.68 / 10.94 |
| dense191 (16) | 4,546 | n/a | 5,436 | +19.6% (slower) | 4.64 / - / 2.50 |

Round 2 (te7-cuda-checks2) off/on, other machine: chain_ptr 21,987 / 21,608; single84 7,010 / 5,909.
Rounds 1 and 2 lost the old side (round 1: uint16 synthetic tokens broke every eval; round 2: old te_chain under the new te_train).

Reading (not yet isolated): dense191 has no router, so its slowdown points at the chunked head+loss (the
16K-wide head is recomputed in backward; on this 64-wide model the head is the largest matmul). single84
(84 picks per pass) also pays for the picked-score router backward (scatter of 84 key-row gradients per
token into 512-row key tables). T4 runs bf16 matmuls without bf16 tensor cores, so the head recompute may
cost less on the G4.

Round 4 (kernel te7-cuda-checks4, 1.05 h): current code with the G4 flags, each speed-only switch alone.

| arm (batch) | default | head0 (plain head + loss) | table (router backward through the key tables) | both | peak GB default / head0 / both |
|---|---|---|---|---|---|
| dense191 (16) | 5,096 | 4,294 (-15.7%) | - | - | 2.50 / 4.64 / - |
| single84 (8) | 6,033 | 5,487 (-9.0%) | 5,908 (-2.1%) | 5,248 (-13.0%) | 10.94 / 10.94 / 10.94 |
| chain_ptr (16) | 21,508 | 20,979 (-2.5%) | 23,058 (+7.2%) | 22,338 (+3.9%) | 11.80 / 13.94 / 14.97 |

Applied on the G4 (speed_overrides.json, read by te_train at start, arms not yet started):
dense321/191/97/60 -> --head-chunk 0; single84 -> --head-chunk 0 --router-backward table.
Looped arms keep the defaults (2.5% on T4, and the plain head keeps ~6 GB more per arm at batch 64
with three arms sharing the GPU). Same math (test_chain_speed_switches_same_math); T4 has no bf16 tensor
cores, so the G4 gain may be smaller.
