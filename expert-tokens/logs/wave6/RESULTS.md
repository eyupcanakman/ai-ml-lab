# Wave 6: 4M tiny experts (pk4m) vs dense MLP 224 (dense224), FineWeb-Edu 20B tokens

Same device/per-token size: 1,249,856 weights (pk4m: 1,243,712 device + 6,144 fetched; bank 1.61B).
38,147 steps x 0.5M tokens, WSD (decay last 15%). Checkpoints on Drive MyDrive/te6 (stable32424 + final).
Run history: pk4m A100 b32x16 to step 4000, then G4 b64x8 (b128 OOM); dense224 A100 to 6000, then G4 b128x4.
lr pk4m 0.03, dense 0.06.

| | pk4m | dense224 |
|---|---|---|
| final val bpb (raw) | 1.4773 | **1.4714** |
| final val bpb (EMA 0.999) | 1.4818 | 1.4849 |
| BLiMP (67 sets) | 0.611 | **0.6276** |
| experts picked in final val (2,048 windows) | 124,187 / 4,194,304 | - |

Caveat (found 2026-12-11, review 19): with --sparse-bank the EMA copy has no bank of its own, so the pk4m EMA row is
an averaged trunk/router with the LIVE expert bank, while dense224's EMA row averages every weight. The two EMA
numbers are not like for like; the raw row is.

Paloma bpb (first 100 docs per source), pk4m - dense: in-domain web/wiki/reddit +0.007..+0.011;
s2orc +0.092, mc4 +0.136, redpajama +0.261, code +0.340, ptb -0.010. dolma-v1_5 failed to load.
Files: evals_dense224*.json/log, evals_pk4m.json/log, g4r_*.log.
