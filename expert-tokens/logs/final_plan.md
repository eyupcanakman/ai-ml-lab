# Final 1-epoch run: decision rules (written 2026-12-03 ~02:30, BEFORE the short-test results)

All short tests use the fixed expert-output init (bug fixed 2026-12-03, see reviews/2026-12-03_gemini4carbon_answer.md).
Short tests: 4,000 steps, batch 32 x 256 bytes, first 300M bytes of TinyStories, val = 2,048 windows.

1. Champion structure: two readers + SiLU gate (R2K3) vs attention bank of 32 + SiLU gate (RB32K3), fixed init, pass
   limit 3, 2 seeds each. Lower mean val wins; if within 0.01, prefer R2K3 (lower seed spread, ~0.77 KB/byte fetch).
2. Pass limit for the champion: 6 or 10 only if its 2-seed mean beats pass limit 3 by more than 0.01 AND one epoch of
   the full set fits the remaining Colab budget for the main stack. Otherwise 3.
3. Batch: stays 32 (the sweep showed bigger batches are slower per byte on the G4); batch tests are reported only.
4. Local SGD: reported only (it is the networked-training question, not a final-run setting).
5. EMA: the final run keeps EMA 0.999 and 0.9999 (warmed up); raw vs EMA chosen on the selection set.
6. Large model beside the final: the 100x bank (14,300 MLP + 3,200 attention experts, 13.3M weights) runs alongside
   if its 2-seed mean is within 0.01 of the 270K bank or better; otherwise it is reported and skipped.
7. Dense 270K baseline (te_dense.py, 267,968 weights): trained for 1 epoch alongside as the reference, at its best
   short-test learning rate, whatever the ranking.
8. Final settings: --epoch-sampling (every byte once), steps = one epoch of the full train set minus 5,000 held-out
   selection stories, warmup 200, cosine to 0.1x, k 4 (k 8 only if it is the tested winner), margin 0.02.
   Versions in the champion stack: lr 0.005 seeds 0, 1, 2 and lr 0.003 seed 0 (the reviewer's untested suggestion,
   included as one version). The best version is picked on the selection set and reported on val (all 2,048 windows
   plus a larger 8,192-window pass).
9. Before launch: the short-test results and this plan go to the Gemini reviewer (standing rule); its objections are
   checked against the numbers.
