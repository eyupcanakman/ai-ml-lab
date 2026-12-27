# Working notebook, 2026-12-25 to 2026-12-27

This is the log kept while the project ran, lightly edited (network names and addresses removed). Numbers in it are the measured ones; the write-up is at https://lab.eyupcanakman.com/esp32llm/.

## 2026-12-25, overnight

## Main run (single pass, 256 experts per token) finished
Full val at window 128, all 72,839 windows: **0.9869**.
For comparison: dense 520K 1.1157, dense 260K 1.3325, stories260K 1.3028.
Final weights: runs/colab_experts/experts65k_last.pt. Checkpoints from every 5K steps: runs/colab_experts/ckpts/.

## Multi-pass screens (100K schedule, stopped at 10K, val window 128, 2,000 windows)

| passes x experts | 5K | 10K | bytes/token | round trips |
|---|---|---|---|---|
| 1 x 256 (main run) | 1.2237 | 1.1430 | 32 KB | 1 |
| 2 x 128 | 1.1354 | 1.0423 | 32 KB | 2 |
| 2 x 64 | 1.1405 | 1.0451 | 16 KB | 2 |
| 3 x 128 | 1.1111 | 1.0181 | 48 KB | 3 |
| 3 x 64 | 1.1157 | 1.0261 | 24 KB | 3 |
| 4 x 128 | 1.0894 | **0.9914** | 64 KB | 4 |
| 4 x 64 | 1.0983 | 1.0014 | 32 KB | 4 |

All six beat single pass by more than 0.09. More passes help a lot. Going from 64 to 128 experts per pass helps only 0.003 to 0.010.
4x128 at 10K is already about level with the main run at 75K.

## What I did about the winners
- **4 x 128** (best score) continues to 100K on the Colab T4 (esp_t4c) from its Kaggle 10K checkpoint.
  Speed is about 109K tok/s, so roughly 15 h of compute remain. That may outlast one Colab session.
  The watcher downloads every 5K checkpoint to runs/colab_experts/ckpts/mp4x128_*.
- **4 x 64** continues on Kaggle (kernel esp32-mp4x64-cont). It has the same 32 KB per token as the main run, so it is the fair comparison at equal bandwidth.
  It is capped at 11.2 h of training so Kaggle's 12 h limit cannot drop its output. Output lands in runs/kaggle_cont.

## Tradeoff to decide later
Each extra pass is one more network round trip per token, because each fetch depends on the previous layer.
At 11.1 tok/s the budget is 90 ms per token. Four round trips at a few ms each on home WiFi should fit, but this has not been measured.

## Live updates
- 04:00: 4x128 val at 15K = **0.9474** (2,000 windows). That already beats the main run's final 0.9869. Routing is healthy in all 4 passes: experts used 99 to 100%, top gate at most 0.092, key ratio about 1.3. The 15K checkpoint is downloaded.
- 05:30: 4x128 val 20K 0.9215, 25K 0.9017. Step 28,200, 109K tok/s, no alerts. 4x64 Kaggle kernel still running.
- 07:30: 4x128 val 30K 0.8870, 35K 0.8763, 40K 0.8658. Step 40,000, about 10 h left, no alerts. 4x64 Kaggle still running.
- 08:31: 4x128 val 45K 0.8580, step 46,000, about 9 h left. 4x64 Kaggle still running.
- 11:31: 4x128 val 50K 0.8503, 55K 0.8447, 60K 0.8388. Step 63,600, about 6 h left. 4x64 Kaggle still running.
- 13:49: **4x64 finished on Kaggle: final full val(w128) 0.8276** over all 72,839 windows, all 100K steps done in 11.2 h.
  It uses the same 32 KB per token as the single-pass main run (0.9869), so at equal bandwidth 4 passes win by 0.159. Against dense 520K (1.1157) it wins by 0.288.
  Weights: runs/kaggle_cont/esp32/runs/mp4x64/last.pt. Matched steps 4x128 vs 4x64: 75K 0.8264 vs 0.8396 (128 better by 0.013).
  4x128 on Colab: step 77,000, val 75K 0.8264, about 3.8 h left.

## Real board measurement (2026-12-25 ~17:15)
ESP32-WROOM-32 (D0WD-V3, 240 MHz, flash DIO 80 MHz; QIO does not boot on these modules), 4x64 model, expert rows read from its own flash:
43/43 tokens match the reference, 55.4 ms per token = 17.9 tok/s.
Per token: routing 23.4 ms (42%), attention 11.3, dense feed-forward 9.4, row lookup from flash 4.3, output head 3.6, expert math 3.4.
Chip work without the lookup: 51 ms. With 4 network round trips of 5 ms WiFi + 3.4 ms transfer + 1 ms server: about 89 ms = 11.3 tok/s (network part not yet measured).
Board flash backups: fw/backup/board0001_full_flash.bin, fw/backup/board5_full_flash.bin. Board 5 runs the model firmware; board 0001 needs a replug (USB serial stopped answering after a failed QIO write).

## Same-board comparison incl. ESP32_LLM itself (2026-12-25 ~17:45)
Board: ESP32-D0WD-V3 rev 3.1, flash maker 0xC4, 4 MB. QIO 80 MHz WORKS when flashed the IDF way (bootloader header DIO; the bootloader switches to QIO). The earlier QIO boot loop came from passing --flash_mode qio to esptool by hand.
ESP32_LLM (JosephBiefed1, current main 76d3383, built with IDF 5.5.6 + 2 CMake lines for PlatformIO's src/ layout and -ffast-math): stories260K fp32, 2 cores, ctx 128, 256 tokens, top-p sampling: 16.56 tok/s on our board (README's 11.1 is an older 64/64 version).
Ours, 1 core, int8, QIO, 256 tokens, window 128: stories260K 26.39 tok/s (37.7 ms), dense 520K 15.75 (63.2 ms), experts 4x64 49.6 ms incl 1.3 ms flash lookup -> chip 48.3 ms -> ~11.6 tok/s with 4 round trips at 5 ms WiFi (est.).
48 tokens QIO: stories260K 36.67 tok/s, experts 24.26 (routing 15.6 ms, 38%).

## WiFi and end-to-end on the real board (2026-12-25 ~18:40-19:10)
- 4x128 FINAL full val (w128) 0.8149 (4x64: 0.8276). T4 esp_t4d stopped after the pull.
- Public Colab API works via a Google Cloud project + ADC (colab --auth=adc --public-api). G4 via public API: HTTP 503 (no capacity). Took a T4 instead (esp_t4e), data prep only, nothing training.
- WiFi (2.4 GHz, rssi -48, power save off, Mac row server wired at <LAN address>): ping mean 3.66 ms (median 2.21); 64-row lookup mean 8.54 (median 6.89, p90 14.3); 32 rows 5.70; 128 rows 13.66; bulk 9.4-11.7 Mbit/s. Credentials only in the board's NVS.
- END TO END 4x64 over WiFi (fw/firmware built with ESP_NET=1, 256 tokens): 251/251 tokens match, 0 missing rows; 11.31 / 10.64 / 10.56 tok/s (mean 10.8); network 37-44 ms per token.
- 4x32 chip time 47.0 ms vs 48.3 (routing unchanged 15.2 ms; only expert math halves).
- fp32 bar: our firmware fp32 stories260K 1 core 16.16 tok/s (theirs fp32 2 cores 16.56); int8 26.41.

## One-request firmware and network fixes (2026-12-26)

All runs on board 5 over WiFi, 256 tokens, window 128. Every run below matched the NumPy reference (251/251 tokens, 0 missing rows). The model is the 4x64 checkpoint switched to one-request routing (from block 1) for timing only; it was not trained that way, so its text is not meaningful.

| Step | tok/s (runs) | What changed |
|---|---|---|
| Four trips, start of day | 10.8 mean | earlier measurement |
| One request, TCP, fp32 KV | 8.72 mean (8.93, 8.52, 8.70) | vs four trips 9.46 the same hour; retransmit stalls up to 2 s, 19 KB free RAM |
| + bf16 KV cache | 14.3 mean (13.78, 12.88, 16.17) | free RAM 19 -> 68 KB; four trips 10.9 the same hour |
| + 40 KB TCP window | 16.36, 16.70, 16.73, 13.59 | |
| + int8 subkeys, WiFi/TCP on core 1 | 17.20, 19.67, 18.86 | chip time 47.6 -> 40.9 ms |
| UDP rows with resend | 20.0 mean (21.18, 19.99, 18.91) | TCP the same hour 16.7 mean (19.20, 16.22, 14.74) |

Bars re-measured in the current firmware (same data files): stories260K int8 28.04 tok/s, fp32 16.75 tok/s. The NET build's 1-in-3 boot failure ("out of RAM for the KV cache") is fixed by the bf16 cache.

Bank rows at lower precision, no retraining (val w128, 400 windows): 8-bit 0.8284, 6-bit 0.8290, 5-bit 0.8303, 4-bit 0.8378.

### 4-bit rows, routing, and faster designs (2026-12-26)

- 4-bit rows on the wire (68 bytes instead of 132; +0.009 loss without retraining): 4x64 one-request over UDP 22.28, 21.52, 21.87 tok/s; row wait 2.5 to 4.5 ms per token.
- Grid top-k as a best-first heap over the two sorted lists: 1.23 -> 0.53 ms, same picks and order. An integer subkey dot product was slower on this chip (8.42 vs 6.65 ms) and was dropped.
- Bar profile (stories260K int8): attention 18.60, dense FFN 14.15 (16.4 us per hidden unit), head 2.65, sum 35.41 ms. The 4x64 model's 433-unit layer-0 FFN puts its chip time at 40.1 ms, above the bar with any network.
- Designs timed with untrained weights (UDP, 4-bit rows, subkeys copied into RAM while 32 KB stays free), all 251/251: 4x64 dense 64: 27.96, 28.33 tok/s; 3x64 dense 128: 27.91, 26.96; 4x64 dense 128: 24.69, 27.02. Bar 28.04. Their losses come from the 10K screens running on the T4.

### Goal 1 fp32, untrained weights (2026-12-26)

Board weights fp32 (subkeys included), rows 4-bit on the wire, UDP. Alternating with the fp32 bar in the same hour: expert 4x64 dense 64 18.14, 18.24 tok/s; stories260K fp32 16.77, 16.77. Earlier expert runs 17.56, 18.17. All 251/251. Full training of 4x64 dense 64 (one-request) running on Colab T4 esp_t4h.

### Goal 1 int8 with trained weights (20K-step checkpoint, 2026-12-26)

The 4x64 dense-64 one-request model at 20K steps (val 0.9386) generates the real story on the board, 251/251 against the reference in every run. Subkeys of all four layers now sit in RAM (two in the otherwise unused 32-bit-only IRAM heap, read as words): subkey scoring 5.36 -> 4.12 ms. Five alternating rounds: expert 28.20, 26.22, 26.53, 27.75, 27.92 tok/s (mean 27.32); stories260K int8 28.04 every round. Chip compute is about 31 ms against the bar's 35.4 ms; the remaining gap is waiting for rows (3 to 6 ms per token, varies with the WiFi link).

### Goal 1 with the final weights (2026-12-27, night)

Full run g1_4x64_d64_full: 4 fetch layers x 64 experts, dense 64, all requests sent from block 1 (one request per token), 100K steps on Colab T4. The first VM was lost near step 83K; resumed exactly from the 80K checkpoint on a new T4.

| | val (w128) |
|---|---|
| dense 520K (to beat) | 1.1157 |
| this model, float, all 72,839 windows | **0.8352** |
| board numbers (4-bit rows, int8 keys), 4,000-window paired check | +0.0102 |
| plus int8 board weights | +0.0103 -> about 0.845 on the full set |

Board 5, 256 tokens, window 128, every run 251/251 against the reference, 5 alternating rounds each:

| Variant | expert tok/s | bar (stories260K, our firmware) | |
|---|---|---|---|
| int8 | 29.31, 29.25, 29.07, 29.16, 28.46 (mean 29.05) | 28.04 every round | +3.6% |
| fp32 (board weights fp32, rows 4-bit) | 18.12, 18.08, 18.15, 18.13, 18.10 (mean 18.12) | 16.77 every round | +8.0% |

Caveat for int8: measured at night. The 20K weights went 27.32 mean (daytime) -> 28.30 to 28.72 (same night), so the home WiFi load moves int8 by about 1 tok/s; the gap is all network wait at layer 1 (profile at night: layer-1 wait 0.89 ms/token, row lookup 1.71 ms, chip sum 32.4 ms against the bar's 35.4 ms). fp32 has margin either way. The route-from-0 screen (requests sent before block 0) is the lever for daytime int8.

Route-from-0 screen (4x64 dense 64, all requests sent before block 0, routing from the token embedding): 10K val 1.1295 against 1.0108 for routing from block 1 (5K: 1.2498 vs 1.1153). That is +0.12 at 10K, far more than the int8 speed gap is worth; not run further. The Colab session was stopped after the screen; no GPU is held.
