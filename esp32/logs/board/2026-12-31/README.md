# Speed rerun on December 31, 2026

These are the raw serial logs of five alternating rounds of this model and stories260K on one ESP32-WROOM-32, in int8 and then fp32, in the daytime.
Each run wrote 256 tokens and matched its reference on all 251 generated tokens.
`runs.csv` has one line per run, and the `story_*.txt` files are what each model wrote.

| Weights | This model, mean (range) | stories260K |
|---|---|---|
| int8 | 27.58 tok/s (26.79 to 28.32) | 28.04 tok/s |
| fp32 | 18.01 tok/s (17.97 to 18.06) | 16.77 tok/s |

This model ran with WiFi on, and stories260K ran in a build that never starts WiFi.
The firmware of this model was built after the night-time run of December 27, so the two runs do not use the same binary.
The network name and access point address are masked.
