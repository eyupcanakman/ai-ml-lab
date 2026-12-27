# A 33.8M-parameter language model on a plain ESP32 at 29 tokens per second, with 222K on the chip and 33.5M of experts over WiFi

This is a TinyStories model for the basic ESP32-WROOM-32, a chip with 4 MB of flash and no PSRAM.
It runs 221,892 numbers itself, while another 33,554,432 sit on a server on the same home WiFi as 262,144 one-unit experts.

For every word piece the chip routes, sends one request for 256 experts and folds their rows into its own math, and all the server does is look those rows up.

The write-up and the browser demo share one page at https://lab.eyupcanakman.com/esp32llm/

| Model, TinyStories val, window 128 | On the chip | Loss | Board int8 | Board fp32 |
|---|---:|---:|---:|---:|
| stories260K, in this firmware | 260K | 1.303 | 28.04 tok/s | 16.77 tok/s |
| our dense model, twice the size | 557K | 1.116 | 15.75 tok/s | |
| this model (4 expert layers x 64 per token, one request) | 222K | 0.845 | 29.05 tok/s | 18.12 tok/s |

Loss is per word piece from a 512-piece vocabulary, measured over all 72,839 validation windows.
The 0.845 already includes the board's number formats (the float model scores 0.835).

Board speeds are means of five alternating 256-token rounds, and every board run wrote exactly the reference tokens.

## Layout

| Path | What it is |
|---|---|
| `prep.py` | tokenizes TinyStories with the llama2.c 512-piece tokenizer into 50 shards (shard 0 = validation) |
| `llama.py` | the model, built from llama2.c-style blocks plus `FetchFFN`, a product-key expert bank (cosine routing, learned temperature) |
| `train.py` | training and evaluation (every design in the write-up is a set of its flags) |
| `fw_ref.py` | NumPy reference of exactly what the firmware computes, one token at a time |
| `fw_export.py` | writes the firmware's model file and the server's expert banks (int8 or fp32 weights, 4-bit rows) |
| `rowsrv_lan.py` | the row server, which returns stored rows over TCP and UDP and does no arithmetic |
| `firmware/` | ESP-IDF 5.5 project (`main/main.c`): int8 or fp32 inference, routing, UDP fetch with resend, profiling |
| `wifitest/` | stores WiFi credentials in the board's NVS over serial and measures round trips |
| `web_export.py`, `web/` | the browser demo, with device file, banks, JS port (`web/site/esp32llm`), Node check against the reference. `WEB_OUT=dense.bin` exports the dense 557K rival for the side-by-side race |
| `analyze_ckpt.py` | routing health of a checkpoint (expert use, gate sizes, key norms) |
| `cloud/` | Colab and Kaggle launch, resume and watcher scripts used for every run |
| `logs/` | training logs, eval lines and watcher logs of every run, plus a full board run in `logs/board/` |
| `NOTEBOOK.md` | the working notebook kept during the project |

## Reproduce

```
python prep.py                                   # data/tok512/data00.bin ... data49.bin
python train.py train --out runs/g1 --hidden 64 \
  --fetch-layers 1,2,3,4 --fetch-k 64 --route-from 1 --iters 100000      # the final model (209K tok/s on a T4)
FW_ROW_TOKENS=1 FW_ROWS4=1 FW_BANK4_DIR=banks FW_KEYS8=1 FW_KV_BF16=1 \
  FW_OUT=g1.bin python fw_export.py runs/g1/last.pt 256                  # firmware file + 4-bit banks
```

The firmware builds with ESP-IDF 5.5.
Set `SERVER_IP` in `firmware/main/main.c`, then `ESP_NET=1 ESP_NET_UDP=1 idf.py build flash`, write the model file at 0x110000, store WiFi credentials once with `wifitest`, and run `ROWBITS=4 BANKDIR=banks python rowsrv_lan.py` on the server.
Once it's running, the board prints its tokens with a per-token profile, and it also says whether they match the reference.

You can download the weights, firmware files and 4-bit expert banks from https://huggingface.co/eyupcanakman/esp32-experts-33m

## What it ran on

| What | Used for |
|---|---|
| Google Colab, NVIDIA T4 | most training, including the final run (about 209K tokens per second) |
| Google Colab, NVIDIA A100 40 GB | the Goal 2 screening run |
| Kaggle notebooks (free), NVIDIA T4 | the first expert run, the 557K dense baseline, the multi-layer screens, the 4 x 64 run |
| Mac, Apple M5 Pro | no training: data checks, scoring the board formats on CPU, firmware builds, the row server |
| ESP32-WROOM-32 dev boards (two) | every speed number |
| Home WiFi router, 2.4 GHz, 20 MHz | the board-to-server link |
| Wokwi simulator | the first firmware check before the real board |

## Credit

stories260K, the 512-piece tokenizer and the training recipe come from Andrej Karpathy's llama2.c, and TinyStories itself is by Ronen Eldan and Yuanzhi Li.

Product-key memory comes from Lample et al., 2019 (Large Memory Layers with Product Keys).
Using those keys to pick one-unit experts is the PEER layer, which Xu Owen He described in 2024 in "Mixture of A Million Experts".
The first plain-ESP32 baseline was ESP32_LLM by JosephBiefed1.

Eyüp Can Akman directed the project.
The code and experiments were done with Claude Code, and Gemini served as a second reviewer.

MIT licence.
