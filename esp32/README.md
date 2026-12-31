# A 33.7M-parameter language model on a plain ESP32, with 189K on the chip and 33.5M of experts over WiFi

This is a TinyStories model for the basic ESP32-WROOM-32, a chip with 4 MB of flash and no PSRAM.
It holds 189,124 parameters itself, while another 33,554,432 sit on a server on the same home WiFi as 262,144 one-unit experts (each a single hidden neuron).

For every word piece the chip picks 256 experts, asks for them in one round trip (four small requests sent back to back) and does all the math on their stored numbers (their rows) itself. The server only looks the rows up, and each word piece ends up using 221,892 parameters.

The write-up and the browser demo share one page at https://lab.eyupcanakman.com/esp32llm/

| Model | On the chip | Loss | Board int8 | Board fp32 |
|---|---:|---:|---:|---:|
| stories260K, in this firmware | 260K | 1.303 | 28.04 tok/s | 16.77 tok/s |
| our dense model, about twice the size of stories260K | 557K | 1.116 | 15.75 tok/s | |
| this model (4 expert layers x 64 per token, one round trip) | 189K | 0.835 float, 0.845 board | 29.05 tok/s | 18.12 tok/s |

Loss is per word piece from a 512-piece vocabulary over all 72,839 windows of the validation file (llama2.c's shard 0), and each prediction sees the last 128 word pieces.
The board figure includes the chip's smaller number formats.

Board speeds in the table are means of five alternating 256-token rounds on a night-time network, and every run wrote exactly the reference tokens.
A daytime rerun on December 31 gave 27.58 tok/s with int8 weights against 28.04 for stories260K, and 18.01 with fp32 weights against 16.77.
So the fp32 lead held, and int8 is a tie that depends on the WiFi.
The night numbers are in `NOTEBOOK.md`, and the raw serial logs of the rerun are in `logs/board/2026-12-31/`.
The expert model keeps its attention cache in bfloat16 and stories260K keeps fp32.

On the chip the attention cache takes 80 KB of RAM and the int8 model file is 253 KB (801 KB with fp32 weights).
The server's bank is 17.8 MB. There is no GGUF or llama.cpp support.

This is the start of the text the board has to write with greedy sampling (always the most likely piece) after "Once upon a time".

> Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, scary dog. She was scared and didn't know what to do.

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
| `logs/` | training logs, eval lines and watcher logs of most runs. `logs/board/2026-12-31/` has the raw serial logs of the speed rerun, and `logs/board/next_model_network_error.txt` is a failed run of the next, larger model |
| `NOTEBOOK.md` | the working notebook kept during the project |

## Reproduce

You need Python with `torch`, `numpy` and `sentencepiece`, plus ESP-IDF 5.5 for the board.
Run these from this folder to get the data and the tokenizer, train and export.

```
mkdir -p data/raw/shards data/ref
curl -L -o data/raw/all.tar.gz https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories_all_data.tar.gz
tar -xzf data/raw/all.tar.gz -C data/raw/shards
curl -L -o data/ref/tok512.model https://huggingface.co/eyupcanakman/esp32-experts-33m/resolve/main/tok512.model
curl -L -o data/ref/tok512.bin https://huggingface.co/eyupcanakman/esp32-experts-33m/resolve/main/tok512.bin   # the same tokenizer, as the export scripts read it
python prep.py                                   # data/tok512/data00.bin ... data49.bin
python train.py train --out runs/g1 --hidden 64 --compile 1 \
  --fetch-layers 1,2,3,4 --fetch-k 64 --route-from 1 --iters 100000      # the final model
FW_ROW_TOKENS=1 FW_ROWS4=1 FW_BANK4_DIR=banks FW_KEYS8=1 FW_KV_BF16=1 \
  FW_OUT=g1.bin python fw_export.py runs/g1/last.pt 256                  # fw/g1.bin and banks/
```

On the board, first store your WiFi name and password with `wifitest`, then build the firmware and write the model file.
Replace `PORT` with the board's serial port, and set `SERVER_IP` in `firmware/main/main.c` to your server's address (for example 192.168.0.100).

```
cd wifitest && idf.py -p PORT flash monitor      # type WIFI, a space, the name, a TAB, the password
cd ../firmware
ESP_NET=1 ESP_NET_UDP=1 idf.py -p PORT build flash
esptool.py --chip esp32 -p PORT write_flash 0x110000 ../fw/g1.bin
idf.py -p PORT monitor
```

On the server, run `ROWBITS=4 BANKDIR=banks python rowsrv_lan.py` from this folder.
Once it's running, the board prints its tokens with a per-token profile, and it also says whether they match the reference.

You can download the weights, firmware files and 4-bit expert banks from https://huggingface.co/eyupcanakman/esp32-experts-33m

## What it ran on

| What | Used for |
|---|---|
| Google Colab, NVIDIA T4 | most training, including the final run (about 186K tokens per second after a restart on a second machine) |
| Google Colab, NVIDIA A100 40 GB | the 10,000-step test run of the next, larger model |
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
