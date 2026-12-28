# ai-ml-lab

Everything from learning machine learning by building it, with the models, data pipelines, tests, results and the problems along the way.
One folder per project, each with its own README.
The write-ups are at https://lab.eyupcanakman.com/.

| Folder | Project | Write-up |
|---|---|---|
| [`expert-tokens/`](expert-tokens/) | A small model on the device and tiny experts on a server beat dense models that use as many weights per token, on TinyStories, an unfinished experiment | [lab.eyupcanakman.com/experts](https://lab.eyupcanakman.com/experts/) |
| [`esp32/`](esp32/) | A 33.7M-parameter language model on a plain ESP32 at 29 tokens per second, with 189K on the chip and 33.5M of experts over WiFi | [lab.eyupcanakman.com/esp32llm](https://lab.eyupcanakman.com/esp32llm/) |
| [`streamed-experts/`](streamed-experts/) | Cutting a 35B MoE into pieces a device could fetch on demand, compared with a dense 1.7B download | [lab.eyupcanakman.com/streamed-experts](https://lab.eyupcanakman.com/streamed-experts/) |
| [`bilingual-lm/`](bilingual-lm/) | A 52M-weight English and Turkish language model trained from scratch | [lab.eyupcanakman.com/bilingual-lm](https://lab.eyupcanakman.com/bilingual-lm/) |
| [`char-ladder/`](char-ladder/) | A character-level language model built one rung at a time | [lab.eyupcanakman.com/char-ladder](https://lab.eyupcanakman.com/char-ladder/) |
| [`cifar/`](cifar/) | CIFAR-10 classifiers, from a linear model in NumPy to a two-minute ResNet | [lab.eyupcanakman.com/cifar](https://lab.eyupcanakman.com/cifar/) |
| [`images-as-text/`](images-as-text/) | Teaching a small chat model to write pictures as text | [lab.eyupcanakman.com/images-as-text](https://lab.eyupcanakman.com/images-as-text/) |

All projects so far are here.

I chose the projects and the ideas and directed the work.
The code, the experiments and the write-ups were done with Claude Code, with Gemini as a second reviewer.

Code: MIT licence.
Datasets keep their own licences.
This repository holds the scripts that build them, not the data, except where the source licence clearly allows redistribution.
Model weights are published on Hugging Face.
