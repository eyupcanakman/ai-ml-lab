# ai-ml-lab

Everything from learning machine learning by building it, with the models, data pipelines, tests, results and the problems along the way.
One folder per project, each with its own README.
The write-ups are at https://lab.eyupcanakman.com/.

| Folder | Project | Write-up |
|---|---|---|
| [`expert-tokens/`](expert-tokens/) | A small model on the device and tiny experts on a server beat dense models that use as many weights per token, on TinyStories, an unfinished experiment | [lab.eyupcanakman.com/experts](https://lab.eyupcanakman.com/experts/) |
| [`esp32/`](esp32/) | A 33.8M-parameter language model on a plain ESP32 at 29 tokens per second, with 222K on the chip and 33.5M of experts over WiFi | [lab.eyupcanakman.com/esp32llm](https://lab.eyupcanakman.com/esp32llm/) |

More projects are added as their write-ups are finished.

I chose the projects and the ideas and directed the work.
The code, the experiments and the write-ups were done with Claude Code, with Gemini as a second reviewer.

Code: MIT licence.
Datasets keep their own licences.
This repository holds the scripts that build them, not the data, except where the source licence clearly allows redistribution.
Model weights are published on Hugging Face.
