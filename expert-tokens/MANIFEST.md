# MANIFEST

What is in this folder.

| Path | What it holds |
|---|---|
| `te_*.py`, `test_te.py` | the model, training, evaluation and analysis code, and its CPU tests |
| `build_tables.py` | reads `logs/` and prints the results tables |
| `cloud/` | the job scripts used on rented and Colab GPUs |
| `logs/` | the text logs and result files of every run (`.log`, `.json`, `.txt`, `.md`, `.out`) |

Checkpoints are not included because of their size.
The weights of the final run are on Hugging Face as [eyupcanakman/expert-tokens-4m](https://huggingface.co/eyupcanakman/expert-tokens-4m).
