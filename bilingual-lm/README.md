# A 52M-weight English and Turkish language model trained from scratch

From August to October 2026 I wrote the training code, put together the training text and trained one version of this model after another.

It has 52,125,696 weights.
Its last run read 7.8 billion tokens (word pieces drawn from a list of 32,000) once, then 1.6 billion more while the updates shrank to zero.

With the earlier runs its weights came from, that is about 48 billion tokens.
The work is paused, and the end of this file lists what is still open.

The weights are at [eyupcanakman/bilingual-lm-52m](https://huggingface.co/eyupcanakman/bilingual-lm-52m), for non-commercial use (CC BY-NC 4.0).

The score is called loss and is measured in nats per character.
It takes the probability the model gave to the text that really came next, applies the natural logarithm, flips the sign and divides by the number of characters.
So lower is better.

## Results

The model is a stack of blocks, which are layers of the same design.
In each block, attention lets a position (a token's place in the text) take information from earlier ones, and an MLP (a small two-layer network) then works on each position.

The embedding table holds one row of numbers for each token, and softmax turns a list of scores into probabilities.

Test text is 53 English and 56 Turkish Wikipedia articles created between September 5 and October 5, 2026, 200,000 characters per language.
My model reads windows of 256 tokens, and the other models get windows with the same number of characters.

| Model | Weights | English | Turkish |
|---|---:|---:|---:|
| SmolLM2-360M | 361.8M | 0.664 | 1.014 |
| pythia-410m | 405.3M | 0.677 | 0.923 |
| Qwen2.5-0.5B | 494.0M | 0.680 | 0.823 |
| SmolLM2-135M | 134.5M | 0.723 | 1.197 |
| gpt2-medium | 354.8M | 0.735 | 1.525 |
| pythia-160m | 162.3M | 0.770 | 1.140 |
| GPT-2 | 124.4M | 0.802 | 1.697 |
| mine, last version | 52.1M | 0.834 | 0.613 |
| pythia-70m | 70.4M | 0.867 | 1.328 |
| pythia-14m | 14.1M | 1.021 | 1.669 |
| TinyStories-33M | 68.5M | 2.231 | 5.016 |

None of these references was built mainly for Turkish, and I did not compare against one that was.
My training text also held a large share of Turkish Wikipedia, all older than the test articles.

I used the test articles to choose between my own later versions, so for my models they are no longer an untouched test.

| Test, before and after the last training run | Before | After |
|---|---:|---:|
| Country facts, English, pick 1 of 10 | 55.9% | 60.4% |
| Country facts, Turkish | 48.9% | 52.8% |
| Facts held out of the templated sentences, English | 25.1% | 33.9% |
| Facts held out of the templated sentences, Turkish | 20.8% | 32.2% |
| Translation English to Turkish, chrF (0 to 100) | 31.6 | 39.6 |
| Translation Turkish to English, chrF | 32.3 | 38.8 |
| Puzzles with worked steps, mean of 16 kinds | 0.5% | 53.2% |
| Arithmetic, 400 held-out problems | 91.2% | 87.2% |

The older model had never seen the puzzle format and was tested on 25 problems per kind.
The newer one was tested on up to 100.

The newer model was trained on 119M tokens of puzzles from the same generator, with the test problems kept apart.
chrF counts short character sequences shared with one reference translation.

## Samples

These are unedited outputs of the last version on held-out arithmetic problems, copied from `logs/c6_eval_2026-10-13/arith_c6.txt`.
It always took the most likely token.
I picked one right and one wrong answer per language.
In Turkish, "Soru" means question, "Çözüm" solution, "Cevap" answer and "kalan" remainder.

English, right

```
Question: What is 13 × 27?
Solution:
13 × 7 = 91
13 × 20 = 260
91 + 260 = 351
Answer: 351
```

English, wrong (the true answer is 3506)

```
Question: What is 23167 - 19661?
Solution:
In 23167 - 19661, what do we add to 19661 to get 23167? 19661 + 1400 = 23167.
Answer: 1400
```

Turkish, right

```
Soru: 73644 - 2 kaçtır?
Çözüm:
73644 - 2 işleminde 2 sayısına ne eklersek 73644 olur? 2 + 73642 = 73644.
Cevap: 73642
```

Turkish, wrong (the true answer is 87, remainder 4)

```
Soru: 613 ÷ 7 kaçtır?
Çözüm:
7 × 86 = 602
613 - 602 = 11
Cevap: 86 kalan 11
```

## What I found

Switching from characters to tokens was the big step, from 0.574 down to 0.469 on the same validation text (text kept aside for scoring).

For a while two runs that differed only in their random seed (the number that starts a run's random choices) seemed to settle the noise at 0.0003, until five seeds spread over 0.0023.

Among models of one size, near 39.7M weights, loss improved from 9 to 20 blocks.
The gaps among 18 to 28 blocks are within what chance can produce.
These are single runs, except 9 blocks, which is a mean of two.
A second seed showed that 20 blocks buys almost nothing at equal training time.

One long run diverged (its loss shot up) three times.
It finished after I rescaled each row to a standard size just before the output scores, keeping a halved learning rate and two earlier limits.

Restarting a finished model cost about 0.010 in English loss even with small updates (a low learning rate), on both new and old data.
Those two short runs also added new extra heads, and much longer training later won the loss back.

I also tried three extra heads that guess tokens further ahead.
I dropped them because they did not help the main output and made each step 1.89 times slower.

My output scores also drifted up near 320, where bf16, the 16-bit number format I trained in, can only hold every second whole number, so the training loss was wrong until I added a z-loss, a small penalty that pulls the scores back toward zero.

Arithmetic fell in the last run.
My untested explanation is that the final low-learning-rate stretch held 32M arithmetic tokens instead of 566M.
Dropping the extra heads is a second possible cause.

English and Turkish share internal directions in the early blocks.

Newly taught facts crossed languages far more often when the name was spelled the same in both (58 to 73%) than when it differed (8 to 30%, where guessing gives 10%).

The matching names were invented cities and the differing ones real, so spelling is not the only difference.
The scripts for that test were kept in a temporary folder and are lost.

A side branch read text as raw bits and predicted the next byte, all eight bits of it, with yes-or-no outputs.
Its best version reached 1.549 nats per character and is paused.

## The model

There are eight blocks, and each keeps one row of 512 numbers for every position.

To build that row, it takes the current token and the three before it from the embedding table and combines them.

A block first mixes each position with the two before it, then runs attention.
There are four copies of attention side by side, called heads.

In attention, matrices A, B and C make three small rows per position.
A position's A row is multiplied with the B row of each position up to its own and summed, softmax turns those scores into weights, and the output is the weighted sum of the C rows.

The MLP that ends the block is a gated one (SwiGLU, 2,560 wide).

After the last block, each position's row is normalised and multiplied with the embedding table again to score all 32,000 tokens.

## Checks not run

I compared against no Turkish-specific baseline model.
I never scored the final model with 1,024-token windows.
The corrected country fact scores exist only in the plan notes (`logs/corpus6_plan.md`).
The knowledge-sharing numbers between English and Turkish come from session notes, because their scripts are gone.

## Layout

```
model/        trainer, checkpoint loader and tokenizer builders
data/         downloaders, corpus builders, quality cut, puzzle and fact generators
eval/         fresh-text scoring, fact, translation, puzzle and arithmetic tests
decode/       generation that checks the extra heads' guesses and reuses earlier work
bit_model/    the byte and bit side branch
cloud/        the queue file with the exact flags of each cloud run, and the session setup
tests/        unit tests
stats/        corpus build statistics and the held-out facts
logs/         training logs, evaluation outputs and notes behind the numbers
```

The files import each other as if they sat in one folder.

## Reproduce

The training text is not included, so a full rerun means downloading the sources first.
Put the code folders in one working directory.

```
mkdir -p work
cp model/*.py data/*.py data/*.json eval/*.py decode/*.py bit_model/*.py tests/*.py work/
cd work
python dl_corpus4.py && python build_corpus4.py
python gen_phase2.py && python build_tok4.py
python dl_corpus5.py && python build_corpus5.py && python build_tok5.py
python build_corpus6_parallel.py && python build_corpus6_prose.py
python build_corpus6_topic.py && python clean_corpus6.py
python build_corpus6.py && python build_tok6.py
```

corpus6 also needs the Wikidata, KELM, puzzle and quality-cut steps (`fetch_wikidata_facts.py`, `gen_wikidata_facts.py`, `gen_kelm.py`, `gen_puzzles.py`, the `qc_*.py` files).
Run these before `build_corpus6.py`.

The quality cut dropped the weakest 500M tokens of documents.
Its grades came from language model sessions and are not included, so it cannot be repeated exactly.
Several sources must be downloaded by hand, and I have not rerun this chain from a clean machine.

The exact training command of each cloud run of this project is in `cloud/g4_queue.py`.
The session-handling scripts are not included.

## What it ran on

Almost all training ran on a Colab G4 (RTX PRO 6000 Blackwell).
The four-pass run took about 25 GPU hours and 223 compute units.

A Mac with an Apple M5 Pro built the data and ran the tests.
Kaggle held the data, checkpoints and logs.
A100, Modal, Lightning and vast.ai were used for short runs and probes.

Sessions were lost often, and one night the compute units ran out with two runs unfinished.

## Data

No training text is included.

I filtered for writing quality, never for topic, so the model also saw real prose on sex education, relationships and gambling, in both languages.
That topic part is about 7M tokens, filtered for spam and for any sign of minors.

| Source | Licence as listed |
|---|---|
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [FineWeb2-HQ](https://huggingface.co/datasets/epfml/FineWeb2-HQ), [FinePDFs-edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu), [FinePhrase](https://huggingface.co/datasets/HuggingFaceFW/finephrase) | ODC-BY |
| [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath), [Cosmopedia](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus), [python-edu](https://huggingface.co/datasets/Avelina/python-edu-cleaned), [Turkish synthetic corpus](https://huggingface.co/datasets/cturan/turkish-synthetic-corpus) | ODC-BY |
| [DCLM baseline](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0), [Cosmos Turkish](https://huggingface.co/datasets/ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0), [SODA](https://huggingface.co/datasets/allenai/soda) | CC BY 4.0 |
| [PG19](https://huggingface.co/datasets/emozilla/pg19), [BILGE Synthetic Web](https://huggingface.co/datasets/BILGEM-AI/BILGE-Synthetic-Web) | Apache 2.0 |
| [AkademikDerlem](https://huggingface.co/datasets/turkish-nlp-suite/AkademikDerlem), [OzenliDerlem](https://huggingface.co/datasets/turkish-nlp-suite/OzenliDerlem), [Havadis](https://huggingface.co/datasets/turkish-nlp-suite/Havadis), [ForumSohbetleri](https://huggingface.co/datasets/turkish-nlp-suite/ForumSohbetleri) | CC BY-SA 4.0 |
| [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | CC BY-SA and GFDL |
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), [TinyStories Turkish](https://huggingface.co/datasets/esat-krky/TinyStories_Turkish) | CDLA-Sharing 1.0 |
| [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories) | MIT |
| [Turkish court decisions](https://huggingface.co/datasets/mrfg/turkish-court-decisions) | CC0 |
| [CCNews](https://huggingface.co/datasets/stanford-oval/ccnews), [Common Pile Stack Exchange](https://huggingface.co/datasets/common-pile/stackexchange) | no single licence tag on the dataset page |
| [OPUS](https://opus.nlpl.eu/) (OpenSubtitles, TED2020, NLLB, Wikimedia and three smaller sets) | mixed, TED2020 is CC BY-NC-ND and OpenSubtitles has no formal licence |
| Literotica stories, part of the adult prose | none stated |
| [KELM](https://github.com/google-research-datasets/KELM-corpus) | CC BY-SA 2.0 |
| [Wikidata](https://www.wikidata.org/), used for fact sentences and `stats/heldout_facts.jsonl` | CC0 |
| [Evrim Ağacı](https://evrimagaci.org/) articles | cleared by the owner for training, not redistributed |

Prior work used in the model includes [RoPE](https://arxiv.org/abs/2104.09864), [SwiGLU](https://arxiv.org/abs/2002.05202), [tied embeddings](https://arxiv.org/abs/1608.05859), [score normalisation](https://arxiv.org/abs/2010.04245), [value residual](https://arxiv.org/abs/2410.17897), [z-loss](https://arxiv.org/abs/2204.02311), [chained prediction heads](https://arxiv.org/abs/2412.19437), [speculative decoding](https://arxiv.org/abs/2211.17192), the short position mixing of [Mamba](https://arxiv.org/abs/2312.00752) and the random token splitting of [StochasTok](https://arxiv.org/abs/2506.01687).

## Open questions

The arithmetic test with about 10% arithmetic in the finishing run has not been run.
Adding a ninth block, writing more phrasings for each fact and pairing English and Turkish spellings are untested ideas.

## Credit

The project was directed by Eyüp Can Akman, and the code and experiments were done with Claude Code.

The code is under the MIT licence and the weights under CC BY-NC 4.0.
Data sources keep their own licences.
