# A 52M-weight English and Turkish language model trained from scratch

From August to October 2026 I wrote the training code, collected the training text and trained one version of this model after another.

It has 52,125,696 weights.
Its tokens are word pieces drawn from a list of 32,000.
The last run read 7.8 billion of them once and then 1.6 billion more while the updates shrank to zero, which comes to about 48 billion with the earlier runs its weights came from.

I've paused the work, and what's still open is listed at the end of this file.

The weights are at [eyupcanakman/bilingual-lm-52m](https://huggingface.co/eyupcanakman/bilingual-lm-52m), for non-commercial use (CC BY-NC 4.0).

## Run it

The [model card](https://huggingface.co/eyupcanakman/bilingual-lm-52m#load) has a short script that downloads the weights and continues a sentence.
There is no GGUF file and no `transformers` support.

## Scoring

I score it by loss in nats per character, where lower is better.
To get that number I take the natural logarithm of the probability the model gave to the text that really came next and flip its sign before dividing by the number of characters.

## Results

The model is a stack of layers that share one design, and I call them blocks.
Inside each one, attention lets a position (a token's place in the text) take information from earlier positions.
After that an MLP, which is a small two-layer network, works on each position.

For test text I took 53 English and 56 Turkish Wikipedia articles created between September 5 and October 5, 2026, at 200,000 characters per language.
My model reads windows of 256 tokens.
The other models get windows with the same number of characters.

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

None of these references was built mainly for Turkish, so my lead there says little.
I have not scored a Turkish model yet, and I plan to add one.
My training text also held a large share of Turkish Wikipedia, all of it older than the test articles.

The weight counts include the word tables.
Pythia keeps a second table for its output, while my model and GPT-2 reuse one, and the 33M in TinyStories-33M leaves the table out.

One overlap exists.
I fetched fact sentences from Wikidata (a public database of facts) after the test articles appeared, and at least 9 of the 56 Turkish articles have a short fact entry about their subject in the training text.
I found no such case for the English ones.
The model before the last run had none of those sentences and already scored 0.623 in Turkish.

I did use those articles to choose between my own later versions, which means they're no longer an untouched test for my models.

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

The fact tests offer 10 choices, so guessing gets about 10%.
Translation uses 400 sentences in each direction from the WMT news test sets of 2016 to 2018.
My first country fact test fed Turkish prompts wrongly, so the table shows a rerun, noted in `logs/corpus6_plan.md`.

For the puzzles, the older model had never seen the format and got 25 problems per kind, while the newer one was tested on up to 100.
That newer model had trained on 119M tokens of puzzles from the same generator, though I kept the test problems apart.

The chrF score counts short character sequences that a translation shares with one reference translation.

## Samples

Below are unedited outputs of the last version on held-out arithmetic problems, copied from `logs/c6_eval_2026-10-13/arith_c6.txt`, where it always took the most likely token.
I picked one right and one wrong answer per language.
I have not added ordinary prose samples yet.
The Turkish ones use "Soru" for question, "Çözüm" for solution, "Cevap" for answer and "kalan" for remainder.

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

The big step was switching from characters to tokens, which took loss from 0.574 down to 0.469 on the same validation text, which I'd kept aside for scoring.

Knowing how much chance alone moves the loss took me longer.
A random seed is the number that starts a run's random choices.
Two runs that differed only in their seed landed 0.0003 apart, but five seeds later spread over 0.0023.

I also traded MLP width for more blocks while keeping the size near 39.7M weights.
On the story part of my validation text, loss went from 0.4311 with 9 blocks to 0.4278 with 18.
From 18 to 28 blocks the differences were within chance.
A second run of 20 blocks showed that at equal training time it buys almost nothing over 9.

One long run diverged three times, meaning its loss shot up.
It finished once I normalised (rescaled to a standard size) each row of numbers just before the output scores.
That run also kept a halved learning rate and two caps on values that had grown too large.

I tried extra heads, small added blocks that guess tokens further ahead.
Three of them didn't help the main output and made each step 1.89 times slower, so I dropped them.

Restarting a finished model cost about 0.010 in English loss, on both new and old data, even though I kept the learning rate low and the updates small.
Those two short runs also attached three extra heads, so the number includes any effect of that.
Much longer training later won the loss back.

Another problem was that the output scores, one per token, drifted up to around 320.
I trained in bf16, a 16-bit number format that can only hold every second whole number up there.
The training loss was wrong until I added z-loss to pull the scores back toward zero with a small penalty.

Arithmetic fell in the last run.
My explanation, which I haven't tested, is that the final low-learning-rate stretch held 32M arithmetic tokens instead of 566M, and dropping the extra heads is a second possible cause.

English and Turkish partly share what the model learned.
On 390 facts asked in both languages, it was right in Turkish 66% of the time when it was right in English, and 17% when it was wrong in English.

I then trained a copy of the model a little further on birthplaces of invented people, each written in one language only.
With an invented city spelled the same in both languages, it answered in the other language 58 to 73% of the time.
With a city whose name changes, such as Vienna and Viyana, that fell to 8 to 30%, where guessing gives 10%.
The changing names were real cities and the matching ones invented, so spelling is not the only difference.
Each case had 40 questions, and the scripts are lost.

There was also a side branch that works on bytes, the eight-bit units computers store text in, so it needs no list of characters.
It reads the bits of each byte and predicts the bits of the next one.
It is paused, and its best version reached 1.549 nats per character on its own set-aside text.

## The model

Each of the eight blocks keeps one row of 512 numbers for every position.
Every token also has a row of its own in the embedding table, and the model starts a position off by combining the table rows of the current token and the three before it.

A block first mixes each position with the two before it and then runs attention, in four side-by-side copies called heads.

Inside attention, matrices A, B and C make three small rows per position.
Each position's A row is multiplied with the B row of every position up to its own, and summing each product gives a score.

Softmax turns the scores into probabilities.
Those serve as the weights in a sum of the C rows, which is the output.

The block ends with its MLP, which is gated (SwiGLU) and 2,560 wide.
After the last block, each position's row is normalised and multiplied with the embedding table again to score all 32,000 tokens.

## Checks not run

I have not yet compared against a Turkish model, and I never scored the final model with 1,024-token windows.
The rerun of the country fact test is written down in `logs/corpus6_plan.md`, while its saved output still holds the old values.
The scripts for the English and Turkish sharing tests are gone, so those numbers cannot be rerun from this repository.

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
Names of my private datasets are replaced by placeholders such as `<private-dataset>` and `KAGGLE_USER` in the code and logs.

## Reproduce

A full rerun means downloading the sources first, since the training text isn't included.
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
python fetch_wikidata_facts.py && python gen_wikidata_facts.py
python gen_kelm.py && python gen_puzzles.py
python build_corpus6.py && python build_tok6.py
```

`build_corpus6.py` also needs the output of the quality-cut scripts (the `qc_*.py` files).

The quality cut dropped the weakest 500M tokens of documents.
Claude Haiku graded the writing quality of about 30,000 sampled documents, and a small scorer learned from those grades.
I can't include the grades, so that step can't be repeated exactly.
Several sources must be downloaded by hand, and I haven't rerun this chain from a clean machine.

You'll find the exact training command of each cloud run of this project in `cloud/g4_queue.py`.
Apart from `cloud/g4_up.sh`, the scripts that started and watched the cloud sessions are not included.

## What it ran on

I ran almost all the training on a Colab G4 (RTX PRO 6000 Blackwell), where the four-pass run took about 25 GPU hours and 223 compute units.
A Mac with an Apple M5 Pro built the data and ran the tests, and Kaggle held the data and logs along with the checkpoints.

For short runs and probes I used Colab's A100, Modal, Lightning and vast.ai.

Sessions were lost often.
One night the compute units ran out with two runs unfinished.

## Data

No training text is included.

My filter judged writing quality and never removed text for its topic, which is why the model also saw adult fiction, including erotic stories from Literotica, and real prose on sex education, relationships and gambling.
The adult and gambling writing is about 7M tokens, filtered for spam and for any sign of minors.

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
| Literotica stories (erotic fiction) | none stated |
| [KELM](https://github.com/google-research-datasets/KELM-corpus) | CC BY-SA 2.0 |
| [Wikidata](https://www.wikidata.org/), used for fact sentences and `stats/heldout_facts.jsonl` | CC0 |
| [Evrim Ağacı](https://evrimagaci.org/) articles | cleared by the owner for training, not redistributed |

Prior work used in the model includes [RoPE](https://arxiv.org/abs/2104.09864), [SwiGLU](https://arxiv.org/abs/2002.05202), [tied embeddings](https://arxiv.org/abs/1608.05859), [score normalisation](https://arxiv.org/abs/2010.04245), [value residual](https://arxiv.org/abs/2410.17897), [attention without position information](https://arxiv.org/abs/2305.19466), [z-loss](https://arxiv.org/abs/2204.02311), [chained prediction heads](https://arxiv.org/abs/2412.19437), [speculative decoding](https://arxiv.org/abs/2211.17192), the short position mixing of [Mamba](https://arxiv.org/abs/2312.00752) and the random token splitting of [StochasTok](https://arxiv.org/abs/2506.01687).

## Open questions

I haven't run the arithmetic test with about 10% arithmetic in the finishing run.
Adding a ninth block on top of the current eight is still an untested idea.
So are writing more phrasings for each fact and pairing English and Turkish spellings.

## Credit

Eyüp Can Akman directed the project, and the code and experiments were done with Claude Code.

The code is under the MIT licence and the weights under CC BY-NC 4.0.
Data sources keep their own licences.
