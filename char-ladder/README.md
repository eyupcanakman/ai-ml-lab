# A character model built one rung at a time, from a count table at 2.29 nats per character to an 8-block attention model at 0.57

A character model reads text one character at a time (spaces and punctuation count too) and gives a probability to every character that could come next.

Between August 10 and 22, 2026, I built a series of them and called each step a rung. The early rungs add a single idea to the model before them, while the later ones change several things at once.

[Write-up](https://lab.eyupcanakman.com/char-ladder/), [weights](https://huggingface.co/eyupcanakman/char-ladder-tinystories).

I score them in nats per character.
That means taking minus the natural logarithm of the probability the model gave the real next character and averaging it over the text.
Lower is better.

A blind guess among the 68 symbols (67 characters and an end-of-story mark) scores 4.22. The later models train on mixed text with 236 different symbols, so they give a score to each of those 236.

The last rungs trained on much more text than the first ones, so the whole drop does not come from design alone.

## The rungs

1. A count table of which character follows which, with 0.01 added to every count.
2. The same table learned by gradient descent, which means nudging its numbers, batch after batch, so the real next characters get more probability.
3. Separate small tables for position and for each earlier character, added together.
4. A hidden layer, an inner list of 256 numbers with the negative ones set to zero.
5. An embedding, one short list of learned numbers per character, shared by every position.
6. The last 16 characters as they are, plus the average of every character in the window so far (those 16 included).
7. Attention, where three learned grids of numbers turn each position in the text into three lists, A, B and C. To score an earlier position, the current position's A list is multiplied by that position's B list number by number, summed and divided by a fixed number. The current position is scored the same way. Softmax (raise the number e to each score, divide by the total) turns the scores into shares, and the C lists are added up in those shares.
8. Blocks of attention plus a small network, stacked.

## Results

Every score here comes from the first 500,000 characters of TinyStories text that I held out from training.
The 17M training characters are the first 90% of the stories in the official TinyStories validation file, and the held-out text is the other 10%.
Guessing each character only from how common it is scores 3.05 on the whole held-out set.
Where I mention seeds, I mean the number that fixes a run's random draws.

| Model, trained on 17M characters of TinyStories | Parameters | Nats per character |
|---|---|---|
| count table, 1 earlier character | 4,624 | 2.2904 |
| learned table, 1 earlier character | 4,624 | 2.2908 |
| added rows, last character and position | 9,248 | 2.2646 |
| added rows, last 2 characters and position | 13,872 | 1.9652 |
| added rows, last 3 characters and position | 18,496 | 1.8658 |
| added rows, last 4 characters and position | 23,120 | 1.8276 |
| count table, 2 earlier characters | 314,432 | 1.6938 |
| hidden layer, 2 earlier characters | 52,548 | 1.6945 |
| count table, 3 earlier characters | 21,381,376 | 1.3025 |
| learned table, 3 earlier characters | 21,381,376 | 1.3047 |
| hidden layer, 4 characters and position | 104,772 | 1.1342 |
| shared features, 4 characters and position | 51,716 | 1.1513 |
| shared features, 8 characters and position, 30,000 steps | 76,292 | 1.0266 |

The models in the next table are bigger and trained on a mix of five sources unless the row says otherwise.
Each nudge is scaled by the learning rate, which warmup raises from near zero over the first 500 steps (a step is one update).

Two parts of the first 4-block model were later removed, and the result is what the table calls the trimmed design.
One was a running memory, a list of 256 numbers updated as the text goes by, and the other was an extra attention step run on the raw character lists before the blocks.

That design also keeps 8 recent characters in place of 16.

The 0.6413 model adds a learned number for each distance between two positions to the attention score.
The trimmed, 6-block and 8-block models use RoPE instead, which rotates pairs of numbers in the first two lists by an angle that depends on the position.

| Model | Training | Parameters | Nats per character |
|---|---|---|---|
| recent characters plus average of earlier ones | 265M characters, stories and Wikipedia | 560,588 | 0.9785 |
| 4 blocks with running memory and warmup | 532M characters, five sources | 2,004,508 | 0.6413 |
| 4 blocks, trimmed design, 2 runs | same | 1,769,036 | 0.6333 |
| 6 blocks, 2 runs | same | 2,560,076 | 0.6107 |
| 8 blocks, learning rate 0.01, 2 runs | same | 3,351,116 | 0.5949 |
| 8 blocks, learning rate 0.005, 2 runs | same | 3,351,116 | 0.5741 |

Where a row says 2 runs, I've averaged them.
At 32 windows of 256 characters per step, a run of 40,000 steps reads about 328 million of the 532 million characters.

## What the measurements showed

A hidden layer with 52,548 numbers, given two earlier characters, scored 1.6945.
The count table for the same two characters scored 1.6938 with 314,432 numbers.

With three earlier characters, 302,494 of the 314,432 table rows never occur in training.

Warmup took the 4-block model from 0.6837 (one run without it) to 0.6413.

The next two comparisons score a different set of positions from the tables above, on older models that do not use RoPE.

Removing the extra attention over raw characters changed almost nothing (0.7393 to 0.7395 on 2 blocks).
Cutting the recent characters handed to the first layer from 16 to 1 cost about 0.1 (0.7393 to 0.8367).

Most rungs are a single run, so small gaps deserve care.
On my Mac, two seeds of the trimmed 4-block design scored 0.6314 and 0.6388, while two seeds of the version that kept the memory, the extra attention and 16 recent characters scored 0.6362 and 0.6382, which I call a tie.
Later I ran pairs of seeds on Kaggle, a service with free machines for running code, and each pair differed by 0.006 to 0.008.

There is also no row with a single attention layer on its own, and I picked learning rates on the held-out text.

I stopped at the 8-block model and switched that same day to word pieces (chunks of text, often several characters long) for my next project.

## Samples

Each model got the words "Once upon a time, " and the same random seed.
These are the first lines only.

```
count table, 1 character
  Once upon a time, wa awishegr ber binn arisex'some goorupoy wang

count table, 3 characters
  Once upon a time, it always, ever find the rubble the whis in the time

hidden layer, 4 characters
  Once upon a time, there was a baby went she kids loud now worked to plane sun

8 blocks
  Once upon a time, there was a bear. He saw all his friends on the tree.
  They all loved to mix treats.
```

## What I learned

When the learned table landed within 0.0003 of the counted one on the full held-out set, I could trust my training loop.

Some ideas I came up with already had names. Sharing a few features per character across positions is the embedding, and my list that keeps and updates information was a gated memory.
Attention took me the longest to understand.

## Layout

| Files | What |
|---|---|
| `prep_*.py` | download and encode the text |
| `count_lm.py`, `build_count_model.py`, `demo_rung0.py`, `demo_packing.py` | the count table |
| `train_bigram.py`, `build_bigram_model.py`, `build_ngram_model.py` | learned tables |
| `build_charpos_model.py`, `build_additive_model.py` | added rows |
| `build_mlp_model.py`, `build_mlp_torch.py`, `demo_adam_3x3x3.py` | hidden layer and embeddings, plus Adam written by hand |
| `build_avg_model.py` | the averaging models, their memory variants and early attention stacks |
| `build_block_model.py` | the final attention model |
| `test_*.py`, `eval_slice.py` | load and score saved models |
| `eval_ladder.py`, `sample_ladder.py` | the re-scoring and samples of December 2026 |
| `runs/`, `logs/` | the night's scripts and the text logs |

## Reproduce

The table and hidden-layer rungs need NumPy, and PyTorch from the shared-feature rung on.

```
python prep_stories.py
python build_count_model.py --order 1
python build_count_model.py --order 2
python build_count_model.py --order 3
python test_count_model.py --model models/count_order2.npz
python build_bigram_model.py
python build_charpos_model.py --lr 150
python build_additive_model.py --ctx 2
python build_additive_model.py --ctx 3
python build_additive_model.py --ctx 4
python build_ngram_model.py --order 3 --lr 6000
python build_mlp_model.py --ctx 2 --no-pos --opt adam --lr 0.03
python build_mlp_model.py --ctx 4 --opt adam --lr 0.03
python build_mlp_torch.py --ctx 4
python build_mlp_torch.py --ctx 8 --steps 30000
```

The averaging model (0.9785) trains on stories and Wikipedia.
Run these before the five-source commands below, because `prep_big.py` is run there again with a larger size.

```
python prep_big.py
python prep_enwik8.py
python prep_merge.py
python build_avg_model.py
```

The blocks train on the five-source mix.

```
python prep_big.py --max-chars 300000000
python prep_enwik8.py
python prep_code.py
python prep_news.py
python prep_books.py
python prep_merge5.py
python build_block_model.py --data merged5_data/char --blocks 8 --lr 0.005 --steps 40000 --seed 0
```

`prep_code.py` collects Python files from your own `.venv`, so the mix will differ from mine.

The command above trains the 8-block model, and `--blocks 4 --lr 0.01` or `--blocks 6 --lr 0.01` gives the smaller trimmed ones.
Long runs on my Mac leaked graphics memory, so there I trained in four chunks of 10,000 steps, using `--start-step`, `--total-steps` and `--init-from` as shown at the top of `build_block_model.py`.

After the five-source preparation, `bash runs/wu40k.sh` trains the 4-block model with memory (0.6413).
The other scripts in `runs/` are kept as a record, and this folder has no script for the part-removal runs.

`eval_ladder.py` and `sample_ladder.py` need the original saved models, which are not in this folder.
The 13 models trained on TinyStories alone are published as [weights](https://huggingface.co/eyupcanakman/char-ladder-tinystories) in the safetensors format, with their own loading snippet.
Those two scripts do not read that format.

## What it ran on

I trained the NumPy rungs on the CPU of my Mac (Apple M5 Pro, 64 GB) and the PyTorch rungs on its GPU, and did the December re-scoring on that CPU too.
The depth and learning-rate runs went to Kaggle's free 2 × T4 machines, where one 8-block run took 4,538 to 5,232 seconds.

## Data

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) is by Ronen Eldan and Yuanzhi Li, shared under [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/).
The mix also used [enwik8](https://mattmahoney.net/dc/textdata.html), [AG News](https://github.com/mhjabreel/CharCnn_Keras), books from [Project Gutenberg](https://www.gutenberg.org/) and Python files from installed packages.
Because the licences differ, none of the text is included here.

## Credit

I directed the project, and the code and experiments were done with Claude Code.

Prior work this stands on includes [TinyStories](https://arxiv.org/abs/2305.07759), [nanoGPT](https://github.com/karpathy/nanoGPT), [Shannon 1951](https://ieeexplore.ieee.org/document/6773263), [Bengio et al. 2003](https://www.jmlr.org/papers/v3/bengio03a.html), [Cho et al. 2014](https://arxiv.org/abs/1406.1078), [Adam](https://arxiv.org/abs/1412.6980), [Vaswani et al. 2017](https://arxiv.org/abs/1706.03762), [RoFormer](https://arxiv.org/abs/2104.09864) and [makemore](https://github.com/karpathy/makemore), which climbs a very similar ladder.

My code and weights are under the [MIT license](../LICENSE).
