# Corpus6 and the token-model backlog: plan of record

## Corpus6 (~7.03B tokens + the 0.77B phase-2 set)

```
corpus5  6.03B ──(cut lowest-quality 0.5B)──> 5.53B
                                                + 0.5B refill, same language as the cut
                                                + 1.0B new
                                              = corpus6 ~7.03B
```

| part | tokens | sources | notes |
|---|---|---|---|
| refill | 500M | FineWeb-Edu high score (EN), FineWeb2-HQ + AkademikDerlem (TR) | same language as the cut; all on disk or small downloads |
| translation EN<->TR | 350M | OpenSubtitles v2024 dialogue blocks 200M, NLLB top-scored pairs 100M (margin 1.06-1.16, both sides language-checked), Wikipedia translations 35M, TED2020 talks 15M (DocHPLT dropped 2026-10-12) | sentence/dialogue pairs as "English: ... / Türkçe: ..." (random direction) AND whole-document pairs "English:\n<doc>\n\nTürkçe:\n<doc>" |
| Turkish prose | 300M | AkademikDerlem 100M, FineWeb2-HQ 100M, FinePDFs-edu 50M, OzenliDerlem PopulerBilim/KulturHaritasi/TeknoYazilar 50M | dedup against corpus5 (md5 + prefix hash) |
| puzzles, worked steps, EN + TR | 200M | our own step-printers (Reasoning Gym generators wrapped where useful, Apache-2.0) | rule-following, planning, logic (below) |
| facts | 150M | rest of Turkish Wikipedia ~45M, KELM ~50M, templated Wikidata EN/TR ~55M | many templates per relation; test facts held out |

**Build status (2026-10-12):** translation part DONE, 354.7M tokens
(corpus5 tokenizer, every file fully encoded by count_par_tokens.py):

| source | chars | tokens | included |
|---|---|---|---|
| OpenSubtitles v2024 (restricted) | 692.0M | 200.0M | yes |
| NLLB, margin 1.06-1.16 | 414.4M | 99.5M | yes |
| Wikipedia translations | 147.0M | 40.7M | yes |
| TED2020 (restricted) | 63.0M | 14.4M | yes |
| DocHPLT | 22.0M | 5.2M | NO (on disk, excluded) |

Decided 2026-10-12: DocHPLT DROPPED (what passes its filters reads
machine-translated, 22M chars from 8 of 263 shards); its 100M tokens moved to
OpenSubtitles (150M -> 200M) and NLLB (50M -> 100M). Without the restricted
sources: 140.2M tokens. Measured chars/token is 3.46 for OpenSubtitles (the
4.2 estimate had already put it at 182M). New filter on NLLB and Wikipedia:
drop a pair when one side (>= 40 chars) sits whole inside the other (0.22% /
0.28% of pairs: "Turkish + the English original" glued, or references left
in English). The NLLB top band > 1.16 stays skipped (misaligned). Still in:
~2.5% of NLLB pairs with mismatched numbers. 2026-10-12: spam filter on
NLLB (URLs, phones, calls to action, bonus codes, escort/casino ads, pharma,
injected keywords, ALL-CAPS, stuffing; topics themselves stay per
QUALITY_RUBRIC.md): 2,827 pairs dropped and refilled, NLLB 99.47M tokens.
Topic files (build_corpus6_topic.py, corpus6_txt/topic_*): adult and
gambling prose, EN and TR, see corpus6_txt/build_log_topic.json. 7.46M train tokens (EN 4.93M, TR
2.53M), accepted 2026-10-12 short of the 10M target (clean Turkish text
is scarce; no loosening of the filters).

**Puzzles built (2026-10-11 evening):** gen_puzzles.py, 502M chars
(~200M tokens at 2.51 chars/token), 16 tasks, 2,919 held-out test items.
Small tasks are capped at 3 repeats of their distinct instances (Hanoi
~180, Turkish suffix table ~1,000 attested nouns, knights and knaves
~2,300), so most of the volume sits in the 5 open-ended tasks (sorting,
path-star, digits-first addition, maze, family relations: 86M chars each).
**Decided 2026-10-13:** no task above 40M chars (gen_puzzles.py
--max-task-chars 40e6): 272M chars, ~108M tokens. The ~92M tokens freed go
to the quality-cut refill pools. The puzzle test sets show whether a capped
task loses accuracy; the cap can rise in a later run.

**Facts built (2026-10-13):** Turkish Wikipedia is exhausted (corpus5 took
258,569 of 534,988 articles; the rest are stubs): 5.5M chars, ~1.4M tokens
instead of ~45M. **Decided 2026-10-13: fill the gap with a second
rendering of the Wikidata facts** (gen_wikidata_facts.py --passes 2, other
templates drawn per sentence): EN 212.5M + TR 177.3M chars (~94M tokens),
KELM 215M chars (~50M tokens, gen_kelm.py: held-out facts removed, one
number per subject and relation, no "human being"/sex-or-gender sentences,
subjects with 2+ sentences). Total ~145M tokens. 390 held-out facts in
eval_data/wikidata/heldout_facts.jsonl.

**Quality labels done (2026-10-13):** 410 batches + 7 code batches + 1 redo,
anchors stable. Code excerpted as start/middle/end got grade <= 1 at 56%
(whole code files 7%); relabeled from one contiguous 1,500-char excerpt the
share is ~5%, so the low grades were the excerpt format. In the code-only
batches two prose anchors read one grade higher (contrast effect); the code
labels are kept. qc_scorer.py and qc_score_all.py use the same code excerpt.

Restricted licenses (TED2020: CC BY-NC-ND; OpenSubtitles: no formal licence)
are kept in separately tagged files so a distributable corpus6 can be rebuilt
without them. Left out: CCMatrix (= NLLB), CCAligned, WikiMatrix (noisy),
Tanzil, KDE/GNOME strings. WMT newstest 2016-2018 en-tr is evaluation only.

### Puzzle families (all three, English and Turkish)

- **Rule-following:** reverse, sort, count, Caesar shift, numbers in words,
  sequences, dates, unit conversion, Turkish suffix tables.
- **Planning:** path-star graphs, most-significant-digit-first addition,
  answer first then working, word ladders, Tower of Hanoi, maze paths.
- **Logic:** knights and knaves, syllogisms, family relations, small zebra
  puzzles with a solver trace.

Reason: on the 4-epoch model branch B's excess over head A was 0.10-0.16
nats/char on prose but 0.02 on arithmetic (heads_gap.py), and checked greedy
decoding gave 3.53 tokens per pass on arithmetic vs ~2.1 on prose.

## The 500M quality cut

Signals per corpus5 document (8.1M documents):
1. provider quality score where one exists (FineWeb-Edu, FineWeb2-HQ,
   FinePDFs, DCLM),
2. rule flags (repeated lines/n-grams, short lines, non-letter share, PDF
   debris, language-ID confidence),
3. corpus4-model loss, both tails (NOT the 4-epoch model: it has memorized
   corpus5),
4. LLM labels: Haiku sessions label a stratified 30k-document sample (each
   session < 100k context, ~150 excerpts of <= 1,500 chars; long documents
   judged on start/middle/end excerpts); Sonnet writes the rubric,
   re-labels 10% and settles disagreements; a cheap scorer trained on
   the labels covers all documents; Sonnet reads samples of the bottom 500M
   before anything is cut.

Rules: every source eligible, at most 30% loss per source, each language's
cut refilled from the same language. Phase-2 data and our puzzles are not
judged.

**Decided 2026-10-13:** sources where the scorer cannot rank
documents (5-fold CV AUC for grade <= 1 within the source below 0.65:
tr_court 0.57, code 0.59, en_simplestories 0.60, en_tinystories 0.65,
tr_stories none) skip the cut; there it would remove documents nearly at
random. tr_court's main defect (every wrapped PDF line ended in a blank
line) is fixed instead by clean_corpus6.py rule 5 (rewrap, 7,144 of 7,146
documents changed). Scorer: ridge on excerpt text + metadata + source x
metadata interactions, CV Spearman 0.663, AUC 0.870 on 29,985 labels.

**Sonnet check (2026-10-13):** Sonnet re-labeled a random 2,998 of the sample
(qc_label_sonnet.py, batches s00-s41). Exact agreement with Haiku 0.68,
agreement on "grade <= 1" 0.84; Sonnet is milder overall (<= 1: 20% vs 30%)
and unevenly by source (en_textbooks 21% -> 2%, en_pdfs 44% -> 20%, tr_bilge
49% -> 18%; en_dialogue 11% -> 37%, stricter). The Haiku-trained scorer ranks
Sonnet's labels about as well as Haiku's (out-of-fold AUC 0.866 vs 0.874).
Sonnet labels are not training data; qc_cut.py uses them to set each
source's level (ridge on out-of-fold prediction + source, alpha 30; AUC vs
Sonnet 0.866 -> 0.872). Calibrated cut: 500M tokens, 721,470 docs, EN 323.5M,
TR 176.5M; at the 30% cap: en_phrase, math, tr_forum, tr_cosmos.
Sonnet then read 150 cut documents (token-weighted): 63% rightly cut (spam,
templated en_phrase/en_news, garbled OCR, machine-translated SEO), 37% worth
keeping, concentrated near the threshold (lowest third of scores 20% wrong,
middle 38%, nearest the threshold 52%). Kept at 500M: the 4-epoch model has
seen every corpus5 document four times, every refill document is new, so a
borderline corpus5 document swapped for a fresh one of similar grade is still
a gain.

**Refill (2026-10-13):** pools ranked by the text-only scorer (no metadata
for new documents), best first. TR (decided): half AkademikDerlem,
half unused Turkish FinePDFs-edu (8.06B chars on disk, corpus5 used 2.0B).
EN: the 18 FineWeb-Edu files gave a 375M-token pool for a ~368M need, so 4
more files of the same listing were downloaded (22 files) to keep the
selection. Targets: EN = cut + half the puzzle-freed tokens; TR = cut + the
FineWeb2 prose shortfall (41M) + the other half.

## The corpus6 run

- Start: the 4-epoch model (models/c5_4ep/final), lr 0.0003.
- One epoch: ~238k steps at 32,768 tokens/step. Without branches the step is
  55.1 ms (BRANCH TEST 2026-10-12): ~3.6 G4 hours, ~32 CU (was ~6.9 h / ~61 CU
  with the branches). With the wider MLP: 60.9 ms, ~35 CU.
- Everything spread through the run at its natural share (phase 2,
  translation, puzzles); no late phase.
- NO branches and no drafting (decided 2026-10-12, after the branch test:
  1.89x step time, no gain per step). The 4-epoch checkpoint's mtp.* weights
  are dropped on load (needs a small load path; --init-from refuses them now).
- Split input as EXTRA data: +0.27B tokens of split-input steps on top of the
  7.03B (~7.3B total), interleaved evenly through the run (rule: split
  input, original targets); replaces "split input in the last 3%".
- z-loss 1e-4 on (decided 2026-10-12).
- Learning rate (decided 2026-10-12): flat main line at 0.0003 that never
  decays and is the base for every future epoch, plus a separate cooldown
  branch per epoch (20%, ~48k steps, ~6.5 CU) decaying to 0: that branch is the
  model we judge and use. The flat main line's numbers are not judged.
- Growth (decided 2026-10-13): wider MLP 2048 -> 2560 (`--grow-ff 2560`,
  zero-init new ff2 columns, 52,125,696 params, +10.35% step time). Two-seed
  screen: val -0.0026, EN -0.0018, TR -0.0012, net -0.0014 val at equal time.
  The combo with +1 block tied it at equal time (screen_2026-10-11.txt COMBO);
  the extra block is deferred to a later epoch boundary (rz = 0, same output).
- Quality-cut rubric: QUALITY_RUBRIC.md.
- No parameter cap; every change judged at equal wall clock.

**Built (2026-10-13):** build_corpus6.py -> corpus6_final/ (51 train parts, 47 val cards),
build_tok6.py -> corpus6_data/: **7,781,225,276 train tokens**, 13,108,035 documents in one shuffled
stream (per-part counts in corpus6_data/encode_stats.json; their sum + one separator per part equals the
stream length). Refill landed at en_web 364M, tr_akademik 141M, tr_finepdfs 129M tokens; puzzles 119M;
facts 170M (Wikidata en 59M + tr 47M, KELM 63M, tr Wikipedia rest 1M). Ruler: the 28 corpus5 cards keep
the mean comparable to the 4-epoch model; 19 p2_* cards (17 new p2_c6_*) are reported outside the mean.
Shuffled-pass sampler: 3,799,425 windows = 237,464.06 steps per pass, so `--steps 237463` (plain steps
0..237,463, 1 window unseen). Split input: 0.27B tokens = 8,240 extra steps = `--stochastok-extra 0.0347`
(0.0384 was sized for 7.03B). Cooldown: `--steps 47493 --sampler-pass 1 --seed 1`, init from
`<private-dataset>`/c6_main_s0.pt with its Adam moments and EMA. Queues C6_MAIN, C6_COOL
(kaggle/g4_queue.py); data in a private Kaggle dataset (`KAGGLE_USER/<private-dataset>`).

**Run DONE (2026-10-13):** C6_MAIN 245,703 steps (237,463 plain + 8,240 split input, flat lr 0.0003),
banked to `<private-dataset>`/c6_main_s0.pt; C6_COOL 49,141 steps (47,493 + 1,648, lr 0.0003 -> 0, pass 1
order, seed 1, Adam + EMA carried) banked to `<private-dataset>`/c6_cool_s1.pt. Logs in results/c6_run/.
Ruler@2048 (28 corpus5 cards): 4-epoch start 0.6621, main line end 0.6892 (flat lr; EMA 0.6657), cooldown
end 0.6560 (EMA 0.6558) = -0.0061. Turkish cards gain most (tr_akademik -0.0255, tr_news -0.0200, tr_synthetic
-0.0170); math +0.0106 (30% cut + cleaning), code +0.0027, en_news +0.0011, en_textbooks +0.0007 regress.
tr_court +0.0422 is the CARD: its val text keeps corpus5's PDF line breaks (16.8 paragraph breaks per 1k
chars) while training now sees the rewrapped text (6.2); a rewrapped copy of the card is
corpus6_final/p2_c6_tr_court_rewrap_val.txt (5.1 per 1k), to be scored on both models in the eval step.
New-data cards: Wikidata facts en 0.6809 -> 0.3206, tr 0.7326 -> 0.3066, KELM 0.6860 -> 0.4545, OpenSubtitles
1.1040 -> 0.7582, NLLB 0.6678 -> 0.5678, Turkish prose -0.013 to -0.028, topic cards -0.010 to -0.021.

## Evaluations (built before training, so the start point is scored too)

- fresh English / Turkish text (score_ours_ref.py, existing)
- arithmetic, 400 held-out problems (gen_spec.py --only-arith, existing)
- expanded fact test: a few hundred EN/TR facts from Wikidata held out of the
  templated training facts, plus mLAMA Turkish (CC BY-NC, eval only)
- translation: WMT newstest 2016-2018 en-tr, chrF both directions
- puzzle test sets: held-out instances per task, accuracy

**Eval results (2026-10-13, results/c6_eval_2026-10-13/; 4-epoch model -> corpus6 cooldown model):**
- fresh EN 0.8449 -> 0.8343, fresh TR 0.6232 -> 0.6128 (score_ours_ref.py, window 256)
- tr_court card as stored (PDF line breaks) 0.5111 -> 0.5533; the same text rewrapped 0.4767 -> 0.4544
- country facts (fact_test.py, 10-way) EN 56.8% -> 59.0%, TR 37.3% -> 44.0%.
  CORRECTED 2026-10-14: EN 55.9% -> 60.4%, TR 48.9% -> 52.8%.
  - The old numbers started each prompt at position 0, with no separator and no space.
  - The Turkish templates begin with the country name, so it split into start-of-text pieces ("Av" "ust" "ral" "ya'nın").
  - fact_test.py now puts the separator and a space first.
  - The real gap is ~7 points in both models; corpus6's Turkish gain is +3.9, not +6.7.
  - eval_facts_heldout.py already starts with the separator and is unaffected (spaced: EN 34.1%, TR 31.4%).
- held-out Wikidata facts (eval_facts_heldout.py, 390 facts kept out of every templated sentence, 10-way)
  EN 25.1% -> 33.9%, TR 20.8% -> 32.2%
- WMT newstest en-tr chrF (400 sentences per direction): en->tr 31.6 -> 39.6, tr->en 32.3 -> 38.8
- arithmetic (400 held-out, greedy) 91.2% -> 87.2%, REAL: paired 22 lost / 6 won, exact McNemar p = 0.0037;
  subtraction 94% -> 83% (11 lost, 1 won), division 55% -> 47%; + and word problems unchanged. Likely cause
  (not tested): corpus5 ran its phase-2 set at 50% of the mix in the last 20%, corpus6 spreads it at ~2%.
- puzzles (eval_puzzles.py, greedy, 100 per task): corpus6 mean 53.2%; syllogism 100, knights_knaves 95,
  msd_addition 95, number_words 86, count_letter 80, sort_numbers 76, family 69, path_star 69, maze 61,
  tr_suffixes 35, caesar 29, sequence 24, weekday 14, answer_first 9, reverse_word 9, hanoi 0 (n=18).
  4-epoch baseline (25 per task): 0.5% (never saw the format; msd_addition 8%).
- not run: mLAMA Turkish (not on disk).

**Arithmetic drop analysed (2026-10-14, arith_probe.py on CPU, results/arith_probe_2026-10-14/):** the CPU
re-run reproduces 91.2% (4-epoch) and 87.2% (cooldown); the flat main line alone scores 80.5% (- 80%, x 75%,
/ 38%), so the cooldown already won back 6.7 points from only ~32M arithmetic tokens.
- Lost skill = exact digits in one-shot steps, not format or algorithm. Teacher-forced on 200 subtraction /
  200 division problems, the non-computed solution tokens are unchanged (NLL 0.0001-0.02 in all models);
  the loss rises only on computed digits: subtraction answer 0.037 -> 0.080 (digit accuracy 98.8% -> 96.3%),
  remainder 0.014 -> 0.067, division quotient's first digit 0.147 -> 0.228. Addition and multiplication
  digits are back to the 4-epoch level after the cooldown.
- Wrong subtraction answers: 11 of 15 are off by one digit times a power of ten (borrow / place slips,
  90175 - 70 -> 90005); division adds quotient-off-by-1 cases (3 -> 7) and remainders >= the divisor
  (3 -> 9): the model writes a remainder its own format forbids.
- Number representation intact: the digit rows of the tied matrix barely moved (cosine 0.994-0.997
  4-epoch vs corpus6; period-10 / period-5 / parity Fourier shares 0.39/0.22/0.16 -> 0.37/0.24/0.16).
- Block matrices are a different solution: norms grew ~1.7x (block 3 ff1 21.1 -> 35.6), cosine to the
  4-epoch weights 0.62-0.80; weight decay leaves exp(-0.1 x sum lr) = 0.04% of the 4-epoch weights' direct
  contribution. So parts cannot be swapped: any single block from the 4-epoch model breaks the corpus6
  model (block 7: NLL 115), a 50/50 weight blend breaks both (NLL 21), switching off the new MLP neurons
  breaks it (they hold 41-45% of every ff2 norm). The damage cannot be localised by transplants.
- Cause, best supported: the low-learning-rate phase's data mix. The 4-epoch run's last 20% (lr <= 2.9e-5)
  was 10.4% arithmetic, 566M tokens; the corpus6 cooldown was 2.07%, 32M tokens (17x fewer). Not
  supported: "less arithmetic in the weights' memory": weighting every update by what weight decay leaves of
  it, corpus6's final weights hold MORE arithmetic (2.07% vs 1.55%). What differs is when it was seen.
- Not weighed above (caught 2026-10-14, later): the 4-epoch model trained with the three chained
  prediction heads (--mtp 3); the corpus6 run dropped them (decided 2026-10-12). The branch test
  measured loss only, never arithmetic, so the dropped heads are a second untested candidate. A ~10%
  arithmetic cooldown without heads still separates them one way: full recovery to ~91% clears the
  heads; a partial recovery leaves both open.
- Untested on the Mac by choice (no mid/heavy local runs): the direct test is a cooldown branch from
  c6_main_s0.pt with arithmetic raised to ~10% of the batch (G4).

**Batched decoding (2026-10-13; condition: faster tests only if the results do not change):** batch_decode.py
steps up to 32 sequences together (head A greedy, per-row positions, masked keys); --batch in
eval_puzzles.py / eval_translate.py / gen_spec.py (0 = the one-at-a-time reference). check_batch_decode.py
on the Mac GPU: corpus6 model 116/116 continuations identical, 4-epoch model 115/116 (the one difference
at a top-2 logit gap of 0.0002, float rounding at a tie). Corpus6 puzzles batched: per-task scores
identical to the one-at-a-time run, 2m22s vs 9m54s; arithmetic batched reproduces 91.2% / 87.2%.

## Backlog order

```
local, no cloud:   #3 stop at end of document ─> #4 confidence gate ─> #5 KV cache
G4, small:         #8 data vs re-warm (~5 CU) ─┬─> decides the English cut (#7)
                   #6 stability screen          │
                   untie screen (~10 CU)        ┘
corpus6:           score docs ─> cut 500M ─> add 1.5B ─> tokenize
training:          #2 corpus6 run ─> #7 English gap judged on fresh English
```

#6 stability ideas, each explained from first principles
before code, then two 20k-step arms from the 4-epoch model:
- weight decay on the final-norm gain (today in the no-decay group) + z-loss
- logit cap (re-time with the fused loss on G4)
- Adam beta2 0.95
- attention gate (verify the 2025 Qwen gated-attention paper first)

Untie screen: copy the embedding into a separate output matrix at step 0
(function-preserving), tied vs untied, 20k steps each.

Not now: bigram hash tables (reopened list, needs a long run to judge).

**Quality cut status (2026-10-12):** signals 1-2 and the 30k sample are in corpus6_qc/ (qc_*.py). Signal 3
(corpus4-model loss, every document) is queued on G4 as C5_QCLOSS (qc_loss.py, resumable); afterwards run
qc_table.py then qc_sample.py (redraws the sample with loss strata; nothing labeled yet). Cleaning
(clean_corpus6.py; decided: clean and keep) wrote corpus6_clean/: tr_cosmos -25% chars (pasted bodies) + glued
words split, math -2.9% (repeated blocks), tr_akademik 8,352 cut-off endings trimmed. PDFs (decided
2026-10-13): en_pdfs and tr_finepdfs get a stricter rule 1p, because in PDFs most 25-500-word repeats are the
author's (exam instructions, forms per age group, legal declarations per signer, abstract sentences reused in
the introduction): a copy counts only when back to back with its source or >= 1,000 words; table rows and LaTeX
lines are never removed. Plus rule 4, running headers/footers (copyright/ISSN/DOI stamps, page-numbered running
titles). en_pdfs -0.07% chars (771 docs), tr_finepdfs -0.08% (701 docs). BUILD NOTE: math, tr_akademik,
en_pdfs and tr_finepdfs hold back their file tails for phase 2 by character count; after cleaning, split by
DOCUMENT count: the first `phase1_docs` documents (clean_report.json; from corpus6_qc/index.npz, checked
against encode_stats) are the main part (math 221,831, tr_akademik 273,327, en_pdfs 32,766, tr_finepdfs
42,265), the rest is the phase-2 tail.

**Sampler (decided 2026-10-13):** the corpus6 run uses `--sampler shuffle` (every window once per pass, new order
and offset per pass; the old random sampler covered ~63% of positions per "epoch"). Set `--steps` from the FINAL train
array so the run ends on a pass boundary (the start-up line prints steps per pass; ~222.8k at 7.3B tokens, ~214.5k at
7.03B). Each later epoch passes `--sampler-pass <epoch>` so it does not repeat pass 0's order. The cooldown branch
uses a different `--seed`.
