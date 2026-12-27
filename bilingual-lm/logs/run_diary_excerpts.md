Excerpts from the run diary, copied for the numbers they record.

CHAR CHAPTER CLOSED 2026-08-22: final char champion = 8 blocks, lr 0.005,
mean 0.5741 (best single run 0.5691 at lr 0.0025; 0.0025 vs 0.005 differ by
0.002, inside noise -> U-curve flat there, axis closed). All checkpoints in
models/.

### Rung 6 results bank (nats/CHAR on the same val[:500k] text, 40k, T4)

| run | seed 0 | seed 1 | mean | params |
|---|---|---|---|---|
| TOKBASE (tok2048, 8 blocks, lr 0.005) | 0.4669 | 0.4701 | 0.4685 | 3,888,128 |
| TLR01 (lr 0.01) | 0.4809 | - | | worse, -0.012 |
| TLR0025 (lr 0.0025) | 0.4694 | - | | ties 0.005; lr axis CLOSED at 0.005 |
| TOKBASE s2 / s3 | 0.4685 | 0.4688 | | noise-floor seeds |

TOKEN-ARCH NOISE FLOOR (Kaggle T4, 4 seeds: 0.4669/0.4701/0.4685/0.4688):
mean 0.4686, seed std 0.0013 -- 5-6x TIGHTER than the char arch's 0.0074.
Single paired seeds resolve ~0.003 diffs here; nope-heads' 0.0053 is ~4x
floor.

MLP SHOWDOWN v11 (seed 0, both arms 4.94M par = 6H^2 MLPs):
  relu ff3  0.4556  (-0.0130 vs ff2 baseline: MLP capacity axis is OPEN)
  SwiGLU ff2 0.4350 (-0.0336 vs baseline, -0.0206 vs param-matched relu,
  ~16x floor: CLEANEST ARCHITECTURE WIN IN PROJECT HISTORY)
v12 RESULTS: SWIGLU s1 0.4400 -> mean 0.4375 CONFIRMED. SGNH1 s0 (SwiGLU +
nope-heads) 0.4337 = best absolute number; paired edge over SWIGLU s0 only

- TIE RE-VERIFIED on corpus2: untied C2UNT0 0.5065 vs 0.4815 = -0.025
  (bigger than merged5's -0.020).

## WAVE RESOLVED (2026-08-30 morning): depth wins, and the floor was wrong

22 one-epoch arms across 6 queues, run unattended
through roughly a dozen session deaths. Two findings outrank the knobs.

**1. The one-epoch floor is 0.0023, not 0.0003.** Five champion seeds:
0.4352 / 0.4355 / 0.4360 / 0.4364 / 0.4375, mean **0.43612**, range
0.0023, std 0.0009. The old 0.0003 came from a single lucky-tight pair.
Everything under ~0.002 measured tonight is therefore NOISE, which
retires ff-mult 4.5, q/k 64, slots 2, both lr arms, warmup 2000 and
scalar betas in one stroke.

**2. ~14% of arms return ~0.03 worse for no reason, and do not repeat.**
Three of 22 (q/k 128 seed 1 = 0.4600, warmup 2000 seed 0 = 0.4676,
warmup 100 = 0.4632). All three land in a tight 0.460-0.468 band, well
away from the healthy 0.431-0.438 cluster, so this is a second MODE, not
a tail. Both that have been repeated came back normal (warmup 2000 seed 1
= 0.4364; q/k 128 seed 2 = 0.4338). None of the five champion seeds hit
it. **A single catastrophic-looking arm is not a verdict -- repeat it.**
Detector: the mode is visible at the FIRST eval (step 12,371 reads
0.60-0.66 against a healthy 0.530-0.537), so it can be caught at 25% of
the run rather than 100%.

    arm                    loss      vs ruler    time    net @ equal clock
    9 blocks (2 seeds)     0.43105   -0.00507   +7.7%    -0.00422   WIN
    10 blocks + ff 3.5     0.43080   -0.00532  +11.9%    -0.00402   WIN
    12 blocks + ff 2.5     0.43230   -0.00382  +13.5%    -0.00236
    q/k 128 (2 good)       0.43240   -0.00372  +15.2%    -0.00209
    ff-mult 4.5            0.43340   -0.00272   +4.9%    -0.00217
    q/k 64                 0.43370   -0.00242   +4.0%    -0.00197
    slots 2                0.43550   -0.00062   -1.0%    -0.00062   free 403k
    scalar betas 0.99      0.43570   -0.00042    0.0%    -0.00042
    lr 0.0035 / lr 0.007   0.4349 / 0.4368            both inside the floor
    warmup 2000 (seed 1)   0.43640   +0.00028    0.0%    +0.00028
    wsd decay 0.4          0.44240   +0.00628    0.0%    +0.00628   LOSS
    wsd decay 0.2          0.44870   +0.01258   -0.1%    +0.01258   LOSS
    wsd 0.2 + lr 0.007     0.47840   +0.04228             big loss

**DEPTH IS THE ANSWER TO THE SPARE PARAMETER BUDGET.** All three deeper
configurations beat every other way of spending the same parameters, and
the two best (9 blocks, and 10 blocks with the MLP narrowed to 3.5x) are
tied within the floor at about -0.004 at equal wall clock, roughly twice
the floor. q/k 128 is a real but smaller win that costs twice the time.

CLOSED by this wave: the lr axis (flat both directions under weight
decay, so 0.005 stands), warmup (flat), scalar-group betas (the untested
half of the betas axis: nothing), and the SCHEDULE axis -- WSD is
monotonically worse as the decay fraction shrinks (0.4 better than 0.2),
i.e. it improves as it approaches cosine. Cosine stays. Note the
width-256 era had recorded the schedule axis as FLAT; the no-transfer
rule bites for the fourth time.

### Wave closed 08:17. Final numbers, two seeds each:

    9 blocks           0.4307 / 0.4314  mean 0.43105  57.26ms  net -0.00422
    10 blocks + ff3.5  0.4308 / 0.4311  mean 0.43095  59.62ms  net -0.00385
    9 blocks + slots2  0.4312 (good seed; the other was an anomaly) 56.91ms

The two depth candidates are TIED on loss (0.0001 apart, deep inside the
0.0023 floor). The separator is price: 9 blocks costs +7.7% per step
against +12.1%, so at equal wall clock it leads by 0.0004 -- itself
inside the floor, so the honest claim is **equal and cheaper**, not
better. RECOMMENDED ADOPTION: `--blocks 9` (39,732,864 par, 267,136 under
the cap). Awaiting a decision on adoption, as weight decay did.

slots 2 stacks with depth for free: 9 blocks + slots 2 = 0.4312 against 9
blocks alone at 0.43105, neutral, while freeing 403,200 parameters AND
running 0.6% faster than 9 blocks. Those parameters are the budget for
the NEXT depth step.

### THE ANOMALY MODE IS EARLY-TRAINING INSTABILITY (mechanism found)

**warmup 100 REPRODUCED: 0.4632 / 0.4624.** I had predicted it was the
third anomaly; it is not, it is a real and repeatable +0.0267 regression.
That is the key: shortening warmup lands a run in the SAME 0.460-0.468
band the stochastic anomalies occupy, on demand. So the mode is not a
mystery -- it is early-training instability, and short warmup induces it
deterministically while warmup 500 induces it occasionally. The lr
reaches 0.005 (near the known cliff) in 100 steps and the model takes
damage it never recovers from; the damage saturates around 0.46.

Anomaly ledger, 3 confirmed in ~25 arms (~12%), ALL cleared on repeat:
    q/k 128 seed 1        0.4600  -> seed 2 = 0.4338
    warmup 2000 seed 0    0.4676  -> seed 1 = 0.4364
    9 blocks + slots 2 s0 0.4567  -> seed 1 = 0.4312
Caveat on the "longer warmup is safer" reading: warmup 2000 produced one
of the anomalies itself, so a longer ramp does NOT obviously immunise. Not
tested at enough seeds to say; it would take ~10 arms to move a 12% rate.

CLOSED: warmup axis entirely. 100 is a real loss, 500 is the incumbent,
2000 is neutral. No quality on offer either direction.

### Kaggle free screens: BOTH CANCELLED

Two Kaggle kernels both hit the platform runtime limit and were
cancelled with nothing recoverable (Kaggle only releases kernel output at
completion). 8 free arms lost. Cause: 4 arms x 10k steps on 2 T4s running
fp32 exceeds the limit. **Rule for the free lane: at most 2 arms per
kernel**, i.e. one per T4, and prefer 5k-step screens there.

## RESULTS 2026-08-31: depth's second seed kills the wall-clock case

### 20 blocks: the second seed moved the verdict

    seed 0   0.4269      spread 0.0015, inside the 0.0023 floor
    seed 1   0.4284      no anomaly, the two agree
    mean     0.42765     74.49 ms/step vs the ruler's 57.26 (+30.1%)

                       raw vs ruler    net at equal wall clock
    single seed          -0.00415           -0.00111
    TWO SEEDS            -0.00340           -0.00036

Steps-lever credit at +30.1% is 0.00304 (0.008 per doubling), which eats
almost the whole raw gain. Seed 1 landing 0.0015 above seed 0 was enough
to move this from "small but real" to nothing on the wall-clock
scoreboard. **This is the case for two seeds, stated as cleanly as the
project has ever managed it: the single-seed reading argued for
adoption and was wrong.**

Verdict shape is identical to q/k 128: loss-under-the-40M-cap says adopt
(-0.0034 at 1.5 floor widths, two seeds, consistent), equal-wall-clock
says neutral. NOT ADOPTED pending a policy decision. The hidden cost
that the raw number does not show: 20 blocks taxes EVERY FUTURE SCREEN by
30%, i.e. ~19 arms per wave becomes ~15 at the same CU.

### The embedding seed, unconfounded: answered, and it is a no

                        step 0    final    vs control
    control             2.2298   0.4309         -
    seeded, native      5.4145   0.4646     +0.0337
    seeded, rescaled    2.2181   0.4286     -0.0023

Rescaling to the fresh-init norm swung the result by **0.0360**. The
entire original finding was the magnitude confound, exactly as diagnosed.
What remains is -0.0023 = precisely one floor width at one seed, which
settles nothing on its own.

The question was SPEED, and the criterion was the crossing step. There is
no crossing: the rescaled arm is ahead from step 0. So the same question
in step units -- how much head start does the converged table buy?

    step 16,000   +1,143 steps ahead of the control
    step 24,000   +1,000
    step 32,000     +848
    step 40,000     +656

**The absolute lead SHRINKS.** A seeded start that was compounding would
fan out. This one is being spent. From step 44,000 to the end the gap sits
flat at -0.0023, and at the local slope there (0.0013 per 1,000 steps)
that is ~1,800 steps, about 3.6% -- not the 7% a naive read of "where does
it cross the control's final loss" gives, because the last 1,500 steps of
a cosine decay are nearly horizontal and inflate that measure.

And it was never equal-compute: the table cost an earlier full run.

READING: a converged vocabulary table buys a constant, non-compounding
head start at the noise floor. No usable speed lever. Open question: could a
BETTER pretrained table buy more? The local first-100-steps weight
probe (probe_emb_early.py) is the follow-up that tests the mechanism
rather than the noisy final loss.

### WHY the seeded table does not compound: a local weight probe

Follow-up question: if a converged table helps even slightly, could a BETTER
pretrained table buy more? Tested the mechanism instead of the noisy final
loss. Two 100-step runs on the Mac, identical seed (hence identical window
sequence), the ONLY difference being the starting vocabulary matrix.
Weights captured through the real trainer via `--steps 0 --lr 0`, which
runs a full forward/backward and then applies an update of exactly zero,
so the checkpoint is the true init as this code path built it.
Script: probe_emb_early.py. Group totals sum to 39,732,864 exactly.

    relative movement ||dW||/||W_init|| over 100 steps

    group                  params      fresh    seeded   seeded/fresh
    norms / scalars        58,752    0.02883   0.02547      0.88x
    block matrices     25,338,112    0.16424   0.17651      1.07x
    embedding          14,336,000    0.40336   0.30278      0.75x

    mean cos(row_init, row_100)      0.9248    0.9576
    i.e. mean row rotation            22.4deg   16.7deg

**The block matrices move MORE, not less (1.07x).** The seeded embedding
itself needs 25% less correction and holds its directions better -- so the
table IS closer to a good solution than random -- but the 25.3M parameters
that only ever see the REPRESENTATION it produces do more work, not less.
A converged table is not reducing the network's learning burden.

That is exactly the shape of the loss result: the head start is the
EMBEDDING'S OWN head start (14.3M of 39.7M params begin closer to home =
a constant offset), and it does not transfer to the blocks, which is why
the lead never compounds.

MECHANISM, and it closes the "better table" question: **a converged
embedding is optimal only in the context of the converged blocks it grew
up with.** Handed to a random network the structure is unusable, so
gradients immediately rotate it toward something a random network CAN use
-- 16.7 degrees in 100 steps, 0.2% of training, with only 0.1% of rows
still above 0.99 alignment. A better table would be MORE specialised to
its own network and therefore more wrong for a fresh one, not less. The
ceiling on this lever is the embedding's share of the adaptation work, and
the loss lives in the blocks.

LIMITATION, stated: warmup is 500 steps, so at step 100 the lr is at 20%
of peak. This is the warmup regime. Both arms are identical in that
respect so the comparison is fair, but a 1,000-step version would be
needed to claim the result holds in steady state. NOT RUN.

### Operational notes

The dispatcher declared one session DEAD at 01:34 and requeued the arm. It was
not dead in the useful sense: the arm had FINISHED and banked, and the
session ended normally right after. The relaunch's done-check caught it
("already banked, skipping") and the guard against premature terminal
claims held the slot for three polls before accepting QUEUE_DONE. Cost was
one wasted session setup. Worth knowing: **a session ending right after
its last arm banks is indistinguishable from a preemption, from the
outside.** The done-check is what makes that safe, and it worked.

## DEPTH AT A FIXED BUDGET: the curve, complete (2026-08-30 evening)

Hold the parameter budget at ~39.1-39.9M (matched to the adopted
39,732,864) and trade MLP width for layers. ff-mult is the budget
constraint being satisfied, NOT a second knob; every value is the largest
that fits the cap at that depth. Single seed each, ruler 0.43105 at
57.26 ms/step, floor 0.0023.

    blocks  ff-mult    loss     vs ruler   ms/step   net @ equal clock
         9  4.0       0.43105   +0.00000     57.3      +0.00000
        14  2.375     0.4287    -0.00235     67.2      -0.00050
        16  2.0       0.4475    +0.01645     67.0      ANOMALY, discarded
        18  1.75      0.4278    -0.00325     72.5      -0.00053
        20  1.5       0.4269    -0.00415     74.4      -0.00112   PEAK
        24  1.125     0.4280    -0.00305     80.4      +0.00087
        28  0.9375    0.4279    -0.00315     92.0      +0.00232

**20 blocks is the peak on BOTH scoreboards** -- best raw loss and best
at equal wall clock. The curve is flat from 18 to 28 within about one
floor-width and then only gets more expensive: 28 blocks costs 61% more
per step for nothing.

MECHANISM, visible in the ff-mult column: depth pays until the MLP has to
shrink below roughly the residual width to fit the cap. At 20 blocks
ff-mult is 1.5; at 24 it is 1.125 and at 28 it is 0.9375, where the MLP
has stopped being an expansion at all. That is where the trade stops
working, and it is a more useful statement than "20 is best" because it
predicts where the peak moves if the budget or the width changes.

STATUS: 20 blocks is SINGLE SEED at 1.8 floor-widths -- exactly the size
where one arm is not enough. Needs a second seed before adoption.
d16 is discarded, not plotted: +7.2 floors off a smooth curve between two
arms at ~0.428. Fourth confirmed anomaly, consistent with the ~12% rate.

## THE RESUME DATA BUG (found and fixed 2026-08-29 night)

The most important thing to come out of the evening wave, and it is not a
knob. `torch.manual_seed(args.seed)` runs ONCE at startup and the window
draw pulls from the DEVICE stream, so **a resumed run replayed the window
sequence from index 0.** An arm that died at global step 18,002 then
re-trained on windows it had already seen and never reached the rest of
the epoch.

Three properties make this the worst class of bug we have had:
  - SILENT. The run completes, prints "steady", and banks as a result.
  - It biases the loss the WRONG WAY (less unique data = worse), so a
    contaminated arm reads as "this knob failed", not "this run is void".
  - It only fires after a session death, i.e. exactly when we are least
    inclined to re-examine the number we finally got.

It was created by the mid-run part-banking machinery added earlier the
same day. Part banking made deaths cheap, which made resumes common,
which turned a latent bug into an active one. Machinery that makes
failures cheaper has to be checked for what it makes SILENT.

FIX: before the training loop, replay and discard exactly the draws the
skipped steps would have made, one call per step (identical call shape =
identical generator state; ~0.4 s for an 18k resume). Pinned by
test_resume_rng.py, including a test that the un-fixed path demonstrably
replays from window 0, so the fix cannot be "simplified" away.

CONTAMINATED AND VOIDED (renamed to *.CONTAMINATED_RESUME.log in their
per-queue log datasets so the queue re-runs them):
    dq128_wd_s1   0.4336  (resumed at 18,002)
    blocks9_s1    0.4325  (resumed at 12,001)
    lr007_s0      0.4666  (resumed at 34,002, after TWO deaths)
Calibration of the bias, from the two arms whose clean seed-0 twin exists:
dq 128 read 0.0026 worse than its clean twin, blocks 9 read 0.0018 worse.
Both are several times the one-epoch floor, so the bug is large enough to
flip a verdict. lr007's 0.4666 is far beyond that bias and is probably a
real regression, but it is voided rather than reported.

UNAFFECTED (straight-through, no resume): dq128_wd_s0, blocks9_s0,
lr0035_s0, warmup2000_s0, and every arm from every earlier wave -- part
banking only landed on 2026-08-29, and nothing before it ever resumed.

## MUON: CLOSED END TO END (2026-08-30)

--wd was silently DROPPED on the muon path until today (Muon owns exactly
the block matrices that carry the adopted decay), so Muon's original
screen was measured against a base that no longer exists. Wired decoupled
decay into Muon -- decoupled matters MORE here than in Adam, because Muon
orthogonalises the update, so an L2 term folded into the gradient would be
normalised away and the decay would silently do nothing. Pinned by
test_muon_wd.py. Re-screened on the current 9-block stack:

    AdamW + wd 0.1 (ruler)   0.43105
    Muon wd 0                0.4338    +1.2 floors
    Muon wd 0.1              0.4356    +2.0 floors
    Muon wd 1.2 (theirs)     0.5252   +40.9 floors

Every variant loses to plain AdamW-with-weight-decay, and adding decay
makes Muon monotonically WORSE. Reading: Muon's original -0.0029 and
weight decay were buying the same thing (per-matrix step-size control),
and weight decay is cheaper. **The optimizer axis is now closed end to
end: lr, warmup, schedule, betas, and Muon.**

## 2026-10-05: champion analysis, size-quality position

**The scoreboard number is STORIES ONLY.** Training val/char = first 500k
chars of tok32000_val, which is the stories val card. Reproduced locally:
0.4210. Full stories card = 0.4327 (the 500k prefix is easier). The other
nine domains were never on the scoreboard.

Per-domain, champ80 (full 3M-char cards): stories 0.4327, books 0.9626,
code 0.5101, dialogue 0.4067, math 0.8772, news 0.7639, qa 0.8027,
turkish 0.8740, web 0.7917, wiki 0.7901.

Reference models on the same 200k-char prefix per domain, same protocol
in characters (compare_hf.py: window and skip scaled to our 256/64 tokens
by chars/token). English mean = 9 domains, no turkish:

    model              params   EN mean   all-10
    pythia-14m          14.1M   0.9521    1.0697
    OURS champ80        39.7M   0.7041    0.7186
    pythia-70m          70.4M   0.8058    0.8952
    gpt2               124.4M   0.8006    0.9361
    SmolLM2-135M       134.5M   0.6310    0.7234
    pythia-160m        162.3M   0.7077    0.7839
    gpt2-medium        354.8M   0.7079    0.8326
    SmolLM2-360M       361.8M   0.5665    0.6436
    pythia-410m        405.3M   0.6160    0.6773
    Qwen2.5-0.5B       494.0M   0.5793    0.6342
    TinyStories-33M     68.5M   stories 0.3726 (ours 0.4513), useless elsewhere

Raw rows: results/size_quality_2026-10-05.jsonl. Caveats: our val is
in-distribution for us (same sources as train); theirs may be contaminated
the other way (Pile/web contain wiki, books, code). Training tokens: ours
2.62B; Pythia 300B, SmolLM2-135M 2T, Qwen2.5 18T.

## 2026-10-06: ruler10 adopted as the scoreboard; caveats measured

**New scoreboard `ruler10`** = equal-weight mean of nats/char over the ten
domain cards (first 200k chars each, corpus3_data/ruler10.npz from
build_ruler10.py). The trainer prints it at every eval (`ruler10 ...`
line; auto-found next to --data or next to the script; shipped in
`<private-dataset>`). The old `val/char` (stories, 500k chars) still prints for
continuity. Champion: **ruler10 0.7186**.

Re-scored every surviving checkpoint (results/ruler10_rescore_2026-10-06.txt):

    checkpoint                      old val/char   ruler10
    champ80_9b (champion, 80k)          0.4210      0.7186
    d20_ff15_eq80 (20b, equal clock)    0.4226      0.7200   tie holds
    C3CH80_s1 (old champion, 80k)       0.4332      0.7332
    wd_mat_01 s0 / s1 (8b, 1 epoch)     0.4352/55   0.7357 / 0.7352
    noise_champ_s4 (8b, 1 epoch)        0.4375      0.7361
    slots2_s0 (8b, 1 epoch)             0.4355      0.7359   neutral holds
    d20_ff15_s1 (1 epoch)               0.4284      0.7260
    d28 (1 epoch)                       0.4279      0.7270
    d16 (1 epoch, anomaly arm)          0.4475      0.7488
    blocks9_slots2 / warmup100 (anom.)  0.4567/0.4624  0.7588 / 0.7678

Verdicts all survive; ruler10 deltas run ~1.1-1.2x the stories deltas.
The anomaly mode is worse on EVERY domain (a genuinely worse model, not
stories noise). Three 8-block one-epoch seeds span 0.0009 on ruler10 vs
0.0023 on stories: the floor may be tighter (3 seeds, tentative).
The one-epoch 9-block ruler checkpoints did not survive the bank, so the
one-epoch ruler10 anchor is NOT yet measured.

**Caveats, measured on fresh text** (fetch_fresh.py: Wikipedia articles
created 2026-09-05..10-05, 53 EN / 56 TR, 200k chars each; nobody trained
on them). results/fresh_ctx{1,4}_2026-10-06.jsonl.

    model            wiki val  fresh EN  EN ctx x4 | turk val  fresh TR  TR ctx x4
    OURS champ80      0.8203    0.8490      -      |  0.8489    0.6681      -
    pythia-70m        0.8649    0.8673   0.8329    |  1.7000    1.3282   1.1969
    gpt2              0.8488    0.8021   0.7674    |  2.1555    1.6965   1.6014
    SmolLM2-135M      0.7265    0.7233   0.6812    |  1.5544    1.1969   1.0559
    pythia-160m       0.7621    0.7699   0.7346    |  1.4694    1.1395   1.0340
    Qwen2.5-0.5B      0.6783    0.6802   0.6358    |  1.1283    0.8225   0.7394

1. Their contamination: NOT material (wiki val ~= fresh for every ref).
2. Our in-distribution edge: REAL, ~+0.029 on English wiki-style text
   (part may be format: the scrape drops section headings our training
   text keeps). On fresh English we sit between pythia-70m and gpt2.
3. Context: refs gain ~0.04 (EN) / 0.06-0.15 (TR) at 4x our context; our
   window is 256 tokens. Window 512 was only ever judged on stories.
Turkish: still best of all eleven on fresh Turkish (0.668 vs Qwen 0.823).

## 2026-10-07 .. 10-11: corpus4 long model -> corpus5 + heads -> 4 epochs (summary)
The per-run detail lives in the results files named here; this entry only ties them together.
- **Corpus4 long model** (models/c4_long_final, 512 x 8, window 2048, final norm added on resume):
  fresh EN / TR 0.8407 / 0.6254 at window 256 (results/ours_c4long_ref_2026-10-08.txt). Best English.
- **Corpus5 + 3 chained heads, 1 epoch** (C5_MTP, 207,712 steps, 127 ms/step): beat its
  start on corpus5's own cards, but fresh EN got WORSE (0.8576). Cause: the lr re-warm to 0.0025
  cost +0.107 by 4k steps and recovery tracked the lr decay without returning.
- **Low-lr test** (results/lowlr_2026-10-10.txt): the shock scales with the peak lr (+0.034 / +0.072
  / +0.107 at 0.0003 / 0.001 / 0.0025). Still open: data vs re-warm (the corpus4-data arm never ran).
- **Split input** (fixed rule): split input, original targets, no loss on non-final pieces.
- **4 more epochs** (C5_4EP, results/c5_4ep_final_2026-10-11.txt): 830,848 steps at
  peak lr 0.0003, 104 ms/step, about 25 G4 hours / 223 CU, one session death at ~24 h. Fresh EN / TR
  0.8449 / 0.6232 @256, 0.8073 / 0.5700 @1024: best Turkish of any model, English 0.002-0.004 behind
  corpus4. Final-norm gain 3.78 -> 13.5; seven gradient spikes above 10 that never moved the losses.

## 2026-10-11: decoding, head analysis, facts, corpus6 plan (local, MPS)
- **Unchecked multi-token sampling** (gen_mtp.py): 0.5430 -> 0.7828 nats/char from 1 to 4 tokens per pass.
- **Branch excess** (heads_gap.py, results/heads_gap_c5_4ep_2026-10-11.txt): B's loss minus A's loss one
  position later on the same target is 0.10-0.16 nats/char on every prose source and 0.02 on arithmetic;
  0.25 nats/token even when the fed token was certain.
- **Checked decoding** (spec_decode.py): greedy 1.81 / 2.45 / 3.00 tokens per pass with 2 / 3 / 4 heads,
  identical text 16/16; sampled at 0.8: 1.62 / 2.03 / 2.20. Without loop overhead about 2.07x (greedy,
  4 heads) and 1.56x (sampled, 3 heads). Chosen: sampled, 3 heads.
- **Generation tests** (gen_spec.py): fluent EN/TR, weak facts; arithmetic on 400 held-out problems 89.0%
  sampled vs 91.2% greedy (division 53% / 55%). Two scorer bugs found and fixed before the numbers were final.
- **Facts** (facts_probe.py): mean log P of 15 facts -3.10 (corpus4) -> -3.44 (4 epochs). Not attributable
  to the heads without a heads-off control (not inspected further).
- **#3 done**: generation stops at the end-of-document token.
- **Plan of record:** CORPUS6_PLAN.md. Literature notes for multi-token prediction and corpus6 sources
  are summarized there and in CONCEPTS.md.
- **#4 confidence gate** (gate_sweep.py, results/gate_sweep_c5_4ep_2026-10-11.txt and
  gate_sweep_confirm_c5_4ep_2026-10-11.txt): drafting stops once a branch's own probability of its token is below the
  gate. Priced from component timings: greedy 4 heads 1.70x -> 1.78x at gate 0.2 (3 heads flat ~1.64x); sampled
  (3 seeds x 48 prompts) 4 heads 1.43x -> 1.50x at gate 0.2, a tie with 3 heads ungated (1.49x +-0.02). The
  single-seed sweep had suggested 4 heads + gate beats 3 heads; the confirmation says tie. Branch cost itself
  measured 19-24% of trunk + head A at length 160 between two runs (MPS timing noise).
- **#5 KV cache** (kv_cache.py, kv_bench.py, results/kv_bench_c5_4ep_2026-10-11.txt): same tokens as recomputing
  (15/15); 1 head 1.58x (96-token prompt) and 3.75-4.38x (1,024); with branches 0.6-1.1x at 96 and 1.4-2.6x at
  1,024. Per-op GPU launches dominate at batch 1 on MPS: a cached branch call ~3 ms ~ a cached trunk pass.
- **Screen launched 17:37** (dispatcher: C5_SCR_A, C5_SCR_B, C4_RW). Arms 20k steps,
  weights-only start (--fresh-opt), seed 2. Logit cap arm dropped before launch (logits 18-357 on a ~320 offset;
  cap 30-50 = 7.08 nats/token change). Step 0 diag: 4-epoch model gain |g| 13.49, log Z 324.4; corpus4 model
  |g| 4.04, log Z 20.9: the offset grew during the corpus5 runs.
- **#8 data vs re-warm: ANSWERED** (C4_RW, results/ours_screen_2026-10-11.jsonl). From the corpus4 model, 20k steps
  at lr 0.0003, same flags: corpus4 data -> fresh EN +0.0097 / TR +0.0100; corpus5 data (C5_LR3, 2026-10-10) ->
  EN +0.0101 / TR +0.0042. English pays the same on either data: the cost is the continuation itself (re-warm, fresh
  heads + Adam, phase 2 in the last 20%), not corpus5's English. Corpus5 data is better for Turkish. The 4-epoch
  screen control shows the same cost (+0.0097 EN / +0.0079 TR after 20k steps).
- **Screen done 19:45** (results/screen_2026-10-11.txt): every arm ties the control on fresh text, validation
  and facts at 20k steps. z-loss 1e-4 removes the ~320 logit offset (log Z 324 -> 1.6) at no quality cost after
  one 84.7 gradient spike; final-norm decay shrinks it (-> 246) with a lower gradient median; beta2 0.95 shows
  nothing; gate +2.6% and untie +11.7% time for no gain. About 7 arms x ~6 CU + setups.
- **The logit offset DOES harm training (bf16_logits_check.py, results/bf16_logits_2026-10-11.txt).** The fused
  loss computes logits as h @ W^T in bf16; near 320 bf16 holds only every 2nd value. Per-token training loss error
  vs fp32: corpus4 model 0.017 (KL 0.0003), 4-epoch model 0.415 (KL 0.127; mean loss 3.511 -> 3.634), final-norm
  decay arm 0.210 (KL 0.035), z-loss arm 0.011 (KL 0.0001). Our scoring is fp32 and a 20k screen is dominated by
  the re-warm shock, so the screen could not show it; z-loss removes the distortion completely.
