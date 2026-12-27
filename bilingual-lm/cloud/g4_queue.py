"""Self-contained screen queue for a short-lived Colab CLI VM.

Runs a list of (name, flags, seed) arms sequentially with the adopted fast
stack (--compile --bf16), and after EVERY run banks the log (+ ckpt) to the
Kaggle dataset KAGGLE_USER/<private-dataset-1> so a VM death loses at most the
run in progress. Usage on the VM:
    nohup python /content/g4_queue.py <queue-name> > /content/queue.log 2>&1 &
"""
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time

# corpus3 arms: --data appears twice, argparse keeps the LAST occurrence
C3 = "--data /content/c3/tok32000 --qk-norm --vres"

# The champion measuring stick from 2026-08-27 on: champion width, 4 memory
# slots, one full epoch of corpus3. 49,484 = 1,621,483,304 / (128 * 256).
# ADOPTED 2026-08-29: block-matrix weight decay 0.1
# (two-seed -0.00515 at identical speed, dose curve single-peaked at 0.1).
# The working one-epoch ruler is therefore the wd-0.1 pair: mean 0.43535
# (0.4352 / 0.4355). Pre-adoption arms compared against 0.44050. Old WD
# queues that append their own --wd still win via argparse last-wins.
# ADOPTED 2026-08-30: --blocks 9. Two seeds 0.4307 /
# 0.4314 (mean 0.43105) against the 8-block ruler's 5-seed mean 0.43612,
# = -0.00507 raw and -0.00422 at equal wall clock, ~1.8x the measured
# floor. 39,732,864 params, 267,136 under the cap. Tied on loss with
# 10 blocks + ff-mult 3.5 (0.43095) but +7.7% step time against +12.1%,
# so it is EQUAL AND CHEAPER rather than better. The working one-epoch
# ruler is therefore 0.43105.
EPOCH = (C3 + " --hidden 448 --ff-mult 4 --batch-windows 128"
              " --slots 4 --blocks 9 --steps 49484 --wd 0.1")

S3 = " --data /content/c3s/tok32000"     # document-shuffled corpus3

# the corpus5 continuation run's command (C5_MTP), shared by its variants
C5MTP = (" --data /content/c5/tok32000 --qk-norm --vres"
         " --hidden 512 --ff-mult 4 --slots 4 --blocks 8 --wd 0.1"
         " --win 2048 --batch-windows 16 --steps 207712"
         " --clip 1.0 --log-gnorm --final-norm"
         " --mlp-cap 50 --mlp-cap-blocks 6,7"
         " --lr 0.0025 --warmup 2000"
         " --mix2 /content/c5/phase2_train.npy --mix2-frac 0.5"
         " --mix2-start 0.8 --ruler10 /content/c5/ruler.npz"
         " --eval-wins 256,2048 --eval-every 10000 --ema 0.9998"
         " --mtp 3 --mtp-ff 1.5 --mtp-weight 0.1"
         " --stochastok 0.1 --stochastok-from 0.97"
         " --init-from /content/c5/init_long512.pt")
# low-lr continuation tests: short, no StochasTok, an eval every 5k
C5LOW = " --steps 20000 --stochastok 0 --eval-every 5000"
# 2026-10-11 screens from the 4-epoch model (speed-5 stack, weights only)
SCR = (C5MTP + C5LOW + " --lr 0.0003 --attn-backend cudnn --canon-taps"
       " --liger-accum-fp32 --mtp-one-call --fresh-opt"
       " --init-from /content/init/c5_4ep_s0.pt")
# 2026-10-12 architecture screens (C6_SCR_*): the SCR protocol with the
# corpus6 run's settings, head A only (every --mtp flag removed: the 4-epoch
# model's branches are dropped on load) and z-loss 1e-4
C6SCR = (SCR.replace(" --mtp 3 --mtp-ff 1.5 --mtp-weight 0.1", "")
         .replace(" --mtp-one-call", "") + " --z-loss 1e-4")
assert "--mtp" not in C6SCR
# 2026-10-13: the corpus6 run's command. One pass of corpus6_data at
# 16 x 2048 = 32,768 tokens/step (shuffled-pass sampler: the start-up line
# prints steps per pass; C6_PASS must equal it so the run ends on the pass
# boundary). Speed-5 stack and the C6SCR settings (head A only, weights
# only with fresh Adam + EMA because --grow-ff changes the parameter set).
# corpus6_data: 7,781,225,276 train tokens -> (N - 2048) // 2048 = 3,799,425
# windows = 237,464.06 steps of 16; plain steps 0..237,463 (P + 1 batches)
# cover 3,799,424 windows, 1 window unseen
C6_PASS = 237_463
# split input as EXTRA: 0.27B tokens = 8,240 steps of 32,768, as a fraction
# of the plain steps (0.0384 was sized for the 7.03B estimate)
C6_EXTRA = round(0.27e9 / 32768 / C6_PASS, 4)
C6RUN = (" --data /content/c6/tok32000 --qk-norm --vres"
         " --hidden 512 --ff-mult 4 --slots 4 --blocks 8 --wd 0.1"
         " --win 2048 --batch-windows 16"
         " --clip 1.0 --log-gnorm --final-norm"
         " --mlp-cap 50 --mlp-cap-blocks 6,7"
         " --lr 0.0003 --warmup 2000 --sched wsd --decay-frac 0"
         " --ruler10 /content/c6/ruler.npz"
         " --eval-wins 256,2048 --eval-every 10000 --ema 0.9998"
         " --attn-backend cudnn --canon-taps --liger-accum-fp32 --fresh-opt"
         " --z-loss 1e-4 --grow-ff 2560 --sampler shuffle"
         f" --stochastok 0.1 --stochastok-extra {C6_EXTRA}"
         " --init-from /content/init/c5_4ep_s0.pt")
assert "--mtp" not in C6RUN and "--mix2" not in C6RUN

# from-scratch branch test (C5_MTPX_*): the corpus5 run's shape with the
# speed-5 stack, no init, no phase-2 mix, peak lr 0.005 (the from-scratch
# c4_long value); the arms add their branch / equal-clock flags
MTPX = (" --data /content/c5/tok32000 --qk-norm --vres"
        " --hidden 512 --ff-mult 4 --slots 4 --blocks 8 --wd 0.1"
        " --win 2048 --batch-windows 16 --steps 50000"
        " --clip 1.0 --log-gnorm --final-norm"
        " --mlp-cap 50 --mlp-cap-blocks 6,7"
        " --lr 0.005 --warmup 2000 --ruler10 /content/c5/ruler.npz"
        " --eval-wins 256,2048 --eval-every 10000 --ema 0.9998"
        " --attn-backend cudnn --canon-taps --liger-accum-fp32")
# the C5_LR3 command on corpus4 data (#8), corpus4 model fetched by INIT_PART
C4LOW = (C5MTP + C5LOW + " --lr 0.0003").replace(
    "/content/c5/tok32000", "/content/c4/tok32000").replace(
    "/content/c5/phase2_train.npy", "/content/c4/phase2_train.npy").replace(
    "/content/c5/ruler.npz", "/content/c4/ruler.npz").replace(
    "/content/c5/init_long512.pt", "/content/init/init_long512.pt")

# speed probes on the corpus5 slice (<private-dataset>): the corpus5 run's
# shape and flags, no init, no ruler, one eval at the end
SP5 = (" --data /content/c5/tok32000 --qk-norm --vres --hidden 512"
       " --ff-mult 4 --slots 4 --blocks 8 --wd 0.1 --clip 1.0 --log-gnorm"
       " --final-norm --mlp-cap 50 --mlp-cap-blocks 6,7 --lr 0.0025"
       " --warmup 2000 --mix2 /content/c5/phase2_train.npy --mix2-frac 0.5"
       " --mix2-start 0.8 --ruler10 off --eval-every 100000 --ema 0.9998")
# SP5 + every switch adopted by speed tests 2-4 (2026-10-09)
ADOPT5 = (SP5 + " --win 2048 --batch-windows 16 --mtp 3 --attn-backend cudnn"
          " --canon-taps --liger-accum-fp32 --mtp-one-call")


class Together:
    """Queue entry whose arms run AT THE SAME TIME on the one GPU (idea 8,
    2026-10-09). mps=True starts the MPS daemon first, so the processes'
    kernels can run side by side instead of taking turns in time slices.
    Entry shape: (group name, Together([(arm name, flags), ...], mps), seed)."""

    def __init__(self, arms, mps=False):
        self.arms, self.mps = arms, mps


# 512 x 8 on corpus4 at the screen horizon (the knob batch base)
W512 = (EPOCH + " --data /content/c4/tok32000 --hidden 512 --blocks 8"
        " --steps 9794 --clip 1.0 --ruler10 /content/c4/ruler.npz")

COMBO = " --ff-mult 5 --dq 64"

# the 512x8 long run (C4_LONG512, and its resumed form C4_LONG512_CLAMP)
LONG512 = ("c4_long_512x8", EPOCH + " --data /content/c4/tok32000"
           " --hidden 512 --blocks 8"
           " --steps 519357 --win 2048 --batch-windows 16"
           " --seq-schedule 256:0,512:0.75,1024:0.77,2048:0.80"
           " --clip 1.0 --log-gnorm"
           " --mix2 /content/c4/phase2_train.npy --mix2-frac 0.1"
           " --mix2-start 0.75 --ruler10 /content/c4/ruler.npz"
           " --eval-wins 256,2048 --eval-every 10000"
           " --ema 0.9998", 0)

# W512 at equal wall clock to its own 9,794-step control (51.85 ms/step)
EQC = W512 + " --equal-clock 9794@51.85"


QUEUES = {
    # ---- RETIRED QUEUES (pruned 2026-08-28) ----------------------------
    # Queues A-Z7 ran the corpus2 and early-corpus3 waves at width 256 and
    # 40k steps. Their DEFINITIONS are gone; their RESULTS are all in
    # CLOUD.md, which is the scoreboard. They were pruned because the lane
    # they targeted no longer exists: the width-256 screen was retired on
    # 2026-08-27 and everything is now measured at champion width and one
    # epoch. Recover any of them from git history if ever needed.
    # Pruned: AA, AB, A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Z, Z2, Z3, Z4, Y, Z5, Z6, Z7

    # ---- 2026-08-27: the width-256 screen lane is retired.
    # Everything is measured at champion width from now on, at a horizon of
    # exactly ONE EPOCH. No more screen-to-champion transfer assumption --
    # that assumption is what made the parameter-freeing results misleading
    # (the tied vocab matrix is 57% of the width-256 model but only 39% of
    # the champion, so "frees N params" means different things at each size).
    #
    # ONE EPOCH = 1,621,483,304 corpus tokens / (128 windows x 256 tokens)
    #           = 49,484 steps. For reference: the old 40k pair was 0.81
    #           epochs and the current 80k champion is 1.62 epochs.
    #
    # Champion spec with the adopted 4-slot shrink: width 448, MLP x4,
    # 4 slots, batch 128 -> 37,000,640 params (806,400 below the old
    # champion, 2,999,360 below the 40M cap).
    #
    # These four arms establish the new baseline AND settle Muon at the real
    # size and horizon, which the 40k width-256 comparison could not.
    "EP_ADAM_0": [("epoch_adam", EPOCH, 0)],
    "EP_ADAM_1": [("epoch_adam", EPOCH, 1)],
    "EP_MUON_0": [("epoch_muon", EPOCH + " --muon --muon-lr 0.02", 0)],
    "EP_MUON_1": [("epoch_muon", EPOCH + " --muon --muon-lr 0.02", 1)],

    # ---- 2026-08-28 wave: optimizer groups + matching width. Studies
    # confirmed (BACKLOG A4, A3, B2). Ruler = epoch_adam mean
    # 0.44050. Single seed eliminates; survivors get seed 1.
    # Weight decay on the BLOCK matrices only (tied vocab matrix untouched;
    # its decay is a confidence knob and waits for these to read out).
    "WD": [("wd_mat_001", EPOCH + " --wd 0.01", 0),
           ("wd_mat_01", EPOCH + " --wd 0.1", 0)],
    # Query/key width per head, 32 today. 64 = +920,064 params (37,920,704,
    # measured), 128 = +2,760,192 (39,760,832, still under the 40M cap).
    # Deltas include the qkv bias and qk-norm gains, not just the weights.
    "DQ": [("dq64", EPOCH + " --dq 64", 0),
           ("dq128", EPOCH + " --dq 128", 0)],
    # Adam betas: shorter second-moment memory everywhere (1000 -> 100
    # steps), then their per-group scheme (fast tied matrix + 100-step
    # scalars) with matrices kept at the default pair.
    "BETAS": [("beta2_099", EPOCH + " --betas 0.9 0.99", 0),
              ("betas_group",
               EPOCH + " --betas-embed 0.5 0.95 --betas-scalar 0.9 0.99", 0)],

    # ---- 2026-08-28 relaunch. All three sessions died together mid-arm-2
    # (80+ min lifetime, no ghosts left). Arm-1 results
    # were already banked; these redo ONLY the lost second arms.
    "WD2": [("wd_mat_01", EPOCH + " --wd 0.1", 0)],
    "DQ2": [("dq128", EPOCH + " --dq 128", 0)],
    "BETAS2": [("betas_group",
                EPOCH + " --betas-embed 0.5 0.95 --betas-scalar 0.9 0.99", 0)],

    # ---- Round 3, 2026-08-28 evening: confirms + the rising wd dose curve.
    # Round-2 verdicts (seed 0 vs one-epoch ruler 0.44050): wd 0.1 = 0.4352
    # (-0.0053 at IDENTICAL speed, and better than wd 0.01's 0.4383; both wd
    # arms trailed at mid-run and reversed late -- never mid-run-eliminate a
    # wd arm). dq128 = 0.4371 raw (-0.0034) but 61.26 ms/step (+15%), so
    # roughly wall-clock neutral; betas_group = 0.5892, catastrophic, the
    # fast tied-matrix betas are CLOSED.
    "WD_S1": [("wd_mat_01", EPOCH + " --wd 0.1", 1)],
    "WD3": [("wd_mat_03", EPOCH + " --wd 0.3", 0)],
    "DQ_S1": [("dq128", EPOCH + " --dq 128", 1)],

    # ---- Round 4, 2026-08-28 night. wd 0.1 CONFIRMED two-seed
    # (0.4352 / 0.4355, mean 0.43535, -0.00515 vs ruler at identical
    # speed); wd 0.3 overshoots (0.4430). The peak sits between 0.01 and
    # 0.3, so bracket it at 0.2; and the deferred tied-matrix decay arm now
    # goes in ON TOP of the confirmed matrix wd (cautious dose -- under
    # tying it shrinks every logit).
    "WD_02": [("wd_mat_02", EPOCH + " --wd 0.2", 0)],
    "WD_EMB": [("wd_emb_001", EPOCH + " --wd 0.1 --wd-embed 0.01", 0)],

    # ---- 2026-08-29. Weight decay story complete: dose peak 0.1 (CLOSED),
    # tied-matrix decay 0.01 neutral (-0.0006, inside floor). Next per the
    # the compute plan: sandwich norm at champion spec -- it won two-seed at
    # width 256 (-0.0029) and was never verified at champion width. Runs
    # on the wd-0 base so it compares against the existing ruler 0.44050.
    "SAND": [("sandwich_champ", EPOCH + " --sandwich", 0)],

    # ---- 2026-08-29: fused SwiGLU up+gate matrix
    # (--fuse-ff, the Wqkv trick on the MLP). Math-identical, pinned by
    # test_fuse_ff.py, so this is a pure SPEED probe: 3000 steps at
    # champion spec, both arms on the SAME session/GPU, compare the
    # steady ms/step lines. Quality gate only if the speedup is real.
    "FFSPEED": [("ffspeed_base", EPOCH + " --steps 3000", 0),
                ("ffspeed_fused", EPOCH + " --steps 3000 --fuse-ff", 0)],

    # ---- 2026-08-29: the batch-throughput curve at
    # CHAMPION width, the thread left open when Liger landed (at width 256
    # throughput rose 1.03 -> 1.15 -> 1.23 M tok/s from b128 to b1024).
    # SPEED ONLY: compare tok/s, not loss -- batch is a quality-coupled
    # knob and any quality arm reopens the lr axis. All arms on ONE
    # session/GPU; argparse last-wins overrides EPOCH's batch 128.
    "BSPEED": [("bspeed_128", EPOCH + " --steps 3000", 0),
               ("bspeed_256", EPOCH + " --steps 3000 --batch-windows 256", 0),
               ("bspeed_512", EPOCH + " --steps 3000 --batch-windows 512", 0)],

    # ---- 2026-08-29, the 10k screen lane (all 7 candidates).
    # Elimination-only, early-visible knobs, on the adopted wd-0.1 base.
    # G4 carries the anchors + batch arms; Kaggle T4x2 carries the rest
    # (a Kaggle kernel, its own in-lane anchors). The two ruler
    # seeds measure the UNKNOWN 10k noise floor first. Batch arms run
    # 5,000 steps = EQUAL TOKENS to the 10k batch-128 anchors (night-3
    # rule: batch comparisons at equal tokens, complete schedules).
    "SCREEN10": [("scr10_ruler", EPOCH + " --steps 10000", 0),
                 ("scr10_ruler", EPOCH + " --steps 10000", 1),
                 ("scr10_b256",
                  EPOCH + " --steps 5000 --batch-windows 256", 0),
                 ("scr10_b256_lr7",
                  EPOCH + " --steps 5000 --batch-windows 256 --lr 0.007", 0)],

    # ---- 2026-08-29, after the fp8 study (BACKLOG C1).
    # SPEED FIRST: one session, one GPU, 3000 steps per arm, every arm on
    # the fused ff12 shape so the ONLY difference between them is the
    # number format of the MLP matmuls. rowwise gives each output channel
    # its own scale factor; tensorwise uses a single scale for the whole
    # tensor (cheaper to compute, blunter when one channel is loud). The
    # baseline is fused-without-fp8, not the champion, because +0.7% of
    # the gap belongs to the fusion and would otherwise be miscredited.
    # If the best fp8 arm is under ~5% faster this dies here: no quality
    # arm runs, exactly as the fused-SwiGLU probe was closed.
    # ---- 2026-08-29 evening wave. Three sessions in parallel,
    # one AXIS per session, three one-epoch arms each. All on the adopted
    # wd-0.1 base, so every number compares directly against the working
    # ruler 0.43535.
    #
    # The organising idea of the first two queues: the champion is
    # 37,000,640 parameters and the cap is 40,000,000, so there are
    # 2,999,360 SPARE PARAMETERS and no measurement of the best way to
    # spend them. Three candidates come out nearly parameter-matched,
    # which makes this a real head-to-head rather than three unrelated
    # arms (counts verified locally before launch):
    #     dq 128       39,760,832   +2,760,192   wider matching channel
    #     blocks 9     39,732,864   +2,732,224   one more layer
    #     ff-mult 4.5  39,412,672   +2,412,032   wider MLP
    # and slots 2 asks the opposite question, whether 403,200 parameters
    # can be FREED for the winner without cost.

    # Axis 1: the matching-width curve under the adopted weight decay.
    # dq 128 won two seeds on the pre-wd base but weight decay dominated
    # it and the interaction was never measured; dq 64 fills in the middle
    # of the curve so the shape is known, not guessed.
    # dq128_wd_s0 DONE on G4 before the 21:22 mass death: 0.4310 at 61.26
    # ms/step (-0.00435 vs ruler, +15.2% step time). Left in the list on
    # purpose -- banked_arms() skips it, so the definition stays an honest
    # record of the axis instead of being edited down after every death.
    "MATCH_WIDTH": [("dq128_wd", EPOCH + " --dq 128", 0),
                    ("dq128_wd", EPOCH + " --dq 128", 1),
                    ("dq64_wd", EPOCH + " --dq 64", 0)],

    # Axis 2: where the spare parameter budget should go.
    # blocks9_s0 DONE before the mass death: 0.4307 at 57.39 ms/step
    # (-0.00465 vs ruler, +7.9%) -- the same loss gain as dq 128 for HALF
    # the extra time, so it leads at equal wall clock. Seed 1 is FIRST in
    # the list now: it is the arm to beat and adoption needs two seeds.
    "BUDGET": [("blocks9", EPOCH + " --blocks 9", 1),
               ("blocks9", EPOCH + " --blocks 9", 0),
               ("ffmult45", EPOCH + " --ff-mult 4.5", 0),
               ("slots2", EPOCH + " --slots 2", 0)],

    # Axis 3: the optimizer settings that were chosen BEFORE weight decay
    # was adopted and have never been re-checked under it. Weight decay
    # raises the effective step size (a scale-invariant weight rotates by
    # about sqrt(2*lr*wd) per step), so the best lr has almost certainly
    # moved, most likely DOWN. 0.0035 and 0.007 bracket 0.005 widely: if
    # both are worse, the axis closes with lr 0.005 confirmed at the peak.
    # Warmup 500 dates from the width-256 era and was never swept here.
    # lr0035_s0 DONE before the mass death: 0.4349 at 53.19 ms/step, i.e.
    # -0.00045 vs the ruler = AT the one-epoch floor, no effect. The
    # prediction that weight decay would push the optimum DOWN is not
    # supported. lr 0.007 decides whether the axis closes outright. That
    # arm also doubles as a champion-speed anchor: lr does not change
    # compute, so 53.19 ms/step IS the in-lane champion step time.
    "LR_UNDER_WD": [("lr0035", EPOCH + " --lr 0.0035", 0),
                    ("lr007", EPOCH + " --lr 0.007", 0),
                    ("warmup2000", EPOCH + " --warmup 2000", 0)],

    # ---- 2026-08-30 00:5x, HIGHEST PRIORITY. Two of nine clean one-epoch
    # arms came in ~0.03 worse than their siblings (dq128 seed 1 = 0.4600
    # against seed 0's 0.4310; warmup2000 = 0.4676), and BOTH were already
    # behind at the first eval (step 12,371) and never recovered. That is
    # 60-100x the 0.0003 we had been calling the one-epoch floor -- and
    # that floor was only ever estimated from ONE pair (the wd ruler).
    #
    # If the true distribution has a tail like this, then single-seed
    # elimination is unsafe (a good knob can draw a bad run and look
    # terrible) and several of tonight's verdicts are unreadable. Nothing
    # else is worth running until this is measured, so it goes first.
    #
    # NOISE runs the RULER ITSELF at three fresh seeds: no knob, no
    # confound, just the champion's own one-epoch distribution.
    "NOISE": [("noise_champ", EPOCH, 2),
              ("noise_champ", EPOCH, 3),
              ("noise_champ", EPOCH, 4)],

    # REPEAT re-draws the two anomalies. dq 128 at a THIRD seed says
    # whether that architecture is itself high-variance or seed 1 was an
    # unlucky draw; warmup 2000 at a second seed says whether +0.032 is a
    # real (and surprisingly violent) schedule effect or the same tail.
    "REPEAT": [("dq128_wd", EPOCH + " --dq 128", 2),
               ("warmup2000", EPOCH + " --warmup 2000", 1)],

    # ---- 2026-08-30. THE QUESTION IS SPEED, NOT QUALITY.
    # Seed emb.weight from a converged table (C3CHAMP_s0's vocabulary
    # matrix, shipped as the <private-dataset> dataset) and train normally.
    # The goal is cheaper EXPERIMENTS: if a run reaches the ruler's
    # final loss meaningfully earlier, every future arm can be shorter.
    #
    # SUCCESS CRITERION, fixed before the run: the step at which the arm
    # reaches the ruler's final 0.43105.
    #     ~49,000  no speedup, the family is dead
    #     ~39,600  20% cheaper arms, worth pursuing
    #     ~30,000  40% cheaper arms, transformative
    # The FINAL loss is explicitly NOT the test, and cannot be one: this
    # arm inherits a table that an earlier full run paid for, so it is not
    # an equal-compute comparison. Only the trajectory is honest.
    #
    # --eval-every 2000 because the usual steps/4 gives four points, far
    # too coarse to locate a crossing. Eval time is excluded from the
    # steady timer, so ms/step stays comparable.
    #
    # Prior evidence, both discouraging: warmup 2000 showed early help
    # washes out by the end of a cosine decay, and embed-skip (a direct
    # channel from the embedding to every block) was an exact tie. And the
    # rare-token argument that motivated this is DEAD -- tying means every
    # vocabulary row gets softmax gradient on every step, so even rank
    # 26,470 tokens already have clean neighbours.
    "EMBINIT": [("embinit", EPOCH + " --eval-every 2000 "
                 "--init-emb /content/emb/c3champ_emb.pt", 0)],

    # The MATCHED CONTROL for EMBINIT, and it is not optional: the ruler
    # arms evaluated only 4 times, so there are no reference points between
    # steps 0 and 12,371 to compare a trajectory against. Without a dense
    # control there is no crossing to locate, and the crossing IS the
    # experiment. Identical in every respect except --init-emb, same seed,
    # so both arms also see the identical window sequence.
    "EMBCTRL": [("embctrl", EPOCH + " --eval-every 2000", 0)],

    # ---- 2026-08-30: DEPTH AT A FIXED PARAMETER BUDGET.
    # 9 blocks beat every other way of spending 2.7M spare parameters, but
    # 10 and 12 blocks were no better, so we do not know whether that is a
    # ceiling or an artefact of how the budget was rebalanced. This is the
    # clean version of the question: hold the budget at ~39.6-40.0M
    # (matched to the adopted 39,732,864) and trade MLP width for layers.
    # Every ff-mult below is the LARGEST that still fits the cap at that
    # depth, computed locally before launch:
    #     12 blocks  ff 2.875   39,788,928
    #     14 blocks  ff 2.375   39,675,552
    #     16 blocks  ff 2.0     39,562,176
    #     18 blocks  ff 1.75    39,901,056
    #     20 blocks  ff 1.5     39,636,928
    # One knob (depth); ff-mult is not a second knob, it is the budget
    # constraint being satisfied. Compare against the ruler 0.43105.
    "DEPTH_LADDER": [
        ("d14_ff2375", EPOCH + " --blocks 14 --ff-mult 2.375", 0),
        ("d18_ff175", EPOCH + " --blocks 18 --ff-mult 1.75", 0),
        ("d20_ff15", EPOCH + " --blocks 20 --ff-mult 1.5", 0),
        ("d16_ff2", EPOCH + " --blocks 16 --ff-mult 2.0", 0)],

    # ---- 2026-08-30. The ladder did NOT turn over: at a fixed budget,
    # 9 -> 14 -> 18 -> 20 blocks gave 0.43105 -> 0.4287 -> 0.4278 -> 0.4269,
    # monotone, and 20 is also the best at equal wall clock (-0.0011).
    # We have not found the ceiling, so extend it. Beyond ~20 the MLP has
    # to shrink below 1x the residual width to stay under the cap, which is
    # a genuinely different regime (the MLP stops being an expansion at
    # all), so the turn should be somewhere in here. ff-mult is the budget
    # constraint, not a second knob; counts verified locally:
    #     24 blocks  ff 1.125    39,108,672
    #     28 blocks  ff 0.9375   39,937,184
    "DEPTH_LADDER2": [
        ("d24_ff1125", EPOCH + " --blocks 24 --ff-mult 1.125", 0),
        ("d28_ff09375", EPOCH + " --blocks 28 --ff-mult 0.9375", 0)],

    # ---- 2026-08-31. THE SECOND SEED FOR THE DEPTH PEAK.
    # The completed ladder puts 20 blocks (ff 1.5, 39,636,928 par) at
    # 0.4269 = -0.00415 raw and -0.00112 at equal wall clock, best on both
    # scoreboards. But that is ONE seed at 1.8 floor-widths, which is
    # precisely the size where a single arm cannot decide -- and the ~12%
    # anomaly rate means a good knob can still draw a bad run. Adoption
    # needs two seeds; this is the second. Identical config, seed 1.
    "DEPTH20_S1": [
        ("d20_ff15_s1", EPOCH + " --blocks 20 --ff-mult 1.5", 1)],

    # ---- 2026-08-31. THE UNCONFOUNDED VERSION OF THE EMBEDDING SEED.
    # The first arm copied the converged table at NATIVE scale: row norm
    # 10.74 against a fresh init's 0.4231, 25x larger. Under --tie the head
    # IS that table, so step 0 produced large, structured, confidently
    # wrong logits (loss 5.41 vs the control's 2.23) and the run finished
    # at 0.4646 -- inside the 0.460-0.468 band that warmup 100 induces on
    # demand. So it measured an early destabilisation, not the question.
    #
    # --init-emb-scale match brings the seed to the fresh init's magnitude.
    # Direction is what carries the concept structure and scaling does not
    # touch it (pinned by test_init_emb.py); only the logit magnitude
    # changes, and the model can re-grow that.
    #
    # The question is still SPEED, not quality, and the criterion is still
    # the CROSSING STEP, fixed before the run. Same seed 0 and the same
    # --eval-every 2000 as EMBCTRL, so the existing dense control
    # (2.2298 / 0.6127 / 0.5371 / 0.5019 / 0.4613 / 0.4309) is the
    # comparison and does NOT need re-running.
    "EMBINIT_MATCH": [
        ("embinit_match", EPOCH + " --eval-every 2000 "
         "--init-emb /content/emb/c3champ_emb.pt --init-emb-scale match", 0)],

    # Also: 18 blocks with the matching channel HALVED
    # too (dq 32 -> 16), not just the MLP. At dq 16 the cap forces ff 1.75
    # anyway and the model lands at 38,865,984, i.e. 1.13M UNDER budget --
    # so if this loses to d18_ff175 it may be the underspend rather than
    # the narrow channel, which is why both are run.
    "DEPTH_NARROW_QK": [
        ("d18_dq16", EPOCH + " --blocks 18 --dq 16 --ff-mult 1.75", 0)],

    # ---- 2026-08-30: MUON UNDER WEIGHT DECAY. Muon owns
    # exactly the block matrices that carry the adopted wd 0.1, and --wd
    # was silently DROPPED on the muon path until today, so Muon's screen
    # (-0.0029 raw, -0.0014 at equal wall clock) was measured against a
    # base that no longer exists. muon_wd0 re-establishes that baseline on
    # the CURRENT 9-block stack (an in-lane control, not a historical
    # comparison); 0.1 matches the adopted dose; 1.2 is the speedrun's.
    "MUON_WD": [
        ("muon_wd0", EPOCH + " --muon --muon-lr 0.02 --muon-wd 0.0", 0),
        ("muon_wd01", EPOCH + " --muon --muon-lr 0.02 --muon-wd 0.1", 0),
        ("muon_wd12", EPOCH + " --muon --muon-lr 0.02 --muon-wd 1.2", 0)],

    # ---- 2026-08-30 morning. The wave resolved: DEPTH is the answer to
    # the spare-parameter budget, and the one-epoch floor is 0.0023 (five
    # champion seeds), not the 0.0003 a single lucky pair suggested.
    # Second seeds for the two arms that could become the new champion,
    # plus a repeat of the third suspected anomaly.
    "CONFIRM": [("blocks10_ff35", EPOCH + " --blocks 10 --ff-mult 3.5", 1),
                ("blocks9_slots2", EPOCH + " --blocks 9 --slots 2", 1),
                ("warmup100", EPOCH + " --warmup 100", 1)],

    # Axis 4 (wave 2, queued behind the first three): the schedule. Cosine
    # to zero is inherited from the char era and never re-tested at
    # champion width. WSD (warmup-stable-decay) holds lr flat and decays
    # only in the last fraction, which is worth more than its loss number
    # alone: a flat stable phase is a REUSABLE TRUNK, so if it is neutral
    # or better, every future schedule/optimizer/data experiment can
    # branch from one shared checkpoint instead of paying for a full run.
    # A flat phase also usually tolerates a larger lr than a decaying one.
    "SCHEDULE": [("wsd20", EPOCH + " --sched wsd --decay-frac 0.2", 0),
                 ("wsd40", EPOCH + " --sched wsd --decay-frac 0.4", 0),
                 ("wsd20_lr007",
                  EPOCH + " --sched wsd --decay-frac 0.2 --lr 0.007", 0)],

    # Axis 5 (wave 2): FOLLOW THE DEPTH RESULT. blocks 9 gave the same
    # loss as q/k 128 for half the extra time, so the question becomes how
    # far depth goes when the parameter cap is respected by trading MLP
    # width for layers. Each config below was param-counted locally before
    # launch; all are under 40M and all are DEEPER-AND-NARROWER than the
    # champion, so this is a pure shape-at-fixed-budget axis:
    #     blocks 10, ff 3.5   39,450,048
    #     blocks 12, ff 2.5   37,075,392   (cheapest, most extreme)
    #     blocks 9 + slots 2  39,329,664   (stack the two live winners)
    #
    # NOTE (2026-08-29): this queue REPLACED a first draft of embed-skip /
    # vres-learn / half-gate. All three are already CLOSED in CONCEPTS.md
    # (exact tie, 0, and the lr-cliff family respectively) and queueing
    # them would have burned ~20 CU re-answering settled questions. Check
    # the closed list before writing a queue, not after.
    "DEPTH": [("blocks10_ff35", EPOCH + " --blocks 10 --ff-mult 3.5", 0),
              ("blocks12_ff25", EPOCH + " --blocks 12 --ff-mult 2.5", 0),
              ("blocks9_slots2", EPOCH + " --blocks 9 --slots 2", 0)],

    # Axis 6 (wave 2): the untested HALF of the betas axis. The
    # catastrophic 2026-08-28 arm changed the tied vocab matrix AND the
    # scalars together (+0.1487), so the scalar group alone was never
    # isolated -- and the speedrun's scalar setting (0.9, 0.99) is the
    # part with no tying interaction to break. Cheap, existing flag.
    # Warmup 500 also dates from the width-256 era; 100 is the other
    # direction from LR_UNDER_WD's 2000.
    "OPT_OPEN": [("betas_scalar_099",
                  EPOCH + " --betas-scalar 0.9 0.99", 0),
                 ("warmup100", EPOCH + " --warmup 100", 0)],

    # ---- 2026-09-30: CHAMPION REFRESH. The 0.4332 on the books is 80k
    # steps of the OLD stack (8 blocks, 8 slots, wd 0). This is the same
    # 80k horizon (1.62 epochs, cosine stretched over all 80k) on the
    # adopted stack. 20 blocks NOT adopted (net -0.00036 at equal wall
    # clock, +30% step time). The question it answers besides the number:
    # do the one-epoch gains of wd 0.1 and depth survive a longer horizon
    # and a second pass over the data, or shrink the way Muon's did?
    "CHAMP80": [("champ80_9b", EPOCH + " --steps 80000", 0)],
    # RESULT 0.4210 (51.19 ms/step, 4119 s). One epoch -> 80k bought
    # -0.0100 = 0.0144 per doubling, nearly 2x the 0.008 steps lever the
    # 20-block verdict was priced with. So: MEASURE the exchange instead of
    # computing it. 20 blocks is +30.1% per step, so the same wall clock
    # as 80k at 9 blocks is 80000 / 1.301 = 61,500 steps. Both arms get the
    # same clock and a full cosine; whichever is lower wins on the rule.
    "D20_EQCLOCK": [("d20_ff15_eq80", EPOCH + " --blocks 20 --ff-mult 1.5"
                     " --steps 61500", 0)],
    # RESULT 0.4226 at 4161 s: +0.0016 vs 0.4210, inside the floor. TIE at
    # equal clock -> depth CLOSED at 9 blocks (cheaper shape wins a tie).

    # ---- 2026-10-07: 2048-TOKEN WINDOW PROBE (train at 2k
    # directly, with document-boundary masking). Speed and memory only, not
    # a quality verdict: 3,000 steps each, SAME tokens per step (128 x 256
    # = 16 x 2048 = 32,768). Predicted compute +13% for the window (the
    # 32k-vocab head and the MLPs dominate); the mask should claw some of
    # it back because FlexAttention skips cross-document tiles.
    "PROBE2K": [("probe_win256", EPOCH + " --steps 3000", 0),
                ("probe_win2048", EPOCH + " --steps 3000 --win 2048"
                 " --batch-windows 16", 0),
                ("probe_win2048_docmask", EPOCH + " --steps 3000 --win 2048"
                 " --batch-windows 16 --doc-mask", 0)],

    # PROBE2K RESULT: 256 x 128 = 0.857 ruler10 at 3k, 50.3 ms/step;
    # 2048 x 16 = 1.432, 71.1 ms; 2048 + doc-mask = 1.587, 105.7 ms
    # (mask rebuilt in Python each step -- fixed with _compile=True).
    # CORRECTION 2026-10-09: the --doc-mask conv path multiplied the bf16
    # stream by fp32 conv weights, so every doc-mask arm ran its residual
    # stream and output layer in fp32. Their ms/step overstate the mask's
    # cost (quality unaffected: fp32 is more precise). Fixed (cast).
    # A 0.6 gap at equal tokens is a malfunction, not a context effect.
    # DIAG2K separates the two explanations:
    #  group8   SHORT windows with the 2k run's data variety (16 spans/step)
    #           -> bad = too few independent spans per step; good = long
    #           context itself is the problem
    #  lr0025   2k at half lr: tests the noisier-gradient reading
    #  win512   one point in between, for the trend
    #  docmask  speed of the compiled mask builder
    "DIAG2K": [("diag_win256_group8", EPOCH + " --steps 3000 --win-group 8", 0),
               ("diag_win2048_lr0025", EPOCH + " --steps 3000 --win 2048"
                " --batch-windows 16 --lr 0.0025", 0),
               ("diag_win512", EPOCH + " --steps 3000 --win 512"
                " --batch-windows 64", 0),
               ("diag_win2048_docmask", EPOCH + " --steps 3000 --win 2048"
                " --batch-windows 16 --doc-mask", 0)],

    # DIAG2K RESULT: the cause is DATA VARIETY PER STEP, not long context.
    # 256 x 128 drawn as 16 spans x 8 consecutive = 1.314 (as bad as 2k's
    # 1.43); 512 x 64 = 0.848 (fine); 2k at half lr = 1.376 (barely
    # helps). The stream is laid out source by source, so 16 spans see few
    # documents from few sources. Doc-mask arm crashed: flex tiles overflow
    # shared memory (107,776 > 101,376 B) -> FLEX_OPTS + --attn-impl dense.
    # SHUF test: the same corpus3 with DOCUMENTS SHUFFLED across the
    # stream (shuffle_stream.py). Fix confirmed if 2k approaches 0.857.
    "DIAG_SHUF": [
        ("shuf_win2048", EPOCH + S3 + " --steps 3000 --win 2048"
         " --batch-windows 16", 0),
        ("shuf_win2048_mask_dense", EPOCH + S3 + " --steps 3000 --win 2048"
         " --batch-windows 16 --doc-mask --attn-impl dense", 0),
        ("shuf_win2048_mask_flex", EPOCH + S3 + " --steps 3000 --win 2048"
         " --batch-windows 16 --doc-mask --attn-impl flex", 0),
        ("shuf_win256", EPOCH + S3 + " --steps 3000", 0)],

    # DIAG_SHUF first arm: shuffling documents did NOT help (2k x 16 still
    # 1.33 at step 1500). What the failing arms share is 16 independent
    # text locations per step. BATCH2K_SHUF: equal tokens (98M) and equal
    # tokens per step (131k), varying the number of independent windows.
    # Warmup 150: 500 would be two thirds of a 750-step run.
    "BATCH2K_SHUF": [
        ("bat_win2048x64", EPOCH + S3 + " --steps 750 --warmup 150"
         " --win 2048 --batch-windows 64", 0),
        ("bat_win512x256", EPOCH + S3 + " --steps 750 --warmup 150"
         " --win 512 --batch-windows 256", 0),
        ("bat_win256x512", EPOCH + S3 + " --steps 750 --warmup 150"
         " --batch-windows 512", 0)],

    # BATCH2K_SHUF + DIAG_SHUF RESULT: failures are early-plateau escapes
    # (train loss 7-9 at step 750 vs 4.3), erratic across configs: 256 x 512
    # failed (1.62) while 512 x 256 passed (0.88); mask dense 1.11, flex 1.36,
    # no mask 1.57. Fix under test: SEQUENCE-LENGTH WARMUP, first 1,000 steps
    # at 256 x 128 (same tokens/step), then 2048 x 16. Control 0.858.
    "SLW_SHUF_A": [
        ("slw_win2048", EPOCH + S3 + " --steps 3000 --win 2048"
         " --batch-windows 16 --seq-warmup 1000", 0),
        ("slw_win2048", EPOCH + S3 + " --steps 3000 --win 2048"
         " --batch-windows 16 --seq-warmup 1000", 1)],
    "SLW_SHUF_B": [
        ("slw_win2048_mask", EPOCH + S3 + " --steps 3000 --win 2048"
         " --batch-windows 16 --seq-warmup 1000 --doc-mask", 0)],

    # SLW RESULT: plateau fixed (train 4.38 at step 750 for both seeds);
    # seed 0 0.8426 BEATS the 256 control 0.858; mask 0.8431 at +63% time
    # (not worth it yet). Seed 1 spiked after the switch (train 3.56 ->
    # 4.73, ruler 0.996). The trainer had NO gradient clipping. CLIP test:
    # seed 1 (paired with the spike), plus seeds 2 and 3.
    "CLIP_SHUF_A": [(n, EPOCH + S3 + " --steps 3000 --win 2048 --batch-windows 16"
                     " --seq-warmup 1000 --clip 1.0 --log-gnorm", sd)
                    for n, sd in (("slw_clip", 1), ("slw_clip", 2))],
    "CLIP_SHUF_B": [("slw_clip", EPOCH + S3 + " --steps 3000 --win 2048"
                     " --batch-windows 16 --seq-warmup 1000 --clip 1.0"
                     " --log-gnorm", 3)],

    # CLIP RESULT: clip 1.0 fixed seed 1 (0.996 -> 0.844); seeds 2/3 0.843 /
    # 0.840; all beat the 256 control 0.858 at equal tokens. |g| median
    # 0.16-0.43, so clipping only acts on spikes.
    # ---- 2026-10-07: THE CORPUS4 LONG RUN (4 passes, gradual window
    # schedule, mask off). 4 x 4,254,574,348 tokens / 32,768 per step =
    # 519,357 steps. Windows 256 x 128 until 75%, then 512, 1024, and
    # 2048 x 16 from 80%. Final-phase stream (arithmetic + EN-TR pairs) is
    # 10% of windows from 75%. Ruler scored at 256 AND 2048 every 10k.
    "C4_LONG": [("c4_long", EPOCH + " --data /content/c4/tok32000"
                 " --steps 519357 --win 2048 --batch-windows 16"
                 " --seq-schedule 256:0,512:0.75,1024:0.77,2048:0.80"
                 " --clip 1.0 --log-gnorm"
                 " --mix2 /content/c4/phase2_train.npy --mix2-frac 0.1"
                 " --mix2-start 0.75 --ruler10 /content/c4/ruler.npz"
                 " --eval-wins 256,2048 --eval-every 10000", 0)],

    # ---- 2026-10-08: THE LONG RUN on the decided shape, 512 x 8, ff 4,
    # dq 32 (45.83M; shape + knob + research batches above). Same schedule
    # as C4_LONG. --ema 0.9998 (~5k-step average) is scored next to the
    # live weights at every eval and saved as c4_long_512x8_s0.ema.pt; it
    # never touches training. New arm name: the 448x9 c4_long .part on
    # <private-dataset> must not be auto-resumed into this shape.
    "C4_LONG512": [LONG512],

    # LONG512 RESULT: stopped at 250,001. Block 7's qk-norm gains ran away
    # between 174k and 184k (score scale 22 -> 136 -> 2102 at 250k; other
    # blocks 16-63), gradient max 17 -> 2,764, every ruler card worsened
    # from 220k. Best before it: 220k live 0.8035 / EMA 0.7601 @256.
    # ---- 2026-10-07: the same run RESUMED from the 174k checkpoint (part
    # dataset version 16, via SEED_PART) with --qk-gain-max 10 (healthy
    # gains top out at 7.3).
    "C4_LONG512_CLAMP": [("c4_long_512x8_clamp", flags + " --qk-gain-max 10",
                          sd) for _, flags, sd in [LONG512]],

    # CLAMP RESULT: stopped at ~364k. Gain clamp held (block 7 pinned at 10,
    # score scale ~315), but block 7's MLP unit 1970 ran away (0 at 174k,
    # 15 at 326k, 183 at 360k) and carried 17.05 of the 17.10 gradient
    # norm. Best before it: 344k live 0.7543 / EMA 0.7221 @256.
    # ---- RESUMED from 326k (version 14) with all three changes :
    # MLP soft cap 50 on blocks 6-7 only (early blocks carry STABLE
    # outliers up to 551; the cap on 6-7 changes the 326k loss by 0.0000),
    # gain clamp 10 -> 8 (+0.008 at resume), and lr halved for the rest
    # of the cosine (0.005 was tuned on 10k-80k-step runs).
    "C4_LONG512_CAP": [("c4_long_512x8_cap", flags + " --qk-gain-max 8"
                        " --mlp-cap 50 --mlp-cap-blocks 6,7 --lr 0.0025", sd)
                       for _, flags, sd in [LONG512]],

    # CAP RESULT: diverged within 10k steps of 326k (median |g| 0.45 ->
    # 12.4, ruler 0.7623 -> 0.8772); the capped unit sat at exactly 50 and
    # a block-6 unit joined it. ROOT CAUSE: no final norm before the tied
    # head, so the final vector's SIZE sets logit scale. Final |h| 1.8
    # (162k) -> 2.5 (326k) -> 14 (360k clamp) -> 62 (346k cap), unit 1970
    # writing along exactly the mean-h direction (|cos| 1.00), logit
    # spread 3.9 -> 138. ---- RESUMED from 174k with --final-norm (gain
    # 0.076 = the head's input RMS there; +0.043 loss at resume) plus the
    # earlier safeguards (option 1).
    "C4_LONG512_FNORM": [("c4_long_512x8_fnorm", flags + " --final-norm"
                          " --final-norm-gain 0.076 --qk-gain-max 8"
                          " --mlp-cap 50 --mlp-cap-blocks 6,7 --lr 0.0025",
                          sd) for _, flags, sd in [LONG512]],

    # ---- 2026-10-08: STOCHASTOK SCREEN (<= 1 hour). 512x8 screen
    # shape, final norm ON in both arms (the new default). p = 0.1 of
    # splittable tokens replaced by their two BPE parents, training only.
    # Scored on ruler10@256 AND probe_chars.py (spelling/reverse/length/
    # Turkish plural; the long model spells 0% of words).
    "C4_STOCH_A": [(n, W512 + " --final-norm" + f, sd) for n, f, sd in (
        ("stoch_ctl", "", 0), ("stoch_p10", " --stochastok 0.1", 0))],
    "C4_STOCH_B": [(n, W512 + " --final-norm" + f, sd) for n, f, sd in (
        ("stoch_ctl", "", 1), ("stoch_p10", " --stochastok 0.1", 1))],

    # ---- 2026-10-08: CORPUS5 CONTINUATION (continue the
    # finished long model, +3 chained heads on half-size branch blocks,
    # 1 epoch, no screens; StochasTok only in the last 3%, judged by the
    # split-text val line logged at every eval, no plain-vs-split fork).
    # 207,712 = (6,031,914,184 main + 774,131,888 phase-2 tokens) / 32,768.
    # Best data last: phase 2 (held-back top sources + corpus4's arithmetic
    # and translation tasks) fills half of every batch from 80%. Fresh
    # Adam + EMA (new param groups), lr re-warmed to 0.0025 over 2000 steps,
    # cosine to 0. --mlp-cap 50 on blocks 6-7 stays: the long model was
    # trained with it, removing it would change what the model computes.
    # The qk-gain clamp is dropped (cause fixed by the final norm).
    "C5_MTP": [("c5_mtp3", C5MTP, 0)],
    # RESULT (2026-10-09, 127.04 ms/step, 7.3 h, no session deaths).
    # ruler (28 corpus5 cards) start -> 200k -> 207,712:
    #   @256  0.7067 -> 0.7014 -> 0.7096 (ema 0.7044)
    #   @2048 0.6805 -> 0.6751 -> 0.6826 (ema 0.6779)
    # heads val/char at 200k: A 0.6963  B 0.8247  C 0.8467  D 0.8565
    # (B-D started at 2.57-2.86). StochasTok, last 3%: split val/char
    # 0.9732 -> 0.8719 (learned), plain head A 0.6963 -> 0.7035 (cost).
    # The 200k pre-split weights (part v42, gstep 200001) are kept as
    # models/c5_mtp3/c5_mtp3_200k_presplit.pt.

    # ---- 2026-10-09: SPLIT-INPUT STOCHASTOK .
    # The same command, resumed from the same 200k checkpoint (SEED_PART),
    # with --stochastok-input: the input is split, every target stays an
    # original token, and non-final pieces get no loss. Compared against
    # the old rule's endpoint above (plain A 0.7035, split 0.8719, ruler
    # @256 0.7096); the baseline is the 200k checkpoint (first eval line).
    "C5_SPLITIN": [("c5_splitin", C5MTP + " --stochastok-input", 0)],
    # RESULT (2026-10-09, 126.68 ms/step). 200k -> end, old rule vs this:
    #   plain val/char    +0.0072 | +0.0006
    #   ruler @256        +0.0082 | +0.0004   (@2048 +0.0075 | +0.0005)
    #   EN / TR cards @256  +0.0084 / +0.0082 | +0.0004 / +0.0006
    # one local split draw (score_split_input.py), 200k = 0.7516:
    #   split-input       0.7546 (+0.0030) | 0.7378 (-0.0138)
    #   split (pieces)    0.8694 (-0.1011) | 0.9763 (+0.0058)
    # probes vs 200k: plural_tr -0.039 | -0.005, rev_en +0.041 | +0.071,
    # spell_en +0.025 | +0.004 (small probe sets).

    # ---- 2026-10-09: LOW-LR CONTINUATION . The corpus5 run
    # re-warmed to lr 0.0025 and lost fresh EN 0.8407 -> 0.9481 by 4k; it
    # ended at 0.8576, still worse than its start. Was that the re-warm or
    # corpus5's data? Same command, 20k steps (cosine to 0, phase 2 from
    # 16k, no StochasTok), peak lr 0.0003 and 0.001 from the corpus4 model.
    # Seed 0 draws the same windows as the corpus5 run's first 16k steps.
    # Judged on fresh EN/TR (score_ours_ref.py @256) at every banked .part,
    # against the start (0.8407 / 0.6254). A third arm continues the corpus5
    # 200k model at 0.0003 (Adam + EMA resumed, new windows: seed 1) to see
    # whether a low-peak second pass helps it (start 0.8576 / 0.6308).
    "C5_LR3": [("c5_lr3e4", C5MTP + C5LOW + " --lr 0.0003", 0)],
    "C5_LR10": [("c5_lr1e3", C5MTP + C5LOW + " --lr 0.001", 0)],
    "C5_200K_LR3": [("c5_200k_lr3e4", C5MTP + C5LOW + " --lr 0.0003"
                     " --init-from /content/init/c5_mtp3_s0.pt.part", 1)],
    # RESULT (2026-10-10, results/lowlr_2026-10-10.txt), fresh EN @256 at
    # 4k: +0.034 (0.0003), +0.072 (0.001), +0.107 (0.0025, old run). Ends:
    # corpus4 -> 0.0003: 0.8508 (start 0.8407), cards 0.7019 (= the 200k-
    # step run's 0.7014); -> 0.001: 0.8631; 200k -> 0.0003: 0.8570 (start
    # 0.8576), cards 0.6996 (start 0.7014).

    # ---- 2026-10-10: FOUR MORE EPOCHS (G4, continue from
    # the latest checkpoint). Start: the 200k + low-lr model above
    # (best on corpus5 cards, fresh text = the 200k model's; Adam + EMA
    # load, new schedule from step 0). 830,848 = 4 x 207,712, the corpus5
    # run's definition of one epoch of main + phase 2 (phase 2 fills half
    # of every batch from 80%). Peak lr 0.0003: the smallest shock measured,
    # and 20k steps of it matched 200k steps of 0.0025 on corpus5 cards.
    # Speed-5 stack (A100 probe: adopt vs corpus5-run flags at step 300,
    # 1.7413 vs 1.7416, heads B-D within 0.0004). Split-input StochasTok
    # over the last 3%.
    "C5_4EP": [("c5_4ep", C5MTP + " --steps 830848 --lr 0.0003"
                " --stochastok-input --attn-backend cudnn --canon-taps"
                " --liger-accum-fp32 --mtp-one-call"
                " --init-from /content/init/c5_200k_lr3e4_s1.pt", 0)],

    # ---- 2026-10-11: STABILITY + UNTIE SCREEN and the DATA-vs-RE-WARM
    # control .
    # All screen arms: 20k steps from the 4-epoch model at peak lr 0.0003,
    # weights only (--fresh-opt: Adam + EMA fresh in every arm, because the
    # gate and untie arms change the parameter set), seed 2 = one new window
    # order shared by every arm (paired), phase 2 from 16k, no StochasTok.
    # Logged at every eval: final-norm gain, head A log Z, max logit
    # (start: |g| 13.49, log Z 324: every logit sits on a ~320 offset).
    # Judged on fresh EN/TR + facts locally, and on the logged stability
    # numbers. The logit cap arm was DROPPED before launch: with logits at
    # 18..357, a cap of 30-50 changes predictions by 7.08 nats/token.
    "C5_SCR_A": [(n, SCR + f, 2) for n, f in (
        ("scr_ctrl", ""),
        ("scr_wdfn", " --wd-fnorm 0.1"),
        ("scr_zloss", " --z-loss 1e-4"))],
    "C5_SCR_B": [(n, SCR + f, 2) for n, f in (
        ("scr_b95", " --betas 0.9 0.95 --betas-embed 0.9 0.999"),
        ("scr_gate", " --attn-gate-x2"),
        ("scr_untie", " --untie"))],
    # 2026-10-12: the gate at one value per HEAD (Qiu et al.'s head-wise
    # form, 512 x 4 per block instead of 512 x 512), same protocol and seed,
    # paired with scr_ctrl_s2 (per-head gate first; a from-scratch
    # gate + narrower attention pair only if this shows something).
    "C5_SCR_C": [("scr_gateh", SCR + " --attn-gate-x2 --attn-gate-heads", 2)],
    # 2026-10-12: do the branches pay for themselves at training? (one
    # seed). From scratch, 50k steps on corpus5, three queues so the arms
    # run side by side: branches / no branches at equal steps / no branches
    # at equal wall clock (105.3 = the screen control's ms/step, branches
    # on). No --mix2: --equal-clock needs the run length unknown up front.
    "C5_MTPX_BR": [("mtpx_br", MTPX + " --mtp 3 --mtp-ff 1.5"
                    " --mtp-weight 0.1 --mtp-one-call", 0)],
    "C5_MTPX_NB": [("mtpx_nb", MTPX, 0)],
    "C5_MTPX_EC": [("mtpx_ec", MTPX + " --equal-clock 50000@105.3", 0)],
    # 2026-10-12: six architecture arms + a new control. Each is a 20k-step continuation of the 4-epoch
    # model on the C6SCR protocol (head A only, z-loss 1e-4, peak lr 0.0003,
    # fresh Adam + EMA, seed 2 = one window order for every arm). Every arm
    # but doc-mask starts as the exact loaded model (head-A logits equal at
    # step 0, test_screen_flags.py). Three queues run side by side.
    #   c6s_ctrl       the control: C6SCR as is
    #   c6s_growblock  a 9th block inserted after block 3, its output times
    #                  a zero-init scalar (ReZero); +3,548,481 params
    #   c6s_growff     MLP hidden 2048 -> 2560 in all 8 blocks, new ff2
    #                  columns zero; +6,299,648 params
    #   c6s_moe        every MLP upcycled into 4 identical experts, top-1
    #                  router, Switch balance loss x 0.01; same MLP compute
    #                  per token, +75,624,480 params (3 more copies of each
    #                  MLP + routers)
    #   c6s_docmask    no attention / slot / canon-conv reach across a
    #                  document separator (changes the model at step 0)
    #   c6s_convabc    3-tap causal conv on the A, B and C rows (Primer),
    #                  zero init; +18,432 params
    #   c6s_charemb    E + gate * CharCNN(spelling) on both ends of the tied
    #                  matrix, gate 0; +176,321 params
    # (base 45,826,048 params incl. the tied matrix)
    "C6_SCR_A": [(n, C6SCR + f, 2) for n, f in (
        ("c6s_ctrl", ""),
        ("c6s_growblock", " --grow-blocks 4"),
        ("c6s_convabc", " --conv-abc"))],
    "C6_SCR_B": [(n, C6SCR + f, 2) for n, f in (
        ("c6s_growff", " --grow-ff 2560"),
        ("c6s_moe", " --moe-upcycle 4"))],
    "C6_SCR_C": [(n, C6SCR + f, 2) for n, f in (
        ("c6s_docmask", " --doc-mask"),
        ("c6s_charemb", " --char-emb"))],
    # second seed (2026-10-12) for the two arms ahead of the control
    # at seed 2: wider MLP (past its time bar) and +1 block (ahead raw, tie at
    # equal time); one arm per queue so they run side by side
    "C6_S3_A": [("c6s_ctrl", C6SCR, 3)],
    "C6_S3_B": [("c6s_growff", C6SCR + " --grow-ff 2560", 3)],
    "C6_S3_C": [("c6s_growblock", C6SCR + " --grow-blocks 4", 3)],
    # the two winners TOGETHER (2026-10-13, screened first),
    # seeds 2 and 3 side by side; the controls are c6s_ctrl_s2 / _s3
    "C6_COMBO_A": [("c6s_combo", C6SCR + " --grow-ff 2560 --grow-blocks 4", 2)],
    "C6_COMBO_B": [("c6s_combo", C6SCR + " --grow-ff 2560 --grow-blocks 4", 3)],

    # ---- 2026-10-13: THE CORPUS6 RUN (logs/corpus6_plan.md "The corpus6 run").
    # From the 4-epoch model: no branches, z-loss 1e-4, wider MLP 2560,
    # shuffled-pass sampler with --steps = exactly one pass of corpus6
    # (C6_PASS, set from corpus6_data's token count), split input as EXTRA
    # steps (0.27B / 7.78B), flat main line at lr 0.0003 (wsd, no decay).
    # No phase-2 stream: corpus6 spreads everything. The cooldown branch
    # (C6_COOL) starts from the main line's final weights: 20% of the pass,
    # lr 0.0003 -> 0, new seed, the next pass's window order.
    "C6_MAIN": [("c6_main", C6RUN + f" --steps {C6_PASS}", 0)],
    # The branch keeps the main line's Adam moments and EMA (no
    # --fresh-opt: the parameter set no longer changes; --grow-ff 2560 then
    # only sets the matching width).
    "C6_COOL": [("c6_cool", C6RUN.replace("/content/init/c5_4ep_s0.pt",
                                          "/content/init/c6_main_s0.pt")
                 .replace(" --fresh-opt", "")
                 + f" --steps {round(0.2 * C6_PASS)} --decay-frac 1 --warmup 0"
                 " --sampler-pass 1", 1)],
    # #8: the low-lr arm C5_LR3 (corpus4 model -> corpus5 data, 20k steps at
    # 0.0003: fresh EN 0.8407 -> 0.8508) repeated on CORPUS4 data, same
    # flags and seed. If corpus4 data also ends ~+0.01, continuing itself
    # costs; if it holds near 0.8407, corpus5's data is the cause.
    "C4_RW": [("c4_lr3e4", C4LOW, 0)],

    # ---- 2026-10-07: SHAPE SPEED PROBE (+-10-15M params allowed).
    # Width 448 / 4 heads = 112 content numbers per head, padded to 128 by
    # the kernels; 512 gives exactly 128. 400 steps each at the 256-token
    # phase (75% of the long run), corpus4, speed only.
    "C4_SHAPE_SPEED": [
        (f"speed_h{h}_b{b}", EPOCH + " --data /content/c4/tok32000"
         f" --hidden {h} --blocks {b} --steps 400 --warmup 50"
         " --clip 1.0 --ruler10 /content/c4/ruler.npz --eval-every 400", 0)
        for h, b in ((448, 9), (512, 8), (512, 9), (512, 10))],

    # SHAPE SPEED RESULT (256 phase, ms/step): 448x9 50.56 | 512x8 51.62
    # (+2% time for +15% params: no more 112->128 padding) | 512x9 56.25 |
    # 512x10 60.94. EQUAL-WALL-CLOCK screen: each shape gets the time of
    # 10,000 control steps (short screens favour small models, which start
    # faster; bigger ones pull ahead later).
    "C4_SHAPE_EQ_A": [(f"eq_h{h}_b{b}", EPOCH + " --data /content/c4/tok32000"
                       f" --hidden {h} --blocks {b} --steps {n} --clip 1.0"
                       " --ruler10 /content/c4/ruler.npz", 0)
                      for h, b, n in ((448, 9, 10000), (512, 8, 9794))],
    "C4_SHAPE_EQ_B": [(f"eq_h{h}_b{b}", EPOCH + " --data /content/c4/tok32000"
                       f" --hidden {h} --blocks {b} --steps {n} --clip 1.0"
                       " --ruler10 /content/c4/ruler.npz", 0)
                      for h, b, n in ((512, 9, 8988), (512, 10, 8297))],

    # SHAPE EQ RESULT (equal wall clock ~580 s, ruler10@256): 448x9 0.8033 |
    # 512x8 0.7979 | 512x9 0.7982 | 512x10 0.7989. 512x8 wins and is the
    # cheapest. ---- 2026-10-07: KNOB BATCH on 512x8, all at the control's
    # 9,794 steps (equal tokens; ms/step recorded for the equal-clock
    # conversion). Control seed 0 = 0.7979; seed 1 here measures the noise.
    "C4_KNOB_A": [(n, W512 + f, sd) for n, f, sd in (
        ("knob_ctl", "", 1),
        ("knob_heads8", " --block-heads 8", 0),
        ("knob_dq64", " --dq 64", 0))],
    "C4_KNOB_B": [(n, W512 + f, 0) for n, f in (
        ("knob_ff3", " --ff-mult 3"),
        ("knob_ff5", " --ff-mult 5"))],
    "C4_KNOB_C": [(n, W512 + f, 0) for n, f in (
        ("knob_lr004", " --lr 0.004"),
        ("knob_slots2", " --slots 2"))],

    # KNOB RESULT (9,794 steps, ruler10@256; control 0.7979 / 0.7976):
    # ff5 0.7922 (+10% time, net ~-0.0036) | dq64 0.7952 (+4%, net
    # ~-0.0018) | slots2 0.7976 (tie) | heads8 0.7975 (+5%, no gain) |
    # lr0.004 0.7990 (worse) | ff3 0.8054 (worse).
    # CONFIRM: ff5 + dq64 at EQUAL WALL CLOCK (8,561 steps ~= 9,794 control
    # steps at an estimated 59.3 ms/step), and the parallel block.
    # CONFIRM RESULT: combo at EQUAL WALL CLOCK 0.7974 / 0.7973 vs control
    # 0.7979 / 0.7976 -> TIE (the equal-token gains were paid for by ~13%
    # fewer steps). Parallel block 0.8079 / 0.8068: +0.0096 WORSE and only
    # 0.7% faster (compile did not overlap the branches) -> CLOSED, and the
    # hybrid idea with it. Long-run shape: 512 x 8, ff 4, dq 32 (45.8M).
    "C4_CONFIRM_A": [("conf_combo", W512 + COMBO + " --steps 8561", sd)
                     for sd in (0, 1)],
    "C4_CONFIRM_B": [("conf_parallel", W512 + " --parallel-block", sd)
                     for sd in (0, 1)],
    "C4_CONFIRM_C": [("conf_parallel_combo", W512 + COMBO +
                      " --parallel-block --steps 8561", 0)],

    # ---- 2026-10-08: RESEARCH BATCHES on 512 x 8 (45.83M), all at EQUAL
    # WALL CLOCK via --equal-clock: each arm times steps 100-400 itself and
    # runs as many steps as the control's 9,794 x 51.85 ms buys. Compare to
    # control 0.7979 / 0.7976 (ruler10@256); eqc_ctl re-measures it under
    # the new code path. Lookup-table params count against the cap.
    # RESULT (ruler10@256, equal clock; control 0.7979 here, 0.7979/0.7976
    # before): NOTHING ADOPTED. cautious wd 0.7991/0.7984 (worse, CLOSED) |
    # attn gate 0.7977/0.7973 (tie, +2.1M) | qk-embed 0.8012 (worse) |
    # value-embed + vres 0.8002, value-embed alone 0.8052 (worse; and
    # dropping vres costs ~0.005) | bigram 64k x128 0.7977, 256k x32 0.7972,
    # 1M x8 0.7975, 256k x128 (+33.6M) 0.7973 | orders 2-3-4 0.7984 |
    # bigram + skip pair 0.7982 | bigram + odd/even 0.7977. Hash tables
    # are at most ~0.0007 at the screen horizon (~0.3B tokens); whether they
    # pay over ~17B tokens is untested.
    # CHEAP: cautious weight decay (0 params), attention-output gate (+2.1M)
    "C4_CHEAP_A": [("eqc_ctl", EQC, 0),
                   ("eqc_cautious_wd", EQC + " --cautious-wd", 0),
                   ("eqc_cautious_wd", EQC + " --cautious-wd", 1)],
    "C4_CHEAP_B": [("eqc_attn_gate", EQC + " --attn-gate", 0),
                   ("eqc_attn_gate", EQC + " --attn-gate", 1),
                   # token table on the A/B side, exploratory (+2.2M)
                   ("eqc_qk_embed64", EQC + " --qk-embed 64", 0)],
    # TABLES: hashed n-gram rows added to the stream input. Offsets count
    # back from the current token (0,1 = bigram). C: same 8.4M params,
    # rows vs width. D: size beyond the cap, more orders, skip pair.
    "C4_TABLE_A": [(n, EQC + " --hash-tables " + h, 0) for n, h in (
        ("eqc_bigram_64k_x128", "0,1@65536x128"),
        ("eqc_bigram_256k_x32", "0,1@262144x32"),
        ("eqc_bigram_1m_x8", "0,1@1048576x8"))],
    "C4_TABLE_B": [(n, EQC + " --hash-tables " + h, 0) for n, h in (
        ("eqc_bigram_256k_x128", "0,1@262144x128"),                 # +33.6M
        ("eqc_orders_234", "'0,1@65536x64;0,1,2@65536x32;0,1,2,3@65536x32'"),
        ("eqc_bigram_skip2", "'0,1@65536x64;0,2@65536x64'"))],
    # odd/even position patterns on top of a bigram, small budget;
    # value embeddings (shared 32k x 128 table, per-block 128 x 512 proj)
    "C4_TABLE_C": [
        ("eqc_bigram_oddeven", EQC + " --hash-tables "
         "'0,1@65536x128;0,2,4,6@16384x32;1,3,5,7@16384x32'", 0),
        ("eqc_value_embed_only", EQC + " --value-embed 128 --no-vres", 0),
        ("eqc_value_embed_and_vres", EQC + " --value-embed 128", 0)],

    # ---- 2026-10-09: SPEED PROFILE (idea 1 of the GPU-usage list). Corpus5 slice (<private-dataset>, same
    # /content/c5 paths). 300 steps each, profiler over steps 200-209, plus
    # environment checks (attention backends for our 32/128 row widths,
    # Liger version + fp32 accumulation option, compiler graph breaks).
    # Three arms split the corpus5 run's 127 ms: extra heads vs window.
    "SP5_PROFILE": [(n, SP5 + " --steps 300 --profile 200" + f, 0)
                    for n, f in (
        ("prof_mtp3_w2048", " --win 2048 --batch-windows 16 --mtp 3"),
        ("prof_onehead_w2048", " --win 2048 --batch-windows 16"),
        ("prof_mtp3_w256", " --win 256 --batch-windows 128 --mtp 3"))],
    # PROFILE RESULT (GPU kernel ms/step): mtp3 w2048 125.0 (matmul 63.8,
    # attention 31.0 of which the memory-efficient kernel's BACKWARD 24.2,
    # compiled element-wise 15.0, Liger CE 5.1, depthwise conv 3.3,
    # optimizer/EMA 2.9) | one head w2048 70.3 | mtp3 w256 99.5 (attention
    # 5.6). Extra heads = 55 ms, window 2048 = 25 ms. Flash cannot run our
    # 32/128 row widths; cuDNN and efficient can, PyTorch picked efficient.
    # Liger 0.8.4 sums the head-matrix gradient in bf16 unless accum_dtype.
    # SPEED 1: the three pure-speed switches alone and together, same session.
    "SP5_SPEED1": [(n, SP5 + " --steps 300 --profile 200 --win 2048"
                    " --batch-windows 16 --mtp 3" + f, 0) for n, f in (
        ("spd_base", ""),
        ("spd_cudnn", " --attn-backend cudnn"),
        ("spd_taps", " --canon-taps"),
        ("spd_accum32", " --liger-accum-fp32"),
        ("spd_all", " --attn-backend cudnn --canon-taps --liger-accum-fp32"))],
    # SPEED 1 RESULT (GPU kernel ms/step): base 124.9 | accum32 130.3
    # (+5.4: fp32 gradient sums in Liger) | cudnn 125.0 = NO CHANGE (the
    # global enable_*_sdp flags did not reach the compiled graph; the
    # memory-efficient kernel still ran) | taps 322.7, all 322.8: BUG, the
    # tap formula's fp32 weights promoted the residual stream to fp32 and
    # every matmul ran as fp32 sgemm. Both fixed: cuDNN selected inside the
    # call, tap weights cast to the stream dtype (test).
    "SP5_SPEED2": [(n, SP5 + " --steps 300 --profile 200 --win 2048"
                    " --batch-windows 16 --mtp 3" + f, 0) for n, f in (
        ("spd2_base", ""),
        ("spd2_cudnn", " --attn-backend cudnn"),
        ("spd2_taps", " --canon-taps"),
        ("spd2_all", " --attn-backend cudnn --canon-taps --liger-accum-fp32"))],
    # SPEED 2 RESULT: base 124.9 | taps 119.4 (-4.4%, same math, ADOPT) |
    # cudnn + all CRASHED in evaluate(): it runs without autocast (fp32) and
    # cuDNN only takes 16-bit inputs. cuDNN now only for bf16/fp16 inputs.
    "SP5_SPEED3": [(n, SP5 + " --steps 300 --profile 200 --win 2048"
                    " --batch-windows 16 --mtp 3" + f, 0) for n, f in (
        ("spd3_base", ""),
        ("spd3_cudnn", " --attn-backend cudnn"),
        ("spd3_all", " --attn-backend cudnn --canon-taps --liger-accum-fp32"))],
    # SPEED 3 RESULT (GPU kernel ms/step; step-300 val/char A identical
    # 1.7393-1.7396): base 125.0 | cudnn 107.0 (-14.4%, attention 31.0 ->
    # 12.9) | cudnn + taps + accum32 106.7 (-14.7%, includes the +5 ms
    # precision fix). ADOPT all three.
    # SPEED 4: + heads B-D in one fused-loss call; widths 640/768 for the
    # "wider is partly free" timing (heads 5/6 keep C rows 128 wide, the
    # cuDNN limit). Timing only: no quality claim from 300 steps.
    "SP5_SPEED4": [(n, SP5 + " --steps 300 --profile 200 --win 2048"
                    " --batch-windows 16 --mtp 3 --attn-backend cudnn"
                    " --canon-taps --liger-accum-fp32" + f, 0) for n, f in (
        ("spd4_all", ""),
        ("spd4_onecall", " --mtp-one-call"),
        ("spd4_w640", " --mtp-one-call --hidden 640 --block-heads 5"),
        ("spd4_w768", " --mtp-one-call --hidden 768 --block-heads 6"))],
    # SPEED 4 RESULT (GPU kernel ms/step | wall-clock steady ms/step):
    # all 106.6 | 136.2; one-call 102.5 | 123.8 (-3.8% GPU, -9.1% wall,
    # step-300 val/char A 1.7395 vs 1.7396: ADOPT). Width 640 (75.1M params)
    # 135.1 | 157.5 = +27% wall over one-call for +46% params; width 768
    # (103.2M) 162.5 | 182.6 = +47% wall for +101% params. Step-300 losses
    # (1.697 / 1.670 vs 1.740) are per step, not equal clock: no verdict.
    # SPEED 5 (ideas 7-9 + the work-cutting timings): three queues, one per
    # session, all at once. Every arm carries the adopted switches (ADOPT5).
    # A: two jobs on one GPU. One job alone, then two copies at once
    # (time-sliced), then two under MPS (logs carry the daemon's status).
    # 600 steps so the overlap dwarfs the compile at the start; no profiler.
    "SP5_SPEED5A": [
        ("dual_alone", ADOPT5 + " --steps 600", 0),
        ("dual_plain", Together([("dual_plain_a", ADOPT5 + " --steps 600"),
                                 ("dual_plain_b", ADOPT5 + " --steps 600")]),
         0),
        ("dual_mps", Together([("dual_mps_a", ADOPT5 + " --steps 600"),
                               ("dual_mps_b", ADOPT5 + " --steps 600")],
                              mps=True), 0)],
    # B: batch 16 / 32 / 64 windows (wall ms per token is the number), and
    # checkpoint cost: a .part every 25 steps (7 inside the timed steps
    # 100-300), written inline vs from a background thread. The save arms
    # run without the profiler so it cannot mask the write.
    "SP5_SPEED5B": [(n, ADOPT5 + " --steps 300" + f, 0) for n, f in (
        ("bat16", " --profile 200"),
        ("bat32", " --profile 200 --batch-windows 32"),
        ("bat64", " --profile 200 --batch-windows 64"),
        ("save_none", ""),
        ("save_sync", " --save-every 25"),
        ("save_async", " --save-every 25 --async-save"))],
    # C: the work-cutting ideas, timing only (both change training, so a
    # quality test comes later): heads B-D scored on 25% of positions, and
    # window 256 at the same tokens per step (the "short windows for most
    # of the run" plan).
    # BYTE MODEL ON CORPUS5 (2026-10-10: mix A, 1B bytes, one full
    # epoch on G4). build_bytes5.py sample (<private-dataset>): corpus5's own
    # proportions, 1,000,000,000 bytes. Same model and recipe as the Mac
    # runs (width 128 x 14 blocks, batch 32 x 256 bytes, lr 0.004 cosine),
    # Hamming's 12 outputs. 122,070 steps x 8,192 bytes = 1B bytes (random
    # windows, so about 63% of the bytes are seen at least once).
    "BB5_EPOCH": [("bb5_hamming12", "BYTES --data /content/bb5 --outputs 12"
                   " --steps 122070", 0)],
    # RESULT (2026-10-10, 10.6 ms/step, 27 min incl. setup): 1.6914 nats/char
    # (code 1.41, en 1.62, math 1.70, tr 1.88), 67.5% bytes right, still
    # falling (results/bytebits/bb5_epoch_2026-10-10.txt).
    #
    # READING A TEST (2026-10-10, 0.2 epoch first). 2x size the
    # cheapest way (width 192, 6 heads: 1.77x time on the Mac vs 2.2x for
    # 28 blocks), 4x context (1,024-byte window, batch 8 = the same 8,192
    # bytes per step), and every position predicts the next 4 bytes, each
    # with Hamming's 12 outputs (48 sigmoids, equal weight). 0.2 epoch =
    # 200M bytes = 24,414 steps, cosine to 0. CONTROL: today's shape on the
    # same 0.2 epoch and schedule (the epoch run's early evals were still at
    # a high lr, so they are no baseline). Scored on the next byte.
    "BB5_AHEAD": [("bb5_w192_c1024_ahead4", "BYTES --data /content/bb5"
                   " --hidden 192 --heads 6 --ctx 1024 --batch-windows 8"
                   " --ahead 4 --outputs 12 --steps 24414", 0)],
    "BB5_CTRL": [("bb5_ctrl_02ep", "BYTES --data /content/bb5 --outputs 12"
                  " --steps 24414", 0)],
    # RESULT (2026-10-10, results/bytebits/bb5_readingA_2026-10-10.txt):
    # A 1.7191 nats/char vs CONTROL 1.8048, every group better, same speed.
    #
    # SPLIT (the 3 one-change runs, plus a 64-bit output test). Each
    # changes ONE thing from the control, same 0.2 epoch and schedule; the
    # 64-bit test is reading A predicting the next 8 bytes instead of 4
    # (96 sigmoids). Two arms per queue: one data download per session.
    "BB5_SPLIT1": [
        ("bb5_w192_only", "BYTES --data /content/bb5 --outputs 12"
         " --hidden 192 --heads 6 --steps 24414", 0),
        ("bb5_c1024_only", "BYTES --data /content/bb5 --outputs 12"
         " --ctx 1024 --batch-windows 8 --steps 24414", 0)],
    "BB5_SPLIT2": [
        ("bb5_ahead4_only", "BYTES --data /content/bb5 --outputs 12"
         " --ahead 4 --steps 24414", 0),
        ("bb5_w192_c1024_ahead8", "BYTES --data /content/bb5 --outputs 12"
         " --hidden 192 --heads 6 --ctx 1024 --batch-windows 8 --ahead 8"
         " --steps 24414", 0)],
    # SPLIT RESULT (results/bytebits/bb5_readingA_2026-10-10.txt): window
    # -0.082, width -0.060, 4-ahead alone +0.053, all three -0.086, 8-ahead
    # -0.049 vs control 1.8048.
    #
    # NEXT PAIR (both in parallel). WIDE_LONG = reading A without the
    # part that hurt (width 192 + 1,024 window, next byte only). A_W01 =
    # reading A with bytes 2-4 at loss weight 0.1 (as the token model's
    # extra heads), next-byte term at full scale.
    "BB5_WIDE_LONG": [("bb5_w192_c1024_next", "BYTES --data /content/bb5"
                       " --outputs 12 --hidden 192 --heads 6 --ctx 1024"
                       " --batch-windows 8 --steps 24414", 0)],
    "BB5_A_W01": [("bb5_w192_c1024_ahead4_w01", "BYTES --data /content/bb5"
                   " --outputs 12 --hidden 192 --heads 6 --ctx 1024"
                   " --batch-windows 8 --ahead 4 --ahead-weight 0.1"
                   " --steps 24414", 0)],
    # RESULT (0.2 epoch): WIDE_LONG 1.6730, A_W01 1.6776 (later bytes
    # 2.55 / 3.15 / 3.55), reading A at equal weights 1.7191.
    #
    # FULL EPOCH OF THE MULTI-BYTE MODEL (2026-10-10: multi-byte
    # output, 4 bytes, 1 epoch): A_W01's recipe over 122,070 steps.
    "BB5_A_W01_EPOCH": [("bb5_w192_c1024_ahead4_w01_ep1", "BYTES --data"
                         " /content/bb5 --outputs 12 --hidden 192 --heads 6"
                         " --ctx 1024 --batch-windows 8 --ahead 4"
                         " --ahead-weight 0.1 --steps 122070", 0)],
    # TERNARY PROBE (2026-10-10). bench_ternary_g4.py: raw bf16/int8/fp8/fp4 matmul speed,
    # one ternary layer fwd+bwd (plain PyTorch, int8 forward, torchao
    # bitnet_training), and the multi-byte bit model's whole step.
    "PROBE_TERNARY": [("ternary_probe", "PY bench_ternary_g4.py", 0)],
    # CORPUS6 QUALITY CUT, signal 3 (2026-10-12, full loss pass on
    # G4): the corpus4 model (init_long512.pt = c4_long_512x8_fnorm_s0
    # weights) scores every corpus5 training document. qc_loss.py keeps its
    # resumable state in the arm's .pt.part (banked by the part sidecar) and
    # writes the finished per-document arrays (an npz) as the arm's .pt
    "C5_QCLOSS": [("qc_loss_c4", "PY qc_loss.py --device cuda --bf16"
                   " --batch 64 --precheck"
                   " --ckpt /content/c5/init_long512.pt"
                   " --data /content/c5/tok32000_train.npy"
                   " --expect-docs 7472726"
                   " --state /content/qc_loss_c4_s0.pt.part"
                   " --out /content/qc_loss_c4_s0.pt", 0)],
    # GPU PRICE PROBE (2026-10-09): the 4-epoch run's cost
    # on Colab A100 and H100 vs G4 (8.9 CU/h; adopted stack 103.5 ms/step
    # with no profiler, corpus5 run flags 127.0). Same two shapes, 300
    # steps, no profiler; the log records the GPU name and peak memory
    # (A100 may be 40 GB). One queue per GPU so their banks never collide.
    **{f"SP5_GPU_{g.upper()}": [
        (f"{g}_adopt", ADOPT5 + " --steps 300", 0),
        (f"{g}_c5run", SP5 + " --steps 300 --win 2048 --batch-windows 16"
                             " --mtp 3 --mtp-ff 1.5 --mtp-weight 0.1", 0)]
       for g in ("a100", "h100")},
    # A100 RESULT (2026-10-09, session): adopted 375.31 ms/step
    # (3.63x G4's 103.5), corpus5-run flags 405.93 (3.20x G4's 127.0);
    # peak 8.70 / 8.58 GB, so memory is no constraint (a 24 GB card fits).
    # 4 epochs (736,325 steps) at 5.3 CU/h: 407 / 440 CU vs G4 188 / 231.
    # Step-300 losses match G4's adopted arm (1.7413 vs 1.7395/1.7396).
    # H100: "Service Unavailable" on every try.
    "SP5_SPEED5C": [(n, ADOPT5 + " --steps 300 --profile 200" + f, 0)
                    for n, f in (
        ("cut_base", ""),
        ("cut_pos25", " --mtp-pos-frac 0.25"),
        ("cut_w256", " --win 256 --batch-windows 128"),
        ("cut_w256_pos25", " --win 256 --batch-windows 128"
                           " --mtp-pos-frac 0.25"))],
    # SPEED 5 RESULT (2026-10-09; wall = steady ms/step, GPU = profiled
    # kernel ms/step). THE PROFILER ITSELF ADDS ~22 ms/step of wall time:
    # arms without it run 103.5 ms (GPU 102.5), so the GPU is ~99% busy
    # and the "21 ms idle gap" read from SPEED4 was profiler overhead.
    # (SPEED4's one-call "-9.1% wall" is therefore inflated; its GPU
    # -3.8% is the clean number.) Adopted stack, no profiler: 103.5 ms vs
    # the corpus5 run's 127.0 = -18.5%.
    # A two jobs, one GPU: alone 103.52 | two time-sliced 225.2 each
    #   (= 112.6 per step, -8.1% throughput) | two under MPS (daemon up,
    #   server listed) 199.1 / 199.8 (= 99.7 per step, +3.8% throughput).
    # B batch, GPU ms per window: 16 6.40 | 32 6.40 | 64 6.25 (-2.4%),
    #   peak 8.7 / 16.1 / 30.9 GB: no speed lever. Saves every 25 steps:
    #   none 103.53 | inline 129.77 (0.75 s per save) | background 105.62
    #   (0.06 s per save); step-300 val identical (1.7413) in all three.
    # C GPU: base 102.71 | heads B-D on 25% of positions 77.29 (-24.7%) |
    #   window 256 94.30 (-8.2%) | both 68.98 (-32.8%). Both change
    #   training: speed only, quality untested.

    "FP8SPEED": [("fp8_base", EPOCH + " --steps 3000 --fuse-ff", 0),
                 ("fp8_rowwise", EPOCH + " --steps 3000 --fuse-ff "
                  "--fp8-mlp --fp8-recipe rowwise", 0),
                 ("fp8_tensorwise", EPOCH + " --steps 3000 --fuse-ff "
                  "--fp8-mlp --fp8-recipe tensorwise", 0)],
}


BASE = ("python /content/c2/build_token_model.py --data /content/c3/tok32000 "
        "--device cuda --steps 40000 --swiglu --ff-mult 3 --nope-heads 1 "
        "--tie --canon-conv --compile --bf16 --liger-ce "
        "--save-every 2000 --auto-resume ")
# byte-bits model (build_byte_bits.py): an arm whose flags start with
# BYTES runs this trainer instead of BASE
BYTEBASE = ("python /content/c2/build_byte_bits.py --device cuda --compile "
            "--fused-adam")
BANK = "/content/bank"
LOGBANK = "/content/logbank"
# Fix v3 for the bank race (2026-08-28 night, after LOSS #3 took
# wd_mat_01_s1 even with poll-until-served + final-verify): the race is
# structural -- `datasets version` REPLACES the file set, so with one
# shared dataset the last concurrent finisher always erases the others,
# no matter how carefully each one verifies. Sessions therefore bank to a
# PER-QUEUE dataset (exactly one writer at a time, since a queue name maps
# to one session), and the LOCAL machine, the only place with a global
# view, consolidates per-queue datasets into the master
# KAGGLE_USER/<private-dataset-2> after each wave. main() fills these in.
DS = None
LOGDS = None


def _push(path, ds, title, msg):
    json.dump({"title": title, "id": ds, "licenses": [{"name": "CC0-1.0"}]},
              open(f"{path}/dataset-metadata.json", "w"))
    r = subprocess.run(["kaggle", "datasets", "version", "-p", path, "-m", msg],
                       capture_output=True, text=True)
    out = (r.stdout + r.stderr).lower()
    if r.returncode != 0 or "error" in out or "not found" in out:
        r = subprocess.run(["kaggle", "datasets", "create", "-p", path],
                           capture_output=True, text=True)
    # without the upload progress bars, which can fill the whole tail and
    # hide Kaggle's reply
    keep = [x for x in (r.stdout + r.stderr).replace("\r", "\n").splitlines()
            if x.strip() and "%|" not in x]
    return " | ".join(keep)[-300:]


def bank(msg, tries=4, ckpt=True):
    """Two destinations, because `datasets version` REPLACES the file set:
    a new version does not merge with the old one. Logs are tiny, so the
    log dataset is pulled down and merged before every push and therefore
    ACCUMULATES across sessions. Checkpoints are hundreds of MB, so they
    keep replace-semantics -- pull any checkpoint you care about to the
    local machine, do not assume the bank still has it later.
    (Learned the hard way 2026-08-26: both champion checkpoints were lost
    to this.)

    THE RACE (fixed 2026-08-28): download-merge-push is not atomic. Two
    sessions finishing in the same window each download, each merge only
    their OWN logs, and the later push wins -- silently dropping a log for
    a run that reported DONE. It ate ruler30_slots8_s1 on 2026-08-27 and is
    the same failure class that destroyed the corpus3 wave-1 results.

    Fix v1 (2026-08-28 morning): re-download immediately BEFORE each push,
    verify after with one 8 s sleep. INSUFFICIENT -- it lost wd_mat_001_s0
    the same day: Kaggle serves the PREVIOUS version while a push is still
    processing, so (a) our verification read our own just-pushed set and
    declared success while a sibling was pushing from a base that predated
    it, and (b) nothing ever re-checked later. Fix v2: poll until the
    SERVED latest actually contains our logs (not one blind sleep), and
    main() calls bank(..., ckpt=False) once more at queue end as a last
    line of defence, which skips the push entirely if everything of ours
    is already served. The local machine still verifies the bank after
    every wave before stopping sessions."""
    os.makedirs(BANK, exist_ok=True)
    os.makedirs(LOGBANK, exist_ok=True)
    ours = {f for f in os.listdir(BANK) if f.endswith(".log")}

    def pull():
        subprocess.run(["kaggle", "datasets", "download", "-d", LOGDS,
                        "-p", LOGBANK, "--unzip", "--force"],
                       capture_output=True, text=True)

    def served_missing():
        # by content, not name: a second crash of one arm writes a new
        # .CRASHED.log, and by name the served one (same name, older
        # crash) would count as banked and the new log would be lost
        import filecmp
        pull()
        return {f for f in ours
                if not os.path.exists(f"{LOGBANK}/{f}")
                or not filecmp.cmp(f"{BANK}/{f}", f"{LOGBANK}/{f}",
                                   shallow=False)}

    missing = set(ours)
    for attempt in range(tries):
        if attempt:
            time.sleep(random.uniform(5, 25) * attempt)
        missing = served_missing()               # fetch everyone else's
        if not missing:
            print(f"bank logs: {msg} -> all {len(ours)} of ours already "
                  "served", flush=True)
            break
        for f in ours:                           # merge ours on top
            shutil.copy(f"{BANK}/{f}", LOGBANK)
        out = _push(LOGBANK, LOGDS, LOGDS.split("/")[1], msg)
        for _ in range(6):                       # wait until actually SERVED
            time.sleep(15)
            missing = served_missing()
            if not missing:
                break
        if not missing:
            print(f"bank logs: {msg} -> {out} (verified {len(ours)} logs "
                  "served)", flush=True)
            break
        print(f"bank logs: RACE LOST, {sorted(missing)} missing, "
              f"retry {attempt + 1}/{tries}", flush=True)
    else:
        # never silently succeed: the whole point is that a lost log looks
        # exactly like a run that never happened
        print(f"bank logs: FAILED to bank {sorted(missing)} after "
              f"{tries} tries -- PULL THESE OFF THE VM BEFORE STOPPING IT",
              flush=True)

    if ckpt and bank_ckpt(msg) is not None:
        bank(f"{msg} ckpt status", tries, ckpt=False)


def served_sizes(ds):
    """{file name: bytes} of the dataset's served latest version ({} if
    there is none yet)."""
    import csv
    import io
    r = subprocess.run(["kaggle", "datasets", "files", ds, "--csv",
                        "--page-size", "200"], capture_output=True, text=True)
    if r.returncode != 0:
        return {}
    try:
        return {row["name"]: int(row["size"])
                for row in csv.DictReader(io.StringIO(r.stdout))}
    except (KeyError, ValueError):
        return {}


def bank_ckpt(msg, tries=2, polls=40):
    """Push BANK to the checkpoint dataset and wait until every .pt in it
    is served at its size. The outcome and Kaggle's reply go to
    <queue>.ckpt.log, which the log bank keeps, because the session output
    is gone once the session stops. -> True / False, None when there is no .pt."""
    pts = {f: os.path.getsize(f"{BANK}/{f}") for f in os.listdir(BANK)
           if f.endswith(".pt")}
    if not pts:
        print("bank ckpt:", msg, "->",
              _push(BANK, DS, DS.split("/")[1], msg), flush=True)
        return None
    ok, out = False, ""
    for attempt in range(tries):
        out = _push(BANK, DS, DS.split("/")[1], msg)
        if "error" in out.lower():
            # "400 Bad Request" on CreateDatasetVersion can mean the
            # storage quota is full. Waiting does not fix it.
            break
        for _ in range(polls):        # processing a 5.6 GB version
            time.sleep(30)
            got = served_sizes(DS)
            if all(got.get(f) == n for f, n in pts.items()):
                ok = True
                break
        if ok:
            break
    line = (f"{time.strftime('%H:%M:%S')} {msg}: "
            f"{'served' if ok else 'NOT SERVED'} "
            + ", ".join(f"{f} {n}" for f, n in sorted(pts.items()))
            + f" -> {out}")
    print("bank ckpt:", line, flush=True)
    with open(f"{BANK}/{sys.argv[1]}.ckpt.log", "a") as f:
        f.write(line + "\n")
    return ok


PART_EVERY = 600     # seconds between mid-run .part pushes


def _part_ds():
    return DS.replace("<private-dataset-10>-", "<private-dataset-11>-")


def part_sidecar(tag, stop):
    """Ship the trainer's atomic .part checkpoint to a per-queue dataset
    every PART_EVERY seconds while the arm runs. Sessions die solo mid-run
    (two sandwich arms lost at 40+ min each, 2026-08-29); with this, a
    death costs at most PART_EVERY + save-every seconds of work. One
    writer per dataset, so no race."""
    os.makedirs("/content/partbank", exist_ok=True)
    pushed = None
    while not stop.wait(PART_EVERY):
        p = f"/content/{tag}.pt.part"
        if os.path.exists(p):
            # push only a new part: some arms save a ~9 GB part every
            # 90 min, and re-pushing it every 10 min would idle the uplink
            mt = os.path.getmtime(p)
            if mt == pushed:
                continue
            pushed = mt
            dst = f"/content/partbank/{tag}.pt.part"
            if os.path.exists(dst):
                os.remove(dst)
            try:
                # a hard link, not a copy (disk): trainers replace the part
                # by rename, so the linked file never changes under us
                os.link(p, dst)
            except OSError:
                shutil.copy(p, dst)
            out = _push("/content/partbank", _part_ds(),
                        _part_ds().split("/")[1], f"midrun {tag}")
            print(f"part bank: {tag} -> {out[-60:]}", flush=True)


# arm tag -> (dataset with an explicit version, file): the checkpoint an
# arm starts from when its own part bank has nothing yet. Used once, by the
# first session; every later relaunch restores the arm's own .part first.
SEED_PART = {
    # 174k of the 512x8 long run, the last checkpoint before block 7's
    # qk-norm gains ran away (2026-10-07)
    "c4_long_512x8_clamp_s0": ("KAGGLE_USER/<private-dataset-3>/16",
                               "c4_long_512x8_s0.pt.part"),
    # 326k of the clamped run: healthy gradients (0.87), before block 7's
    # MLP unit 1970 ran away (15 at 326k -> 183 at 360k)
    "c4_long_512x8_cap_s0": ("KAGGLE_USER/<private-dataset-4>/14",
                             "c4_long_512x8_clamp_s0.pt.part"),
    # 174k of the first 512x8 run again: the last checkpoint before the
    # model started inflating its final vector (adding a final norm costs
    # +0.043 there, +0.406 at 326k)
    "c4_long_512x8_fnorm_s0": ("KAGGLE_USER/<private-dataset-3>/16",
                               "c4_long_512x8_s0.pt.part"),
    # 200k of the corpus5 run (gstep 200001), the checkpoint saved just
    # before its StochasTok phase: the split-input rule reruns that phase
    "c5_splitin_s0": ("KAGGLE_USER/<private-dataset-5>/42",
                      "c5_mtp3_s0.pt.part"),
}

# arm tag -> (dataset with an explicit version, file): a checkpoint fetched
# to /content/init/ for the arm's own --init-from. Unlike SEED_PART the run
# starts a NEW schedule from step 0 (weights, Adam and EMA load; the old
# run's step and length do not).
INIT_PART = {
    "c5_200k_lr3e4_s1": ("KAGGLE_USER/<private-dataset-5>/42",
                         "c5_mtp3_s0.pt.part"),
    # the corpus5 200k model + 20k steps at peak lr 0.0003 (final weights)
    "c5_4ep_s0": ("KAGGLE_USER/<private-dataset-6>/1",
                  "c5_200k_lr3e4_s1.pt"),
    # 2026-10-11 screens: the finished 4-epoch model; #8: the corpus4 model
    **{f"scr_{n}_s2": ("KAGGLE_USER/<private-dataset-7>", "c5_4ep_s0.pt")
       for n in ("ctrl", "wdfn", "zloss", "b95", "gate", "untie", "gateh")},
    # 2026-10-12 architecture screens: the same 4-epoch model
    **{f"c6s_{n}_s2": ("KAGGLE_USER/<private-dataset-7>", "c5_4ep_s0.pt")
       for n in ("ctrl", "growblock", "growff", "moe", "docmask", "convabc",
                 "charemb")},
    # their second seed (C6_S3_*)
    **{f"c6s_{n}_s3": ("KAGGLE_USER/<private-dataset-7>", "c5_4ep_s0.pt")
       for n in ("ctrl", "growblock", "growff", "combo")},
    "c6s_combo_s2": ("KAGGLE_USER/<private-dataset-7>", "c5_4ep_s0.pt"),
    # the corpus6 run from the 4-epoch model; its cooldown branch from the
    # main line's final weights (banked by queue C6_MAIN)
    "c6_main_s0": ("KAGGLE_USER/<private-dataset-7>", "c5_4ep_s0.pt"),
    "c6_cool_s1": ("KAGGLE_USER/<private-dataset-8>", "c6_main_s0.pt"),
    "c4_lr3e4_s0": ("KAGGLE_USER/<private-dataset-9>", "init_long512.pt"),
}


def _fetch_file(ds, name, dest):
    """One file from a (possibly versioned 'owner/slug/N') dataset, via the
    single-file endpoint: the whole-dataset download 404s on large sets."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    os.makedirs(dest, exist_ok=True)
    try:
        api.dataset_download_file(ds, name, path=dest, quiet=True)
    except Exception as e:
        print(f"fetch {ds} {name}: {str(e)[:120]}", flush=True)
    z = f"{dest}/{name}.zip"
    if os.path.exists(z):
        import zipfile
        zipfile.ZipFile(z).extractall(dest)
        os.remove(z)
    return f"{dest}/{name}" if os.path.exists(f"{dest}/{name}") else None


def part_restore(tag):
    """If a mid-run .part for this arm survives a session death, restore
    it so the trainer's --auto-resume continues instead of restarting.
    With no .part banked yet, an arm listed in SEED_PART starts from that
    checkpoint instead (the trainer reads its step and run length)."""
    src = _fetch_file(_part_ds(), f"{tag}.pt.part", "/content/partrest")
    if src:
        shutil.move(src, f"/content/{tag}.pt.part")    # no second copy
        print(f"part restore: resuming {tag} from banked .part", flush=True)
    elif tag in SEED_PART:
        src = _fetch_file(*SEED_PART[tag], "/content/partseed")
        if not src:
            raise SystemExit(f"SEED_PART for {tag} could not be fetched")
        shutil.copy(src, f"/content/{tag}.pt.part")
        print(f"part restore: seeding {tag} from {SEED_PART[tag][0]}",
              flush=True)


def part_clear(tag):
    """After a COMPLETED arm, replace the part bank with a marker so a
    relaunch of the same queue can never resume a finished run."""
    os.makedirs("/content/partbank", exist_ok=True)
    p = f"/content/partbank/{tag}.pt.part"
    if os.path.exists(p):
        os.remove(p)
    open("/content/partbank/CLEAN", "w").write(tag + "\n")
    _push("/content/partbank", _part_ds(), _part_ds().split("/")[1],
          f"clear {tag}")


def _liger_ok():
    r = subprocess.run([sys.executable, "-c",
                        "import liger_kernel.transformers"],
                       capture_output=True)
    return r.returncode == 0


def ensure_liger():
    """BASE carries --liger-ce, so a missing liger-kernel kills the trainer
    on import. Queue T (2026-08-26): the package vanished mid-chain, two
    arms died in 0.3 s and their tracebacks were banked as if they were
    results. Check before EVERY arm and reinstall once if needed."""
    if _liger_ok():
        return True
    print("liger-kernel missing, reinstalling", flush=True)
    subprocess.run(["pip", "-q", "install", "liger-kernel"],
                   capture_output=True)
    return _liger_ok()


def _torchao_ok():
    r = subprocess.run([sys.executable, "-c", "import torchao.float8"],
                       capture_output=True)
    return r.returncode == 0


def ensure_torchao(flags):
    """Only the fp8 arms import torchao, and the Colab image does not ship
    it. Same failure shape as liger: a missing package would bank a
    traceback as if it were a result, so check before the arm, not after."""
    if "--fp8" not in flags or _torchao_ok():
        return True
    print("torchao missing, installing", flush=True)
    subprocess.run(["pip", "-q", "install", "torchao"], capture_output=True)
    return _torchao_ok()


def banked_arms():
    """Tags whose COMPLETED log is already in this queue's log dataset.

    Added 2026-08-29 after two mass session deaths in one evening. A
    relaunched queue restarts from the top, so without this it pays a
    second time for arms that already finished, and the only defence was
    me editing the queue definition by hand between deaths. Only logs
    containing the trainer's final "steady" line count: a banked
    .CRASHED.log is not a result and must be re-run."""
    d = "/content/donecheck"
    shutil.rmtree(d, ignore_errors=True)
    r = subprocess.run(["kaggle", "datasets", "download", "-d", LOGDS,
                        "-p", d, "--unzip"], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.isdir(d):
        print("done-check: no log dataset yet, running the whole queue",
              flush=True)
        return set()
    done = set()
    for f in os.listdir(d):
        if f.endswith(".log") and not f.endswith(".CRASHED.log"):
            try:
                if "steady" in open(f"{d}/{f}").read():
                    done.add(f[:-len(".log")])
            except OSError:
                pass
    return done


def mps_start():
    """Start NVIDIA's Multi-Process Service daemon (--together mps). Returns
    a status line for the arm logs: a daemon that failed to start would
    otherwise leave the "MPS" arm silently time-sliced."""
    r = subprocess.run(["bash", "-c", "nvidia-cuda-mps-control -d"],
                       capture_output=True, text=True)
    return f"MPS start rc {r.returncode} {(r.stdout + r.stderr).strip()[:200]}"


def mps_servers():
    """The daemon's server list: empty means no client ever went through
    MPS (the processes fell back to plain time slicing)."""
    r = subprocess.run(["bash", "-c",
                        "echo get_server_list | nvidia-cuda-mps-control"],
                       capture_output=True, text=True)
    return f"MPS servers rc {r.returncode}: " \
           f"{(r.stdout + r.stderr).strip()[:200] or '(none)'}"


def mps_stop():
    subprocess.run(["bash", "-c", "echo quit | nvidia-cuda-mps-control"],
                   capture_output=True)
    time.sleep(3)


def start_arm(tag, flags, seed):
    base = BASE
    if flags.startswith("BYTES"):
        base, flags = BYTEBASE, flags[len("BYTES"):]
    if flags.startswith("PY "):
        # a probe script from the code channel: no --seed/--out, it prints
        # its own "done:" line when it finishes
        cmd = f"python /content/c2/{flags[3:]} > {tag}.log 2>&1"
    else:
        cmd = f"{base} {flags} --seed {seed} --out {tag}.pt > {tag}.log 2>&1"
    print("RUN", tag, flush=True)
    part_restore(tag)
    # a restored .part wins over --init-from (auto-resume), so the start
    # checkpoint is only needed on the first launch
    if (tag in INIT_PART and not os.path.exists(f"/content/{tag}.pt.part")
            and not _fetch_file(*INIT_PART[tag], "/content/init")):
        raise SystemExit(f"INIT_PART for {tag} could not be fetched")
    stop = threading.Event()
    sidecar = threading.Thread(target=part_sidecar, args=(tag, stop),
                               daemon=True)
    sidecar.start()
    return subprocess.Popen(["bash", "-c", cmd]), stop, sidecar


def finish_arm(tag, stop, sidecar, note=""):
    stop.set()
    sidecar.join(timeout=10)
    os.makedirs(BANK, exist_ok=True)
    if note:
        with open(f"{tag}.log", "a") as f:
            f.write(note + "\n")
    text = open(f"{tag}.log").read()
    # the trainer prints "steady ... ms/step" only after a full run;
    # anything else is a crash and must not be banked under a name
    # that reads as a result
    # (the byte trainer's equivalent of "steady" is its "done:" line)
    if "steady" not in text and "\ndone: " not in text:
        os.rename(f"{tag}.log", f"{tag}.CRASHED.log")
        shutil.copy(f"{tag}.CRASHED.log", BANK)
        print("CRASHED", tag, text.strip().splitlines()[-1][:120],
              flush=True)
        bank(f"{sys.argv[1]} {tag} CRASHED")
        return
    # speed probes (SP5*) bank the log only: their weights are 300
    # steps of nothing, and each 822 MB upload delays the next arm
    keep = ((f"{tag}.log",) if sys.argv[1].startswith(("SP5", "LOOP_SMOKE", "LOOP_PROF"))
            else (f"{tag}.log", f"{tag}.pt"))
    for f in keep:
        if os.path.exists(f):
            shutil.copy(f, BANK)
    part_clear(tag)
    last = text.strip().splitlines()[-2:]
    print("DONE", tag, last, flush=True)
    bank(f"{sys.argv[1]} {tag}")


def main():
    global DS, LOGDS
    slug = sys.argv[1].lower().replace("_", "-")
    LOGDS = f"KAGGLE_USER/<private-dataset-2>-{slug}"
    DS = f"KAGGLE_USER/<private-dataset-10>-{slug}"
    q = QUEUES[sys.argv[1]]
    os.chdir("/content")
    done = banked_arms()
    if done:
        print("already banked, skipping:", sorted(done), flush=True)
    for name, flags, seed in q:
        arms = ([(n, f) for n, f in flags.arms] if isinstance(flags, Together)
                else [(name, flags)])
        tags = [f"{n}_s{seed}" for n, _ in arms]
        if all(t in done for t in tags):
            print("SKIP", " ".join(tags), "(already banked complete)",
                  flush=True)
            continue
        if not ensure_liger():
            print("QUEUE_ABORT liger-kernel unavailable before", tags[0],
                  flush=True)
            open("/content/queue.done", "w").write("QUEUE_ABORT liger\n")
            return
        if not all(ensure_torchao(f) for _, f in arms):
            print("QUEUE_ABORT torchao unavailable before", tags[0],
                  flush=True)
            open("/content/queue.done", "w").write("QUEUE_ABORT torchao\n")
            return
        mps = isinstance(flags, Together) and flags.mps
        note = ""
        if isinstance(flags, Together):
            note = f"TOGETHER {name}: {len(arms)} arms at once, " \
                   f"mps={'on' if mps else 'off'}"
            if mps:
                note += "\n" + mps_start()
        runs = [start_arm(t, f, seed) for t, (_, f) in zip(tags, arms)]
        if mps:
            # the server list is only filled once a client has connected
            time.sleep(90)
            note += "\n" + mps_servers()
        for (p, stop, sidecar), t in zip(runs, tags):
            p.wait()
        for (p, stop, sidecar), t in zip(runs, tags):
            finish_arm(t, stop, sidecar, note)
        if mps:
            mps_stop()
    # last line of defence against the cross-session race: a sibling's
    # stale-base push can erase our logs AFTER our own verified push
    # (this took wd_mat_001_s0 on 2026-08-28). Re-verify at queue end;
    # skips the push when everything of ours is already served.
    bank(f"{sys.argv[1]} final-verify", ckpt=False)
    open("/content/queue.done", "w").write("QUEUE_DONE\n")
    print("QUEUE_DONE", flush=True)


if __name__ == "__main__":
    main()
