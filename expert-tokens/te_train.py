"""Train a stack of expert-token models (te_model.py) as one job.

One process = one architecture (reader, skip, mode) and any number of
models that differ only in learning rate, seed, k, P and margin. Each model
draws its own data windows from its own generator, has its own init, its
own AdamW state, its own gradient clipping, and is frozen (not the others)
if its loss ever goes non-finite.

    python te_train.py --tag te_r1_k0_s0 --reader R1 --skip K0 \
        --models "0.005,0,4,3,0.02;0.002,1,4,3,0.02" --steps 6000

--models: "lr,seed,k,P,margin;..." (random candidates = min(2, k // 2)).
Scores: "val" = honest step-by-step evaluation (router alone decides).
"train byte (router chains)" is the training-batch loss on the router's own
chains (built in parallel rounds, see te_model.rollout); it should track val.
Models in one stack share S = max P + 1 sequence slots per byte, so a P=3
model stacked with a P=4 model runs with 5 slots per byte (wider position
spacing) and is not identical to the same model alone.
"""
import argparse
import json
import math
import os
import shutil
import time

import numpy as np
import torch

import te_model as T

SKIPNAME = {"K0": "identity skip", "K1": "per-channel scale skip",
            "K2": "sigmoid gate skip", "K3": "SiLU gate skip"}
READNAME = {"R1": "one reader", "R2": "two readers",
            "R2S": "one shared reader used twice",
            "R2N": "one shared reader used twice, own norm after experts",
            "RB": "attention-expert bank"}


class DenseRows:
    """--dense-bank-grad: picked-row gradients go straight into one
    bank-sized fp32 buffer plus a picked-row mask, instead of a list of
    row blocks merged by sorting after every micro-batch. Same sums per
    expert. te_pk._BankRows hands its rows over through append()."""

    def __init__(self, n_rows, row, device):
        self.buf = torch.zeros(n_rows, *row, device=device)
        self.hit = torch.zeros(n_rows, dtype=torch.bool, device=device)

    def append(self, item):
        ids, g = item
        self.buf.index_add_(0, ids, g)
        self.hit[ids] = True

    def take(self):
        """(picked row ids ascending, their summed gradients); resets."""
        u = self.hit.nonzero().flatten()
        gs = self.buf[u]
        self.buf.index_fill_(0, u, 0.0)
        self.hit.zero_()
        return u, gs


def parse_models(spec):
    out = []
    for item in spec.split(";"):
        lr, seed, k, P, m = item.split(",")
        k = int(k)
        out.append({"lr": float(lr), "seed": int(seed), "k": k, "P": int(P),
                    "margin": float(m), "nrand": min(2, k // 2)})
    return out


def model_name(a, ms):
    if a.arch == "dense":
        base = f"dense baseline {a.dense_layers} layers, MLP {a.dense_mlp}"
    elif a.arch == "pk":
        lay = f"{a.dense_layers} layers, MLP {a.dense_mlp}, layers {a.pk_layers}"
        C1, C2 = (int(v) for v in a.pk_C.split(","))
        if a.pk_dense_h:
            base = f"dense {lay} with MLP {a.pk_dense_h}"
        elif a.pk_zero:
            base = f"{lay} without MLP (control)"
        else:
            base = (f"tiny remote experts {lay}: bank {C1}x{C2}={C1 * C2:,}, "
                    f"{a.pk_heads} heads x {a.pk_k} picks, hidden {a.pk_h}, "
                    f"product keys (dk {a.pk_dk}, top {a.pk_topn})")
        if a.expert_wd == "used":
            base += ", decay only used experts"
        if a.sparse_adam:
            base += ", sparse Adam on experts"
        if a.sparse_bank:
            base += ", sparse bank updates (picked rows only)"
        if a.pk_shared:
            base += ", one bank shared by all pk layers"
        if not (a.pk_dense_h or a.pk_zero) and a.pk_bal != 0.01:
            base += f", key balance {a.pk_bal}"
    elif a.arch == "chain":
        C1, C2 = (int(v) for v in a.pk_C.split(","))
        lay = f"{a.dense_layers} layers, MLP {a.dense_mlp}"
        loop_ = (f"passes {a.chain_pmin}..{a.chain_pmax}"
                 if a.chain_pmax > a.chain_pmin else
                 f"{a.chain_pmin} pass" + ("es" if a.chain_pmin > 1 else ""))
        if a.pk_dense_h:
            base = f"dense {lay}, last layer MLP {a.pk_dense_h}, {loop_}"
        else:
            base = (f"chained tiny remote experts {lay}, last layer looped "
                    f"({loop_}): bank {C1}x{C2}={C1 * C2:,}, {a.pk_heads} "
                    f"heads x {a.pk_k} picks per pass, hidden {a.pk_h}, "
                    + ("pointer rows" if not a.chain_no_pointers
                       and a.chain_pmax > 1 else "no pointers")
                    + (", keys on device" if a.chain_keys_device else
                       ", keys on server"))
            if a.chain_gate == "relu":
                base += ", ReLU gates"
            if a.chain_dyn_target:
                base += (f", dynamic count: average {a.chain_dyn_target:g} of "
                         f"{a.pk_heads * a.pk_k} slots open per pass, count "
                         f"votes")
            if a.chain_rep_pen:
                base += (", never re-picks an expert"
                         if math.isinf(a.chain_rep_pen) else
                         f", repeat penalty {a.chain_rep_pen:g}")
        if a.chain_pmax > a.chain_pmin:
            base += (", exits uniform, gradient through " +
                     (f"last {a.chain_window} passes" if a.chain_window
                      else "all passes") +
                     f", ragged every {a.chain_ragged_every}")
        if a.sparse_bank:
            base += ", sparse bank updates"
        return f"{base}, lr {ms['lr']}, seed {ms['seed']}"
    elif a.arch == "moe":
        # suffixes apply to both branches (they used to bind to the
        # skeleton string only, so MoE names lost them)
        base = ((f"standard mixture of experts, hidden {a.moe_h}, top-"
                 f"{a.moe_top}, balancing {a.moe_alpha}") if a.moe_top else
                "mixture-of-experts skeleton without experts")
        base += ((", MLP 1/2 after reader 1" if a.core == "post" else "")
                 + (", best-of-k label routing"
                    if a.moe_top and a.moe_route == "labels" else ""))
    elif a.mode == "off":
        base = "bank off control"
    elif a.mode == "random":
        base = "random expert control"
    else:
        base = f"{READNAME[a.reader]}, {SKIPNAME[a.skip]}"
        if a.reader == "RB":
            base = f"attention-expert bank of {a.abank}, {SKIPNAME[a.skip]}"
        if a.experts:
            base += f", {a.experts} MLP experts"
        if a.core == "post":
            base += ", MLP 1/2 after reader 1"
        if a.balance_rate:
            base += f", balancing offsets {a.balance_rate}"
        if a.expert_wd == "used":
            base += ", decay only used experts"
        if a.mode == "soft":
            base += f", softmax-weighted routing (balancing {a.soft_alpha})"
        if a.winner_only:
            base += ", candidate loss on the best candidate only"
        if a.cand_through_c:
            base += ", candidates judged after final attention"
        if a.no_stop:
            base += ", no stop"
        if a.zero_experts:
            base += ", expert outputs zeroed (loop control)"
        if a.banks > 1:
            base += f", {a.banks} unshared banks (one per pass)"
        if a.top > 1:
            base += f", top-{a.top} experts per pass"
        if a.exp_h != 2:
            base += f", expert hidden {a.exp_h}"
        if a.weight == "full":
            base += ", expert weights sum to 1"
        if a.min_passes:
            base += (f", {a.min_passes} forced passes for {a.force_steps} "
                     f"steps" + (f" then fading over {a.fade_steps}"
                                 if a.fade_steps else ""))
        for f_, nm_ in ((a.frac_pos, "fractional positions"),
                        (a.cand_detach, "candidate losses train experts only"),
                        (a.core_attn, "core attention"),
                        (a.ctx_slots, "contextual byte slots"),
                        (a.final_attn, "final attention")):
            if f_:
                base += ", " + nm_
    return (f"{base}, lr {ms['lr']}, k {ms['k']}, passes {ms['P']}, "
            f"margin {ms['margin']}, seed {ms['seed']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reader", default="R1")
    ap.add_argument("--skip", default="K0")
    ap.add_argument("--mode", default="router")
    ap.add_argument("--core", default="pre", choices=("pre", "post"),
                    help="post = MLP 1/2 after reader 1 (they see context)")
    ap.add_argument("--balance-rate", type=float, default=0.0,
                    help="loss-free balancing (Wang et al. 2024): per-expert "
                    "offsets on the router's choice, moved by this much per "
                    "step toward equal use (0 = off)")
    ap.add_argument("--frac-pos", action="store_true",
                    help="slot j of byte b at RoPE position b + j/S")
    ap.add_argument("--cand-detach", action="store_true",
                    help="candidate/router losses train only experts+router")
    ap.add_argument("--no-stop", action="store_true",
                    help="soft: <stop> never chosen, not in the softmax")
    ap.add_argument("--zero-experts", action="store_true",
                    help="soft control: expert outputs zero, pass token fixed")
    ap.add_argument("--banks", type=int, default=1,
                    help="soft: unshared banks, pass j uses bank j %% banks")
    ap.add_argument("--top", type=int, default=1,
                    help="soft: experts per pass (probability-weighted sum)")
    ap.add_argument("--cand-through-c", action="store_true",
                    help="labels judged after final attention C")
    ap.add_argument("--exp-h", type=int, default=2,
                    help="expert hidden width (expert model)")
    ap.add_argument("--weight", default="prob", choices=("prob", "full"),
                    help="soft: expert weight = probability, or weights "
                    "summing to 1 (renormalized / straight-through)")
    ap.add_argument("--winner-only", action="store_true",
                    help="candidate loss trains only the best tried candidate")
    ap.add_argument("--min-passes", type=int, default=0,
                    help="forced passes: <stop> not allowed on the first N "
                    "passes during training (eval never forces)")
    ap.add_argument("--force-steps", type=int, default=0,
                    help="steps with the full --min-passes")
    ap.add_argument("--fade-steps", type=int, default=0,
                    help="then the minimum falls linearly to 0 over this many "
                    "steps (per byte: floor(m) passes + 1 more with "
                    "probability frac(m))")
    ap.add_argument("--soft-alpha", type=float, default=0.01,
                    help="--mode soft: balancing loss weight")
    ap.add_argument("--moe-route", default="softmax",
                    choices=("softmax", "labels"))
    ap.add_argument("--core-attn", action="store_true",
                    help="A: attention between MLP 1 and MLP 2 (needs --core post)")
    ap.add_argument("--ctx-slots", action="store_true",
                    help="B: reader 2 reads core states in byte slots (R2)")
    ap.add_argument("--final-attn", action="store_true",
                    help="C: attention over final states after the passes")
    ap.add_argument("--expert-wd", default="all", choices=("all", "used"),
                    help="used = weight decay only on experts that got a "
                    "gradient this step (MLP and attention experts)")
    ap.add_argument("--seed-streams", default="slot", choices=("slot", "seed"))
    ap.add_argument("--dense-layers", type=int, default=5)
    ap.add_argument("--dense-mlp", type=int, default=176)
    ap.add_argument("--moe-h", type=int, default=2,
                    help="moe: expert hidden width (count fills 270K)")
    ap.add_argument("--moe-top", type=int, default=1)
    ap.add_argument("--moe-alpha", type=float, default=0.01)
    ap.add_argument("--pk-layers", default="1,3",
                    help="pk: layers whose MLP is a remote tiny-expert layer")
    ap.add_argument("--pk-C", default="128,128",
                    help="pk: key table sizes C1,C2 (bank = C1 x C2 per layer)")
    ap.add_argument("--pk-heads", type=int, default=4)
    ap.add_argument("--pk-k", type=int, default=2, help="pk: picks per head")
    ap.add_argument("--pk-h", type=int, default=2, help="pk: expert hidden")
    ap.add_argument("--pk-dk", type=int, default=32)
    ap.add_argument("--pk-topn", type=int, default=8)
    ap.add_argument("--pk-dense-h", type=int, default=0,
                    help="pk: local MLP of this hidden in the pk layers "
                         "instead of experts (dense baseline)")
    ap.add_argument("--pk-bal", type=float, default=0.01,
                    help="pk: balance loss weight on the full key tables")
    ap.add_argument("--sparse-adam", action="store_true",
                    help="pk: step an expert's weights and Adam moments only "
                         "when it got a gradient (own step count per expert)")
    ap.add_argument("--dense-bank-grad", action="store_true",
                    help="--sparse-bank: add picked-row gradients into one "
                         "bank-sized fp32 buffer (no per-micro-batch sort "
                         "merge; same sums)")
    ap.add_argument("--bank16", action="store_true",
                    help="chain + --sparse-bank + --bf16: expert rows are "
                         "fetched from a 16-bit copy of the bank refreshed "
                         "each step (the matmuls round them anyway)")
    ap.add_argument("--ema-bank", action="store_true",
                    help="--sparse-bank: the EMA copies average the bank too "
                         "(default: EMA evals use the live bank)")
    ap.add_argument("--ema-bank-cpu", action="store_true",
                    help="--ema-bank: keep the bank's EMA copy in CPU memory "
                         "(saves its GPU memory; the update copies the bank "
                         "to the CPU in row chunks; EMA evals move it back)")
    ap.add_argument("--ema-bank-every", type=int, default=1,
                    help="--ema-bank-cpu: update the CPU EMA bank every K "
                         "steps with decay**K (same average, less copying)")
    ap.add_argument("--sparse-bank", action="store_true",
                    help="pk: the bank gets NO dense gradient; backward hands "
                         "over the picked rows only, summed per expert, and a "
                         "row-wise Adam (own step count per expert, decay on "
                         "used rows) updates just those rows; no EMA copy of "
                         "the bank (EMA evals read the live bank)")
    ap.add_argument("--pk-shared", action="store_true",
                    help="pk: all pk layers read one bank (experts + keys)")
    ap.add_argument("--chain-pmin", type=int, default=4,
                    help="chain: minimum passes of the looped last layer")
    ap.add_argument("--chain-pmax", type=int, default=32)
    ap.add_argument("--chain-window", type=int, default=8,
                    help="chain: gradient through the last N passes (0 = all)")
    ap.add_argument("--chain-ragged-every", type=int, default=4,
                    help="chain: every Nth micro-batch draws a stop pass per "
                         "token (0 = never)")
    ap.add_argument("--chain-no-pointers", action="store_true",
                    help="chain: route every pass from the state alone")
    ap.add_argument("--chain-keys-device", action="store_true",
                    help="chain: count the key tables as device weights")
    ap.add_argument("--chain-bal-stride", type=int, default=8,
                    help="chain: balance softmax on every Nth position")
    ap.add_argument("--chain-eval-passes", type=int, default=0,
                    help="chain: passes in evals (0 = --chain-pmax)")
    ap.add_argument("--chain-gate", default="sigmoid", choices=("sigmoid", "relu"),
                    help="chain: gate shape; relu = max(0, scale*score+offset) "
                         "(ReMoE), a pick with gate 0 is not fetched")
    ap.add_argument("--chain-bal-cand", action="store_true",
                    help="chain: balance-loss gradient only into each position's "
                         "top-n candidate key rows (no pull on unpicked rows)")
    ap.add_argument("--chain-gs-min", type=float, default=0.0,
                    help="chain: clamp each head's gate scale to >= this after "
                         "every step (0 = off)")
    ap.add_argument("--chain-out-bias", action="store_true",
                    help="chain: learned per-token output offset (V numbers)")
    ap.add_argument("--chain-key-unit", action="store_true",
                    help="chain: rescale key rows to unit RMS after every step "
                         "(the router uses only their direction; growth would "
                         "only shrink their effective learning rate)")
    ap.add_argument("--chain-key-spread", type=float, default=0.0,
                    help="chain: penalty weight on key-row pairs above "
                         "--chain-key-thr cosine (te_chain.key_spread_penalty)")
    ap.add_argument("--chain-key-thr", type=float, default=0.97)
    ap.add_argument("--chain-head-bias", action="store_true",
                    help="chain: fixed orthogonal query direction per head times "
                         "a learned strength per key table (start 1)")
    ap.add_argument("--chain-att-experts", action="store_true",
                    help="chain: every pass also picks pk_heads bank experts "
                         "through a second router and uses them as 2-wide "
                         "attention heads (te_chain.att_remote)")
    ap.add_argument("--chain-att-window", type=int, default=64,
                    help="chain: tokens an attention expert reads back")
    ap.add_argument("--chain-pass-rot", action="store_true",
                    help="chain: rotate the expert input by the pass number "
                         "(learned scale pr)")
    ap.add_argument("--rewarm-from", type=int, default=-1,
                    help="continuation: learning rate multiplied by a linear "
                         "ramp 0 -> 1 over --rewarm-steps starting at this step")
    ap.add_argument("--rewarm-steps", type=int, default=200)
    ap.add_argument("--chain-pass-offset", action="store_true",
                    help="chain: learned gate offset per pass and head")
    ap.add_argument("--key-eps", type=float, default=1e-8,
                    help="Adam eps of the key tables ka, kb (2026-12-15: 59%% of "
                         "ka's sqrt(v) was below 1e-8, so eps braked those rows)")
    ap.add_argument("--measure-keys", type=int, default=0,
                    help="chain: after resuming, run N micro-batches at pmax "
                         "passes without training, print a keyprobe line "
                         "(te_keyprobe.py) and exit")
    ap.add_argument("--health", action="store_true",
                    help="chain: router / bank health line (JSON) at every eval")
    ap.add_argument("--chain-dyn-target", type=float, default=0.0,
                    help="chain + relu: dynamic count; the heads x picks are "
                         "candidate slots, open ones (gate > 0) are fetched, "
                         "L1 with a controlled coefficient (x1.2 per step, "
                         "ReMoE) holds the average open slots per token per "
                         "pass at this target; experts cast a count vote for "
                         "the next pass")
    ap.add_argument("--chain-dyn-control", default="bias", choices=("bias", "l1"),
                    help="dynamic count controller: bias = a gate offset per "
                         "model moved --chain-dyn-step per step toward the "
                         "target (can reopen closed gates); l1 = ReMoE's L1 "
                         "with a x1.2 per step coefficient (collapsed to 0 "
                         "open slots in the CPU test, 2026-12-11)")
    ap.add_argument("--chain-dyn-step", type=float, default=0.3,
                    help="bias controller: offset step per unit of relative "
                         "count error, in units of the gate scores' spread")
    ap.add_argument("--chain-dyn-rate", type=float, default=0.01,
                    help="bias controller: learning rate of the drift term "
                         "(cancels a steady push of the gates; 0 = off), in "
                         "units of the gate scores' spread")
    ap.add_argument("--chain-rep-decay", type=float, default=0.0,
                    help="soft repeat ban with decay: penalty x decay^(passes ago - 1)")
    ap.add_argument("--chain-rep-pen", type=float, default=0.0,
                    help="chain: repeat penalty in gate-score units (scores "
                         "-2..2), subtracted when picking from experts this "
                         "token already picked (earlier pass or earlier head "
                         "of this pass); inf = never re-pick; 0 = off")
    ap.add_argument("--accum", type=int, default=1,
                    help="micro-batches (each --batch windows) summed into "
                         "one optimizer step")
    ap.add_argument("--sched", choices=("cosine", "wsd"), default="cosine",
                    help="after warmup: cosine to 10%%, or wsd = constant, "
                         "then a straight line to 0 over --decay-frac of "
                         "--total-steps (warmup-stable-decay)")
    ap.add_argument("--decay-frac", type=float, default=0.15)
    ap.add_argument("--total-steps", type=int, default=0,
                    help="wsd: length of the whole schedule (default "
                         "--steps); a continuation run keeps the same line")
    ap.add_argument("--train-on-cpu", action="store_true",
                    help="keep the training tokens memory-mapped on the CPU "
                         "(large corpora); windows are copied per step")
    ap.add_argument("--tokens", action="store_true",
                    help="train on tokens_*.npy from te_tok.py (pk arch); "
                         "also reports validation bits per byte")
    ap.add_argument("--pk-zero", action="store_true",
                    help="pk: no MLP at all in the pk layers (control)")
    ap.add_argument("--arch", default="expert",
                    choices=("expert", "dense", "moe", "pk", "chain"),
                    help="dense = te_dense.py baseline (same trainer/data/eval)")
    ap.add_argument("--ema", default="",
                    help="comma list of EMA decays; each EMA copy of the "
                         "weights is evaluated at the end beside the raw weights")
    ap.add_argument("--replicas", type=int, default=1,
                    help="Local SGD: consecutive groups of this many models "
                         "(give them the same seed) are averaged every "
                         "--sync-every steps")
    ap.add_argument("--sync-every", type=int, default=0)
    ap.add_argument("--epoch-sampling", action="store_true",
                    help="each model walks a fresh random permutation of "
                         "non-overlapping windows (random offset per epoch), "
                         "so one epoch sees every byte once; default draws "
                         "windows with replacement")
    ap.add_argument("--experts", type=int, default=0,
                    help="MLP bank size (0 = fill the 270K target)")
    ap.add_argument("--abank", type=int, default=0,
                    help="attention-expert bank size (reader RB)")
    ap.add_argument("--models", required=True)
    ap.add_argument("--data", default="stories_data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bank-eps", type=float, default=1e-8,
                    help="Adam eps of the row-sparse expert tables. At 4.19M "
                         "experts sqrt(v) of a bank row is ~1e-12, so 1e-8 "
                         "turns Adam's step into ~1e-5 of normal while weight "
                         "decay keeps shrinking the row (2026-12-14)")
    ap.add_argument("--reset-data", action="store_true",
                    help="on resume keep weights/optimizer but restart the "
                         "data order (a new train file of unseen text)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--W", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-windows", type=int, default=256)
    ap.add_argument("--final-eval-windows", type=int, default=2048)
    ap.add_argument("--eval-chunk", type=int, default=128)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--model-chunk", type=int, default=0,
                    help="models per forward/backward chunk (0 = all); "
                         "same gradients, less memory")
    ap.add_argument("--time-from", type=int, default=50,
                    help="steps before this are left out of the steady ms/step")
    ap.add_argument("--profile-at", type=int, default=-1,
                    help="profile steps N..N+2 (torch.profiler) and print the "
                         "top operations by GPU time")
    ap.add_argument("--poison", type=int, default=-1,
                    help="test only: make this model's weights NaN at step 5")
    ap.add_argument("--head-chunk", type=int, default=8192,
                    help="chain: tokens per chunk of the head + loss (memory "
                         "saving, recomputes the logits in backward); 0 = "
                         "plain head + loss. Speed only, same math")
    ap.add_argument("--router-backward", default="picked",
                    choices=("picked", "table"),
                    help="chain: gate-score gradient through the picked key "
                         "rows only, or through the full key-score tables. "
                         "Speed only, same math")
    ap.add_argument("--speed-overrides", default="speed_overrides.json",
                    help="JSON {tag: [flags]} read at start if present: lets "
                         "a running runner switch speed-only paths for arms "
                         "it has not started yet (only --head-chunk and "
                         "--router-backward are allowed)")
    a = ap.parse_args()
    if os.path.exists(a.speed_overrides):
        extra = json.load(open(a.speed_overrides)).get(a.tag, [])
        names = [x for x in extra if str(x).startswith("--")]
        assert set(names) <= {"--head-chunk", "--router-backward"}, names
        if extra:
            a = ap.parse_args(list(os.sys.argv[1:]) + [str(x) for x in extra])
            print(f"speed overrides from {a.speed_overrides}: "
                  f"{' '.join(map(str, extra))}", flush=True)
    if a.threads:
        torch.set_num_threads(a.threads)
    out = a.out or f"/content/{a.tag}.pt"
    dev = torch.device(a.device)
    specs = parse_models(a.models)
    M = len(specs)
    P_max = 0 if a.mode == "off" else max(s["P"] for s in specs)
    k_max = max(s["k"] for s in specs)
    global T
    if a.arch == "dense":
        import te_dense as T
    if a.arch == "pk":
        import te_pk as T
    if a.arch == "chain":
        import te_chain as T
        T.HEAD_CHUNK, T.ROUTER_BACKWARD = a.head_chunk, a.router_backward
    if a.arch == "moe":
        import te_moe as T
    extra = {"core": a.core}
    if a.arch == "expert":
        extra.update(core_attn=a.core_attn, ctx_slots=a.ctx_slots,
                     final_attn=a.final_attn, frac_pos=a.frac_pos,
                     cand_detach=a.cand_detach, soft_alpha=a.soft_alpha,
                     winner_only=a.winner_only, no_stop=a.no_stop,
                     zero_experts=a.zero_experts, banks=a.banks, top=a.top,
                     cand_through_c=a.cand_through_c, h_exp=a.exp_h,
                     weight=a.weight)
    if a.arch == "dense":
        extra = {"layers": a.dense_layers, "h_mlp": a.dense_mlp}
    if a.arch == "pk":
        C1, C2 = (int(v) for v in a.pk_C.split(","))
        extra = {"layers": a.dense_layers, "h_mlp": a.dense_mlp,
                 "pk_layers": [int(v) for v in a.pk_layers.split(",") if v],
                 "C1": C1, "C2": C2, "pk_heads": a.pk_heads, "k": a.pk_k,
                 "h_exp": a.pk_h, "dk": a.pk_dk, "topn": a.pk_topn,
                 "dense_h": a.pk_dense_h, "zero": a.pk_zero,
                 "bal": a.pk_bal, "shared": a.pk_shared}
        if a.tokens:
            extra["V"] = json.load(open(f"{a.data}/tokens_meta.json"))["vocab"]
    if a.arch == "chain":
        C1, C2 = (int(v) for v in a.pk_C.split(","))
        extra = {"layers": a.dense_layers, "h_mlp": a.dense_mlp,
                 "C1": C1, "C2": C2, "pk_heads": a.pk_heads, "k": a.pk_k,
                 "h_exp": a.pk_h, "dk": a.pk_dk, "topn": a.pk_topn,
                 "dense_h": a.pk_dense_h, "bal": a.pk_bal,
                 "bal_stride": a.chain_bal_stride, "pmin": a.chain_pmin,
                 "pmax": a.chain_pmax, "window": a.chain_window,
                 "pointers": not a.chain_no_pointers,
                 "ragged_every": a.chain_ragged_every,
                 "keys_server": not a.chain_keys_device,
                 "eval_P": a.chain_eval_passes, "rep_pen": a.chain_rep_pen, "rep_decay": a.chain_rep_decay,
                 "gate": a.chain_gate, "dyn_target": a.chain_dyn_target,
                 "bal_cand": a.chain_bal_cand, "gs_min": a.chain_gs_min,
                 "out_bias": a.chain_out_bias,
                 "pass_offset": a.chain_pass_offset,
                 "head_bias": a.chain_head_bias,
                 "key_spread": a.chain_key_spread, "key_thr": a.chain_key_thr,
                 "att_experts": a.chain_att_experts,
                 "att_window": a.chain_att_window,
                 "pass_rot": a.chain_pass_rot}
        if a.tokens:
            extra["V"] = json.load(open(f"{a.data}/tokens_meta.json"))["vocab"]
    if a.arch == "moe":
        extra.update(h_exp=a.moe_h, top=a.moe_top, alpha=a.moe_alpha,
                     route=a.moe_route)
    c = T.Cfg(W=a.W, P_max=P_max, k_max=k_max, reader=a.reader, skip=a.skip,
              mode=a.mode, A=a.abank, E=a.experts or None, **extra)
    names = [model_name(a, s) for s in specs]
    print(f"config {c}  params per model {T.count(c):,}  models {M}",
          flush=True)
    for i, nm in enumerate(names):
        print(f"model {i}: {nm}", flush=True)

    hp = {"P": torch.tensor([s["P"] for s in specs], device=dev),
          "k": torch.tensor([s["k"] for s in specs], device=dev),
          "nrand": torch.tensor([s["nrand"] for s in specs], device=dev),
          "margin": torch.tensor([s["margin"] for s in specs], device=dev)}
    if a.balance_rate:
        assert a.arch == "expert" and a.mode == "router"
        assert a.replicas == 1, "offsets are not averaged across replicas"
        hp["bias"] = torch.zeros(M, c.E, device=dev)
        if c.A:
            hp["bias_a"] = torch.zeros(M, c.A, device=dev)
    if a.arch == "chain" and c.dyn:
        # count controller per model: gate offset moved toward the target
        # each step, or ReMoE's L1 coefficient (x1.2 or /1.2 per step);
        # counter of (open slots, token-passes) over the step
        if a.chain_dyn_control == "bias":
            hp["crate"] = torch.zeros(M, device=dev)    # drift rate
        else:
            hp["l1"] = torch.full((M,), 1e-8, device=dev)
        # (open slots, token-passes, gate-score sum, square sum)
        hp["open"] = torch.zeros(M, 4, device=dev)
    lr0 = torch.tensor([s["lr"] for s in specs], device=dev)
    if a.min_passes:
        assert a.arch == "expert" and a.mode in ("router", "soft")
        assert a.reader != "RB", "forced passes: not built for RB"
        assert a.min_passes <= min(s["P"] for s in specs)

    def min_passes_at(t):
        """Forced pass count at step t (float during the fade)."""
        if t < a.force_steps:
            return float(a.min_passes)
        if a.fade_steps and t < a.force_steps + a.fade_steps:
            return a.min_passes * (1 - (t - a.force_steps) / a.fade_steps)
        return 0.0

    unit = "tokens" if a.tokens else "bytes"
    assert not a.tokens or a.arch in ("pk", "chain"), \
        "--tokens: pk/chain arch only"
    if a.train_on_cpu:
        train = torch.from_numpy(np.load(f"{a.data}/{unit}_train.npy",
                                         mmap_mode="r"))
    else:
        train = torch.from_numpy(np.load(f"{a.data}/{unit}_train.npy")).to(dev)
    val = torch.from_numpy(np.load(f"{a.data}/{unit}_val.npy")).to(dev)
    # bytes of text per token (bits per byte); None for byte data
    tb_val = (torch.from_numpy(np.load(f"{a.data}/tokbytes_val.npy")).to(dev)
              if a.tokens else None)
    print(f"data: train {len(train):,} bytes, val {len(val):,} bytes",
          flush=True)

    p = T.init_params(c, [s["seed"] for s in specs], dev)
    opt = {n: (torch.zeros_like(t), torch.zeros_like(t)) for n, t in p.items()}
    # sparse Adam: per-expert step counts (M, E) for each expert table
    assert not (a.sparse_adam and a.sparse_bank)
    sparse = {n: torch.zeros(t.shape[:2], device=dev)
              for n, t in p.items()
              if (a.sparse_adam or a.sparse_bank) and a.arch in ("pk", "chain")
              and (T.is_expert(n) or (a.arch == "chain" and T.row_sparse(n)))}
    bank = {n for n in sparse if T.is_expert(n)} if a.sparse_bank else set()
    for n in bank:
        p[n].requires_grad_(False)
    emas = [float(v) for v in a.ema.split(",") if v]
    # without --ema-bank the bank has no EMA copy under --sparse-bank: EMA
    # entries point at the live bank tensor (EMA evals read the current bank)
    nobank_ema = set() if a.ema_bank else bank
    assert not a.ema_bank_cpu or (a.ema_bank and bank), \
        "--ema-bank-cpu: needs --ema-bank and --sparse-bank"
    cpu_ema = bank if a.ema_bank_cpu else set()
    pe = [{n: (t if n in nobank_ema else
               (t.detach().to("cpu").pin_memory() if dev.type == "cuda"
                else t.detach().to("cpu").clone()) if n in cpu_ema else
               t.detach().clone())
           for n, t in p.items()} for _ in emas]

    def ema_on_dev(e):
        # EMA params for an eval: CPU-kept bank copies go to the GPU
        return {n: (t.to(dev) if n in cpu_ema else t) for n, t in e.items()}
    dsink = ({n: DenseRows(p[n].shape[0] * p[n].shape[1], p[n].shape[2:], dev)
              for n in bank} if a.dense_bank_grad else {})
    assert not a.bank16 or (a.bf16 and a.arch == "chain"), \
        "--bank16: chain arch with --bf16"
    x16 = ({n: torch.empty(p[n].shape, dtype=torch.bfloat16, device=dev)
            for n in bank if n == "xb"} if a.bank16 else {})
    R = a.replicas
    assert M % R == 0, "models must split into whole replica groups"
    if R > 1:
        for gi in range(M // R):
            sd = {specs[gi * R + r]["seed"] for r in range(R)}
            assert len(sd) == 1, "replicas of a group must share the seed"
    # data stream per model: "slot" (old) also depends on the position in
    # --models; "seed" depends on the seed only, so the same seed sees the
    # same windows in every job (equal to "slot" whenever slot == seed)
    gens = [torch.Generator().manual_seed(
        10_000 + s["seed"] * 101 + (s["seed"] if a.seed_streams == "seed" else i))
        for i, s in enumerate(specs)]
    cgen = torch.Generator(device=dev).manual_seed(
        7 if a.arch == "chain" else sum(map(ord, a.tag)) * 31 + 7)
    dead = torch.zeros(M, dtype=torch.bool, device=dev)
    step = 0
    part = out + ".part"
    ep_saved = None
    if os.path.exists(part):
        # CPU, once: a GPU copy would stay allocated for the whole run
        st = torch.load(part, map_location="cpu", weights_only=False)
        with torch.no_grad():
            # warm start of a new part (2026-12-16): the attention router
            # starts as a copy of the MLP router, the attention output scale
            # and the pass rotation at 0, so the continued model starts
            # exactly where the checkpoint ended
            COPY = {"qa": "q", "gsa": "gs", "gba": "gb", "gpa": "gp"}
            ZERO = ("aso", "pr")
            for n in p:
                if n not in st["p"]:        # a tensor added at this resume
                    if COPY.get(n) in st["p"]:
                        p[n].copy_(st["p"][COPY[n]])
                        how = f"copied from {COPY[n]}"
                    elif n in ZERO:
                        p[n].zero_()
                        how = "set to 0"
                    else:
                        how = "kept at init"
                    print(f"resume: {n} not in checkpoint, {how}", flush=True)
                    continue
                p[n].copy_(st["p"][n])
                opt[n][0].copy_(st["m"][n])
                opt[n][1].copy_(st["v"][n])
        for g, s in zip(gens, st["gens"]):
            g.set_state(s.cpu())
        cgen.set_state(st["cgen"].cpu())
        dead = st["dead"].to(dev)
        step = st["step"]
        for key in ("bias", "bias_a", "l1", "crate"):
            if key in hp and key in st.get("bias", {}):
                hp[key].copy_(st["bias"][key])
        for e, saved in zip(pe, st.get("ema", [])):
            for n in e:
                if n not in nobank_ema:
                    e[n].copy_(saved[n] if n in saved else p[n])
        for n in sparse:
            sparse[n].copy_(st["sparse"][n])
        ep_saved = st.get("epoch")
        del st
        print(f"resumed from {part} at step {step}", flush=True)

    def save_part(dst=None):
        dst = dst or part
        tmp = dst + ".tmp"
        torch.save({"p": {n: t.detach() for n, t in p.items()},
                    "m": {n: o[0] for n, o in opt.items()},
                    "v": {n: o[1] for n, o in opt.items()},
                    "gens": [g.get_state() for g in gens],
                    "cgen": cgen.get_state(), "dead": dead, "step": step,
                    "ema": [{n: t for n, t in e.items()
                             if n not in nobank_ema}
                            for e in pe], "epoch": ep, "sparse": sparse,
                    "bias": {k_: hp[k_] for k_ in ("bias", "bias_a", "l1",
                                                   "crate")
                             if k_ in hp}},
                   tmp)
        os.replace(tmp, dst)

    nwin_tr = (len(train) - a.W - 1) // a.W
    ep = {"off": [0] * M, "pos": [0] * M, "n": [0] * M}
    if ep_saved is not None and not a.reset_data:
        ep = ep_saved

    perm = [None] * M          # rebuilt from (seed, model, epoch): not saved

    def epoch_perm(m):
        g = torch.Generator().manual_seed(
            1_000_003 * (specs[m]["seed"] + 1) + 7919 * m + ep["n"][m])
        off = int(torch.randint(0, a.W, (1,), generator=g))
        return torch.randperm(nwin_tr, generator=g), off

    def starts_epoch(m, g):
        out, need = [], a.batch
        while need:
            if ep["pos"][m] >= nwin_tr or ep["n"][m] == 0:
                ep["n"][m] += 1
                ep["pos"][m] = 0
                perm[m] = None
            if perm[m] is None:
                perm[m], ep["off"][m] = epoch_perm(m)
            take = perm[m][ep["pos"][m]:ep["pos"][m] + need]
            ep["pos"][m] += len(take)
            need -= len(take)
            out.append(take * a.W + ep["off"][m])
        return torch.cat(out) if len(out) > 1 else out[0]

    def batch():
        # window starts are drawn on the CPU; the CPU data path reads them
        # there (a GPU round trip would wait for the previous micro-batch)
        if a.epoch_sampling:
            st = torch.stack([starts_epoch(m, g) for m, g in enumerate(gens)])
        else:
            st = torch.stack([torch.randint(0, len(train) - a.W - 1,
                                            (a.batch,), generator=g)
                              for g in gens])
        if a.train_on_cpu:
            ix = (st.cpu()[..., None] + torch.arange(a.W + 1)).numpy()
            w = torch.from_numpy(train.numpy()[ix].astype(np.int64)).to(dev)
        else:
            st = st.to(dev)
            w = train[st[..., None] + torch.arange(a.W + 1, device=dev)].long()
        return w[..., :-1], w[..., 1:]

    total = a.total_steps or a.steps
    dstart = int(total * (1 - a.decay_frac))     # wsd: first decay step

    def lr_at(s):
        if a.rewarm_from >= 0 and s >= a.rewarm_from:
            return min(1.0, (s - a.rewarm_from + 1) / a.rewarm_steps) * \
                lr_base(s)
        return lr_base(s)

    def lr_base(s):
        if s < a.warmup:
            return (s + 1) / a.warmup
        if a.sched == "wsd":
            # flat, then a straight line to 0 over the last decay_frac of
            # the WHOLE schedule (same line when a run is continued)
            return min(1.0, max(0.0, (total - s) / max(1, total - dstart)))
        f = (s - a.warmup) / max(1, a.steps - a.warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * f))

    sel_path = f"{a.data}/{unit}_select.npy"
    sel = (torch.from_numpy(np.load(sel_path)).to(dev)
           if os.path.exists(sel_path) else None)
    tb_sel = (torch.from_numpy(np.load(f"{a.data}/tokbytes_select.npy")).to(dev)
              if a.tokens and sel is not None else None)

    def evaluate(nwin, p=p, data=None):
        """Honest evaluation on the first nwin non-overlapping val windows
        (same windows for every model and every eval)."""
        idx = torch.arange(nwin, device=dev) * a.W
        tot = torch.zeros(M, device=dev)
        pas = torch.zeros(M, device=dev)
        cnt = torch.zeros(M, c.E + 1 + c.A, device=dev)
        ext = None
        gate = torch.zeros(M, device=dev)
        n = 0
        nbytes = 0
        tb = (tb_val if data is None else tb_sel) if a.tokens else None
        for i in range(0, nwin, a.eval_chunk):
            j = idx[i:i + a.eval_chunk]
            src = val if data is None else data
            if tb is not None:      # text bytes of the predicted tokens
                nbytes += int(tb[j[:, None] + 1 + torch.arange(
                    a.W, device=dev)].long().sum())
            w = src[j[:, None] + torch.arange(a.W + 1, device=dev)].long()
            w = w[None].expand(M, *w.shape)
            res_ = T.eval_seq(c, p, hp, w[..., :-1], w[..., 1:],
                              gen=torch.Generator(device=dev).manual_seed(99))
            l, ps, ct = res_[:3]
            if len(res_) > 3:     # chain: summed loss after each mark pass
                ext = res_[3] if ext is None else ext + res_[3]
            tot += l.sum(dim=(1, 2))
            pas += ps.sum(dim=(1, 2))
            cnt += ct
            n += l.shape[1] * l.shape[2]
        bpb = tot / (math.log(2) * nbytes) if nbytes else None
        if ext is not None:   # per mark: bits per byte, or nats per token
            ext = ext / (math.log(2) * nbytes) if nbytes else ext / n
        return tot / n, pas / n, cnt, bpb, ext

    hstate = {}

    def health():
        if not (a.health and a.arch == "chain"):
            return
        try:
            import te_health
            te_health.report(c, p, val, a.W, step, hstate, sparse, opt)
        except Exception as e:          # logging must never stop training
            print(f"health failed: {type(e).__name__}: {e}", flush=True)

    def eval_report(tag, nwin, params=None, data=None):
        t0 = time.time()
        with torch.no_grad():
            vl, vp, cnt, bpb, ext = evaluate(nwin, params or p, data)
        res = []
        for m in range(M):
            used = int((cnt[m, :c.E] > 0).sum()) if c.E else 0
            tot = cnt[m, :c.E].sum().clamp(min=1)
            used01 = int((cnt[m, :c.E] / tot > 0.001).sum()) if c.E else 0
            r = {"model": m, "name": names[m], "step": step,
                 "val_nats_per_byte": round(vl[m].item(), 5),
                 "mean_passes": round(vp[m].item(), 3),
                 "experts_used": used, "experts_over_0.1pct": used01,
                 "frozen_nonfinite": bool(dead[m])}
            if bpb is not None:
                r["val_bits_per_byte"] = round(bpb[m].item(), 5)
            if ext is not None:
                r["val_at_passes"] = {str(k_): round(v_, 5) for k_, v_ in
                                      zip(c.marks(), ext[m].tolist())}
            if c.A:
                ca = cnt[m, c.E + 1:]
                r["attention_experts_used"] = int((ca > 0).sum())
                r["attention_expert_shares"] = [
                    round(v, 4) for v in (ca / ca.sum().clamp(min=1)).tolist()]
            res.append(r)
            print(f"{tag} step {step} model {m} val {vl[m].item():.4f} "
                  + (f"bpb {bpb[m].item():.4f} " if bpb is not None else "")
                  + 
                  f"passes {vp[m].item():.2f} used {used}/{c.E} "
                  f"(>0.1%: {used01})"
                  + (f" attention used {r['attention_experts_used']}/{c.A}"
                     if c.A else "")
                  + (" | after passes " + " ".join(
                      f"{k_}:{v_:.4f}" for k_, v_ in r["val_at_passes"].items())
                     if ext is not None else "")
                  + f"{' FROZEN' if dead[m] else ''}",
                  flush=True)
        print(f"{tag} took {time.time() - t0:.1f}s over {nwin} windows",
              flush=True)
        return res

    times = []
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16
                         and dev.type == "cuda")
    prof = None
    probe = None
    if a.measure_keys:
        import te_keyprobe
        probe = te_keyprobe.Probe(c, p)
        T.PROBE = probe
        a.accum = a.measure_keys
    while step < a.steps:
        if step == a.profile_at:
            prof = torch.profiler.profile(activities=[
                torch.profiler.ProfilerActivity.CPU] + (
                [torch.profiler.ProfilerActivity.CUDA] if dev.type == "cuda"
                else []))
            prof.__enter__()
        if prof is not None and step == a.profile_at + 3:
            prof.__exit__(None, None, None)
            ka = prof.key_averages()
            for key in ("self_cuda_time_total", "self_device_time_total",
                        "self_cpu_time_total"):
                try:
                    print(f"PROFILE steps {a.profile_at}..{a.profile_at + 2} "
                          f"sorted by {key}\n" + ka.table(sort_by=key,
                                                          row_limit=45),
                          flush=True)
                    break
                except Exception:
                    continue
            prof = None
        t0 = time.time()
        if a.sched == "wsd" and step == dstart and 0 < step:
            # resume point before the decay: weights, optimizer, data state
            save_part()
            shutil.copyfile(part, f"{out}.stable{step}.part")
            print(f"saved stable checkpoint {out}.stable{step}.part", flush=True)
        if step == 5 and a.poison >= 0:
            with torch.no_grad():
                p["m1g"][a.poison] = float("nan")
        for t in p.values():
            t.grad = None
        want = (step + 1) % a.log_every == 0 or step == 0
        diags, mparts = [], []
        sink = dict(dsink)
        anchor = torch.zeros((), device=dev, requires_grad=True)
        if "open" in hp:
            hp["open"].zero_()
        for n, t16 in x16.items():      # this step's 16-bit bank copy
            t16.copy_(p[n])
        ch = a.model_chunk or M
        if a.arch == "chain":
            # pass count per micro-batch, uniform over pmin..pmax, stratified
            # over the step's micro-batches (each stratum used once)
            span = c.pmax - c.pmin + 1
            sp = torch.randperm(a.accum, generator=cgen, device=dev).tolist()
            su = torch.rand(a.accum, generator=cgen, device=dev).tolist()
            Ts = [c.pmin + min(span - 1, int((sp[j] + su[j]) / a.accum * span))
                  for j in range(a.accum)]
        for mb in range(a.accum):
          x, y = batch()
          parts = []
          for i in range(0, M, ch):
            sl = slice(i, i + ch)
            pc = {n: t[sl] for n, t in p.items()}
            if bank:
                pc["_sink"] = (sink, i, anchor)
            for n, t16 in x16.items():
                pc[f"_{n}16"] = t16[sl]
            hc = {n: v[sl] for n, v in hp.items()}
            if a.arch == "chain":
                hc["T"] = Ts[mb] if probe is None else c.pmax
                re_ = c.ragged_every
                hc["ragged"] = bool(re_) and c.pmax > c.pmin and \
                    (step * a.accum + mb) % re_ == re_ - 1 and probe is None
            mp = min_passes_at(step) if a.min_passes else 0.0
            if mp > 0:  # training only; hp itself (used by eval) never has it
                u = torch.rand(x[sl].shape, device=dev, generator=cgen)
                hc["force"] = (math.floor(mp)
                               + (u < mp - math.floor(mp)).long())
            with amp:
                tok, valid = T.rollout(c, pc, hc, x[sl], y[sl], gen=cgen)
                o = T.forward(c, pc, hc, tok, valid, y[sl], gen=cgen)
                lbc, lcc, lrc = T.losses(c, o)
            tc = lbc + lcc + lrc
            if probe is not None:
                ks = [p["ka"], p["kb"]]
                probe.phase = "lm"
                probe.add_key_grads("lm", torch.autograd.grad(
                    lbc.sum(), ks, retain_graph=True, allow_unused=True))
                probe.phase = "bal"
                probe.add_key_grads("bal", torch.autograd.grad(
                    lrc.sum(), ks, allow_unused=True))
                probe.phase = "fwd"
                probe.end_batch()
                del o, tok, valid
                probe.steer.append(te_keyprobe.steer_test(c, p, x[sl][:, :4]))
                print(f"keyprobe micro-batch {mb + 1}/{a.accum} done", flush=True)
                continue
            skipm = dead[sl] | ~torch.isfinite(tc)
            if a.balance_rate:      # after the pass: this step used bias(t)
                balance(c, hc, tok, valid, a.balance_rate, skipm)
            (torch.where(skipm, 0.0, tc).sum() / a.accum).backward()
            parts.append(torch.stack([lbc, lcc, lrc]).detach())
            if want and mb == 0:
                diags.append(diag(c, hc, o, tok, valid))
            del o, tok, valid
          if parts:
              mparts.append(torch.cat(parts, 1))
          for n, lst in sink.items():   # merge picked rows per micro-batch
              if isinstance(lst, list) and len(lst) > 1:
                  ids = torch.cat([l_[0] for l_ in lst])
                  u, inv = torch.unique(ids, return_inverse=True)
                  gr = torch.cat([l_[1] for l_ in lst])
                  gs = torch.zeros(len(u), *gr.shape[1:], device=dev)
                  gs.index_add_(0, inv, gr)
                  sink[n] = [(u, gs)]
                  del ids, inv, gr
        if probe is not None:
            T.PROBE = None
            print("keyprobe " + json.dumps(probe.report()), flush=True)
            return
        lb, lc, lr_ = torch.stack(mparts).mean(0)
        tot = lb + lc + lr_
        bad = ~torch.isfinite(tot)
        if bad.any():
            newly = bad & ~dead
            for m in newly.nonzero().flatten().tolist():
                print(f"model {m} loss non-finite at step {step}: FROZEN "
                      f"({names[m]})", flush=True)
            dead |= bad
        alive = (~dead).float()
        with torch.no_grad():
            gn = torch.zeros(M, device=dev)
            for t in p.values():
                if t.grad is not None:
                    t.grad.nan_to_num_(0.0, 0.0, 0.0)
                    gn += t.grad.float().pow(2).flatten(1).sum(1)
            rows = {}           # --sparse-bank: picked rows, summed per expert
            for n, lst in sink.items():
                if isinstance(lst, DenseRows):
                    u, gs = lst.take()
                    if not len(u):
                        continue
                    gs.nan_to_num_(0.0, 0.0, 0.0)
                else:
                    if not lst:
                        continue
                    ids = torch.cat([l_[0] for l_ in lst])
                    gr = torch.cat([l_[1] for l_ in lst])
                    u, inv = torch.unique(ids, return_inverse=True)
                    gs = torch.zeros(len(u), *gr.shape[1:], device=dev)
                    gs.index_add_(0, inv, gr).nan_to_num_(0.0, 0.0, 0.0)
                    del ids, gr, inv
                # a fetched row whose gradient is exactly 0 (e.g. a pointer
                # row when every slot of the token's next pass is closed)
                # stays put, as in --sparse-adam (which tests grad != 0)
                nz = gs.flatten(1).ne(0).any(1)
                u, gs = u[nz], gs[nz]
                if not len(u):
                    continue
                rows[n] = (u, gs)
                gn.index_add_(0, u // p[n].shape[1],
                              gs.pow(2).flatten(1).sum(1))
            del sink
            gn = gn.sqrt()
            scale = (a.clip / (gn + 1e-6)).clamp(max=1.0) * alive
            lrm = lr0 * lr_at(step)
            bc1 = 1 - 0.9 ** (step + 1)
            bc2 = 1 - 0.95 ** (step + 1)
            for n, t in p.items():
                if t.grad is None:
                    continue
                sh = (M,) + (1,) * (t.dim() - 1)
                g = t.grad * scale.view(sh)
                m1, v1 = opt[n]
                if n in sparse:
                    # sparse Adam: only experts that got a gradient move
                    # (weights, moments, own step count); an idle expert
                    # does not coast on stale momentum
                    used = (t.grad != 0).flatten(2).any(-1)        # (M, E)
                    sparse[n] += used.float()
                    um = used.view(*used.shape, *([1] * (t.dim() - 2)))
                    m1.copy_(torch.where(um, 0.9 * m1 + 0.1 * g, m1))
                    v1.copy_(torch.where(um, 0.95 * v1 + 0.05 * g * g, v1))
                    cnt = sparse[n].clamp(min=1).view_as(um.float())
                    upd = (m1 / (1 - 0.9 ** cnt)) / (
                        (v1 / (1 - 0.95 ** cnt)).sqrt() + a.bank_eps)
                    wdn = 0.0 if (a.arch in ("pk", "chain")
                                  and T.no_decay(n)) else a.wd
                    upd = (upd + wdn * t) * um
                    t.sub_(upd * (lrm * alive).view(sh))
                    continue
                m1.mul_(0.9).add_(g, alpha=0.1)
                v1.mul_(0.95).addcmul_(g, g, value=0.05)
                upd = (m1 / bc1) / ((v1 / bc2).sqrt()
                                    + (a.key_eps if n in ("ka", "kb") else 1e-8))
                if a.arch in ("pk", "chain") and T.no_decay(n):
                    pass
                elif t.dim() >= 3 and n not in ("emb", "aemb"):
                    if a.expert_wd == "used" and (
                            n in EXPERT_W or (a.arch in ("pk", "chain")
                                              and T.is_expert(n))):
                        # decay only weights that got a gradient this step:
                        # an unused expert is not shrunk while it waits
                        upd = upd + a.wd * t * (t.grad != 0)
                    else:
                        upd = upd + a.wd * t
                t.sub_(upd * (lrm * alive).view(sh))
            for n, (u, gs) in rows.items():
                # row-wise Adam on the picked experts only (same math as
                # --sparse-adam: own step count, decay on used rows)
                t = p[n]
                tf = t.view(-1, *t.shape[2:])
                m1f = opt[n][0].view_as(tf)
                v1f = opt[n][1].view_as(tf)
                cnt = sparse[n].view(-1)
                mdl = u // t.shape[1]
                rs = (-1,) + (1,) * (gs.dim() - 1)
                g = gs * scale[mdl].view(rs)
                cnt.index_add_(0, u, torch.ones_like(u, dtype=cnt.dtype))
                lr_rows = (lrm * alive)[mdl]
                # chunked so the temporaries stay small at multi-million banks
                CH = 1 << 18
                for s0 in range(0, u.numel(), CH):
                    uc = u[s0:s0 + CH]
                    gc = g[s0:s0 + CH]
                    cu = cnt[uc].view(rs)
                    m_ = 0.9 * m1f[uc] + 0.1 * gc
                    v_ = 0.95 * v1f[uc] + 0.05 * gc * gc
                    w_ = tf[uc]
                    upd = (m_ / (1 - 0.9 ** cu)) / (
                        (v_ / (1 - 0.95 ** cu)).sqrt() + a.bank_eps) + a.wd * w_
                    tf.index_copy_(0, uc, w_ - upd * lr_rows[s0:s0 + CH].view(rs))
                    m1f.index_copy_(0, uc, m_)
                    v1f.index_copy_(0, uc, v_)
                    del m_, v_, w_, upd
                del g
            del rows
            if getattr(c, "gs_min", 0.0) > 0 and "gs" in p:
                p["gs"].data.clamp_(min=c.gs_min)   # gate rises with score
                if "gsa" in p:
                    p["gsa"].data.clamp_(min=c.gs_min)
            if a.chain_key_unit:
                for kn in ("ka", "kb"):
                    if kn in p:
                        kt = p[kn].data
                        kt.mul_(torch.rsqrt(kt.float().pow(2).mean(-1, keepdim=True)
                                            ).to(kt.dtype))
            if R > 1 and a.sync_every and ((step + 1) % a.sync_every == 0
                                           or step + 1 == a.steps):
                # Local SGD: average each group over its live replicas
                w = alive.view(M // R, R)
                w = w / w.sum(1, keepdim=True).clamp(min=1)
                for t in p.values():
                    g = t.view(M // R, R, *t.shape[1:])
                    ww = w.view(M // R, R, *([1] * (t.dim() - 1))).to(t.dtype)
                    keep = alive.view(M // R, R, *([1] * (t.dim() - 1))) > 0
                    # where, not multiply: a dead replica may hold NaN (0*NaN=NaN)
                    avg = (torch.where(keep, g, 0) * ww).sum(1, keepdim=True)
                    g.copy_(torch.where(keep, avg.expand_as(g), g))
            for d_, e in zip(emas, pe):
                # warmed-up decay: early steps do not keep the random init
                de = min(d_, (1 + step) / (10 + step))
                for n, t in p.items():
                    if n in nobank_ema:
                        continue
                    if n in cpu_ema:
                        K = a.ema_bank_every
                        if (step + 1) % K:
                            continue
                        dk = de ** K
                        CH = 1 << 18           # rows per chunk
                        for m in range(M):
                            if not alive[m]:
                                continue
                            tm, em = t[m], e[n][m]
                            for r0 in range(0, tm.shape[0], CH):
                                em[r0:r0 + CH].mul_(dk).add_(
                                    tm[r0:r0 + CH].detach().to("cpu"),
                                    alpha=1 - dk)
                        continue
                    sh = (M,) + (1,) * (t.dim() - 1)
                    # where, not multiply: a dead model may hold NaN (0*NaN=NaN)
                    e[n].copy_(torch.where(alive.view(sh) > 0,
                                           e[n] * de + (1 - de) * t.detach(), e[n]))
        if "open" in hp:
            open_avg = hp["open"][:, 0] / hp["open"][:, 1].clamp(min=1)
            if "l1" in hp:
                hp["l1"].mul_(torch.where(
                    dead, 1.0, 1.2 ** torch.sign(open_avg - c.dyn_target)))
            else:
                # step proportional to the relative error (capped): holds
                # the MEAN count at the target (a sign step holds the median;
                # the count has a long upper tail)
                # plus a learned drift rate (second integrator): the gates
                # keep being pushed open, so a pure step controller would
                # sit above the target by drift / step
                # steps are in units of the gate scores' spread (sd over
                # the running tokens' slots): the count's sensitivity to
                # the offset is ~1/spread, so the loop gain stays the same
                # when the scores spread out or the gate scale is learned
                # (2026-12-11: fixed steps were near their stability limit
                # on the real bank)
                ns = (hp["open"][:, 1] * (c.pk_heads * c.k)).clamp(min=1)
                mz = hp["open"][:, 2] / ns
                sz = (hp["open"][:, 3] / ns - mz * mz).clamp(min=0).sqrt()
                err = ((c.dyn_target - open_avg) / c.dyn_target).clamp(-1, 1)
                live_ = (~dead).float()      # a frozen model's offset stays
                # the drift rate is kept in spread units too (an absolute
                # one is oversized once the spread shrinks: CPU test)
                hp["crate"].add_(a.chain_dyn_rate * err * live_)
                with torch.no_grad():   # the offset is a weight (evals use it)
                    p["cb"].add_((a.chain_dyn_step * err + hp["crate"])
                                 * sz * live_)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t0
        if step >= a.time_from:
            times.append(dt)
        step += 1
        if step % a.log_every == 0 or step == 1:
            dg = {k: torch.cat([d[k] for d in diags]) for k in diags[0]}
            passes = dg["passes"]
            extra = ""
            if "agree" in dg:
                extra = (" | label=chain " + " ".join(
                    f"{v:.2f}" for v in dg["agree"].tolist()) +
                    " | random wins " + " ".join(
                    f"{v:.2f}" for v in dg["rand"].tolist()))
            if a.arch == "chain":
                extra += f" | T {sum(Ts) / len(Ts):.1f}"
            if "open" in hp:
                extra += " | open/pass " + " ".join(
                    f"{v:.2f}" for v in open_avg.tolist())
                extra += (" | l1 coef " + " ".join(
                    f"{v:.2e}" for v in hp["l1"].tolist()) if "l1" in hp else
                    " | count offset " + " ".join(
                    f"{v:+.3f}" for v in p["cb"].tolist()) +
                    " | gate sd " + " ".join(f"{v:.3f}" for v in sz.tolist()))
            ms = 1000 * (sum(times[-a.log_every:]) /
                         max(1, len(times[-a.log_every:])))
            print(f"step {step} {ms:.0f} ms | train byte (router chains) " +
                  " ".join(f"{v:.3f}" for v in lb.tolist()) +
                  " | cand " + " ".join(f"{v:.3f}" for v in lc.tolist()) +
                  " | router " + " ".join(f"{v:.3f}" for v in lr_.tolist()) +
                  " | passes " + " ".join(f"{v:.2f}" for v in
                                          passes.tolist()) + extra,
                  flush=True)
        if a.eval_every and step % a.eval_every == 0 and step < a.steps:
            eval_report("eval", a.eval_windows)
            health()
        if step % a.save_every == 0 and step < a.steps:
            save_part()

    final = eval_report("final", a.final_eval_windows)
    health()
    for d_, e in zip(emas, pe):
        fe = eval_report(f"final-ema{d_}", a.final_eval_windows,
                         ema_on_dev(e))
        for r, re_ in zip(final, fe):
            r[f"val_ema{d_}"] = re_["val_nats_per_byte"]
            for k_ in ("val_bits_per_byte", "val_at_passes"):
                if k_ in re_:
                    r[f"{k_}_ema{d_}"] = re_[k_]
    if sel is not None:          # for choosing among models; val reports
        nsw = min(a.final_eval_windows, len(sel) // a.W - 1)
        for nm_, prm in [("", p)] + [(f"_ema{d_}", ema_on_dev(e))
                                     for d_, e in zip(emas, pe)]:
            fs = eval_report(f"select{nm_}", nsw, prm, sel)
            for r, rs in zip(final, fs):
                r[f"select{nm_}"] = rs["val_nats_per_byte"]
                for k_ in ("val_bits_per_byte", "val_at_passes"):
                    if k_ in rs:
                        r[f"select{nm_}_{k_}"] = rs[k_]
    gates = T.skip_gate(c, p, torch.randn(M, 64, c.d, device=dev)).tolist()
    for r, g in zip(final, gates):
        r["mean_gate_on_noise"] = round(g, 4)
    torch.save({"p": {n: t.detach().to(torch.bfloat16).cpu()
                      for n, t in p.items()},
                "ema": {str(d_): {n: t.detach().to(torch.bfloat16).cpu()
                                  for n, t in e.items()
                                  if n not in nobank_ema}
                        for d_, e in zip(emas, pe)},
                "cfg": vars(c), "specs": specs, "names": names,
                "bias": {k_: hp[k_].cpu() for k_ in ("bias", "bias_a", "l1",
                                                     "crate")
                         if k_ in hp},
                "final": final}, out)
    # keep the final full-precision state (fp32 + EMA + offsets). Written
    # straight to .final.part and read back: on Google Drive, saving to
    # .part and renaming it at once kept the older step-7000 copy as the
    # "final" (design4m_rfix, 2026-12-15)
    fin = out + ".final.part"
    save_part(fin)
    got = torch.load(fin, map_location="cpu", weights_only=False,
                     mmap=True)["step"]
    assert got == step, f"{fin} holds step {got}, expected {step}"
    print(f"saved final state {fin} at step {got}", flush=True)
    if os.path.exists(part):
        os.remove(part)
    print("RESULTS " + json.dumps(final), flush=True)
    ms = 1000 * sum(times) / max(1, len(times))
    print(f"steady {ms:.1f} ms/step over {len(times)} steps", flush=True)
    if dev.type == "cuda":
        print(f"peak memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
              flush=True)
    print(f"\ndone: {a.tag} {M} models, best val " +
          f"{min(r['val_nats_per_byte'] for r in final):.4f}", flush=True)


EXPERT_W = ("xg", "xu", "xd", "Ab", "Ob")


@torch.no_grad()
def balance(c, hp, tok, valid, rate, dead):
    """Loss-free balancing (Wang et al. 2024, used in DeepSeek-V3): count how
    often each expert was chosen in this batch's chains; raise the offset of
    every expert used less than the average by `rate`, lower the others.
    hp holds views into the full tensors, so this updates them in place."""
    M = tok.shape[0]
    go = valid[..., 1:].reshape(M, -1)
    r = (tok[..., 1:] - T.NB).clamp(min=0).reshape(M, -1)
    for key, ids, n in (("bias", r % c.E, c.E), ("bias_a", r // c.E, c.A)):
        if key not in hp:
            continue
        load = torch.zeros(M, n, device=tok.device).scatter_add_(
            1, ids.clamp(max=n - 1), go.float())
        step = rate * torch.sign(load.mean(1, keepdim=True) - load)
        hp[key].add_(torch.where(dead[:, None], 0.0, step))
        # only differences between experts matter; centering stops the drift
        # (most experts under-used -> every offset rising, Gemini review 3)
        hp[key].sub_(hp[key].mean(1, keepdim=True))


@torch.no_grad()
def diag(c, hp, o, tok, valid):
    """Per-model training diagnostics for one chunk of models."""
    d = {"passes": valid[..., 1:].float().sum(-1).mean(dim=(1, 2))}
    if o["labels"]:
        lab = torch.stack(o["labels"], -1)
        lm = torch.stack(o["lab_mask"], -1)
        nxt = torch.where(valid[..., 1:], (tok[..., 1:] - T.NB) % max(c.E, 1),
                          c.E)
        d["agree"] = ((lab == nxt) & lm).float().sum(dim=(1, 2, 3)) / \
            lm.float().sum(dim=(1, 2, 3)).clamp(min=1)
        d["rand"] = rand_wins(c, hp, o)
    return d


def rand_wins(c, hp, o):
    """Share of expert labels won by one of the random candidates."""
    M = hp["k"].shape[0]
    i = torch.arange(c.k_max, device=hp["k"].device).view(1, 1, 1, -1)
    k = hp["k"].view(M, 1, 1, 1)
    is_rand = (i >= k - hp["nrand"].view(M, 1, 1, 1)) & (i < k)
    num = torch.zeros(M, device=k.device)
    den = torch.zeros(M, device=k.device)
    for cl, lab, cand, lm in zip(o["cand_loss"], o["labels"], o["cands"],
                                 o["lab_mask"]):
        km = o["kmask"].expand_as(cl)
        bi = torch.where(km, cl.detach(), float("inf")).argmin(-1)
        won = torch.gather(is_rand.expand_as(cl), -1, bi[..., None])[..., 0]
        e = lm & (lab < c.E)
        num += (won & e).float().sum(dim=(1, 2))
        den += e.float().sum(dim=(1, 2))
    return num / den.clamp(min=1)


if __name__ == "__main__":
    main()
