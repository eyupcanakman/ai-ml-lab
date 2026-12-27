"""CPU re-evaluation of the saved character-ladder checkpoints on the TinyStories
character validation split (stories_data/char_val.npy). Run from the code folder.
Usage: python eval_ladder.py"""
import math, os
from pathlib import Path
import numpy as np
from prep_stories import load_corpus
from count_lm import nll
from train_bigram import evaluate as ev_tab
from build_charpos_model import evaluate as ev_cp, CAP
from build_additive_model import evaluate as ev_add
from build_mlp_model import evaluate as ev_mlp

train, val, itos = load_corpus()
V = len(itos)
print(f"train {len(train):,} chars, val {len(val):,} chars, vocabulary {V}")
print(f"uniform: val {math.log(V):.4f}")
uni = np.bincount(train, minlength=V) + 1.0
print(f"unigram counts: val {-np.log((uni/uni.sum())[val[1:]]).mean():.4f}")
S = val[:500_000]   # the slice the attention-era trainers scored on
def show(name, params, va, short, extra=""):
    print(f"{name:28s} params {params:>10,}  val_full {va:.4f}  val_500k {short:.4f} {extra}", flush=True)
for o in (1, 2, 3):
    N = np.load(f"models/count_order{o}.npz")["N"].astype(np.int64)
    for a in (1.0, 0.01):
        P = (N + a) / (N + a).sum(1, keepdims=True)
        show(f"count_order{o} alpha {a}", N.size, nll(P, val, V, o), nll(P, S, V, o))
    empty = (N.sum(1) == 0).sum()
    print(f"   order {o}: {empty:,}/{len(N):,} contexts never occur, {(N>0).sum():,}/{N.size:,} cells nonzero")
def meta(z, keys=("steps", "lr", "seed", "opt")):
    return " ".join(f"{k}={z[k]}" for k in keys if k in z.files)
for p in sorted(Path("models").glob("*.npz")):
    z = np.load(p); n = p.stem
    if n.startswith("bigram"):
        show(n, z["W"].size, ev_tab(z["W"], val, V), ev_tab(z["W"], S, V), meta(z))
    elif n.startswith("ngram"):
        o = int(z["order"]); show(n, z["W"].size, ev_tab(z["W"], val, V, o), ev_tab(z["W"], S, V, o), meta(z))
    elif n.startswith("charpos"):
        show(n, z["W"].size, ev_cp(z["W"], V, val), ev_cp(z["W"], V, S), meta(z))
    elif n.startswith("additive"):
        up = bool(z["use_pos"])
        k = int(z["k"]) if "k" in z.files else z["W"].shape[0] // V - 1
        # rows actually used: k character blocks, plus the position rows if on
        used = (k * V + (CAP + 1 if up else 0)) * V
        show(n, used, ev_add(z["W"], V, val, k, up), ev_add(z["W"], V, S, k, up), meta(z) + f" k={k} pos={up}")
    elif n.startswith("mlp"):
        pr = [z["W1"], z["b1"], z["W2"], z["b2"]]; k, up = int(z["k"]), bool(z["use_pos"])
        show(n, sum(a.size for a in pr), ev_mlp(pr, V, val, k, up), ev_mlp(pr, V, S, k, up), meta(z) + f" k={k} H={int(z['H'])} pos={up}")
import torch
from build_mlp_torch import MLP, make_features, evaluate as ev_t
torch.set_num_threads(6)
for p in sorted(Path("models").glob("mlp_torch*.pt")):
    ck = torch.load(p, weights_only=True, map_location="cpu")
    m = MLP(ck["V"], ck["k"], ck["E"], ck["H"], ck["n_pos"], ck.get("layers", 1))
    m.load_state_dict(ck["model"])
    c, ps, x = (torch.from_numpy(a) for a in make_features(val, ck["k"]))
    c5, p5, x5 = (torch.from_numpy(a) for a in make_features(S, ck["k"]))
    show(p.stem, sum(q.numel() for q in m.parameters()), ev_t(m, c, ps, x), ev_t(m, c5, p5, x5),
         f"steps={ck['steps']} lr={ck['lr']} data={ck.get('data')}")

# attention-era checkpoints: stories slice val_500k only, first 64 chars of each window unscored
import build_avg_model as bam
from build_block_model import BlockModel, evaluate as ev_blk
from build_charpos_model import story_positions
to = lambda a: torch.from_numpy(a.astype(np.int64))
ids, pos = to(S), to(story_positions(S, CAP))
def att(path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if "mode" in ck:
        bam.T = int(ck.get("win", 256))
        g = ck.get
        m = bam.AvgModel(ck["V"], ck["E"], ck["H"], ck["n_pos"], ck["mode"], g("H2", 0), g("H3", 0),
            g("mm", False), g("sc", False), g("fm", False), g("ns", False), bam.T, g("mem", 256),
            g("heads", 1), g("dq", 32), g("dv", 0), g("mem_stride", 1), g("mem_pool", "mean"),
            g("norm", False), g("res", False), g("spread", False), g("gate_ctx", False), g("attn2", False),
            g("slots", 16), g("ckpt_mem", False), g("blocks", 0), g("block_heads", 4),
            g("no_branch_attn", False), g("rope", "blocks.0.rope_cos" in ck["model"]),
            g("no_att_dist", g("blocks", 0) > 0 and "blocks.0.att_dist" not in ck["model"]))
        m.load_state_dict(ck["model"])
        fn = lambda: bam.evaluate(m, ids, pos, "cpu")
    else:
        m = BlockModel(ck["V"], ck["E"], ck["H"], ck["n_pos"], ck["win"], ck["slots"], ck["blocks"],
            ck["block_heads"], ck["dq"], ck.get("ff_mult", 2), ck.get("swiglu", False), ck.get("no_pos_emb", False))
        m.load_state_dict(ck["model"])
        fn = lambda: ev_blk(m, ids, pos, "cpu", ck["win"])
    m.eval()
    n = sum(q.numel() for q in m.parameters())
    print(f"{Path(path).stem:28s} params {n:>10,}  val_500k {fn():.4f} steps={ck.get('steps')} data={Path(str(ck.get('data'))).parent.name}/{Path(str(ck.get('data'))).name}", flush=True)
for f in ["avg_hybrid_e48_h512", "SB_k1_c4", "SC_min_c4", "WU_c4", "LR005_s0"]:
    try:
        att(f"models/{f}.pt")
    except Exception as e:
        print(f, "not loaded:", str(e)[:600])
