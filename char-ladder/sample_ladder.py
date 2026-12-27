"""One sample per rung from the saved checkpoints, same seed and same opening text.
Run from the code folder: python sample_ladder.py"""
from pathlib import Path
import numpy as np, torch
from prep_stories import load_corpus
from build_block_model import BlockModel
from build_charpos_model import CAP
from build_mlp_model import net

_, _, itos = load_corpus()
stoi = {c: i for i, c in enumerate(itos)}
V, N = len(itos), 240
start = "Once upon a time, "

def run(name, step):
    rng = np.random.default_rng(0)
    hist = [0] + [stoi[c] for c in start]
    for _ in range(N):
        p = step(hist)
        i = min(int(np.searchsorted(p.cumsum(), rng.random() * p.sum())), len(p) - 1)
        if i == 0:
            break
        hist.append(i)
    print(f"--- {name}\n{''.join(itos[i] for i in hist[1:])!r}\n", flush=True)

def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()

for o in (1, 3):
    C = np.load(f"models/count_order{o}.npz")["N"].astype(np.float64) + 0.01
    def step(h, C=C, o=o):
        ctx = 0
        for c in h[-o:]:
            ctx = ctx * V + c
        return C[ctx] / C[ctx].sum()
    run(f"count table, {o} character(s) of context", step)

z = np.load("models/mlp_ctx4_h256.npz")
par = [z["W1"], z["b1"], z["W2"], z["b2"]]
def mlp(h):
    chars = [np.array([h[-1 - d]]) for d in range(4)]
    _, _, lg = net(par, V, chars, np.array([min(len(h) - 1, CAP)]), True)
    return softmax(lg[0])
run("hidden-layer model, 4 characters and position", mlp)

ck = torch.load("models/LR005_s0.pt", weights_only=True, map_location="cpu")
m = BlockModel(ck["V"], ck["E"], ck["H"], ck["n_pos"], ck["win"], ck["slots"], ck["blocks"],
               ck["block_heads"], ck["dq"], ck["ff_mult"], ck["swiglu"], ck["no_pos_emb"])
m.load_state_dict(ck["model"]); m.eval()
def blk(h):
    x = torch.tensor([h[-ck["win"]:]])
    # pos[t] = story position of the character being predicted at slot t
    pos = torch.tensor([[min(i, CAP) for i in range(len(h))][-ck["win"]:]])
    with torch.no_grad():
        return softmax(m(x, pos)[0, -1].double().numpy())
run("8-block attention model", blk)
