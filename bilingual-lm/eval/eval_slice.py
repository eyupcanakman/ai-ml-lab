"""Score checkpoints on the SAME validation slice the training loop uses, so the
numbers are directly comparable to the `val` column printed during training.

The in-training eval is val[:eval_chars] with batch 64 (16 for per-char memory);
test_avg_model.py uses the FULL val split instead, which is why its numbers are
higher. Mixing the two is how a scoreboard ends up meaningless.

    .venv/bin/python eval_slice.py models/E3_m5_b4_c*.pt
"""
import argparse
import numpy as np
import torch

import build_avg_model as bam
import torch.nn.functional as F
from build_avg_model import AvgModel, evaluate, windows
from build_charpos_model import CAP, story_positions
from prep_stories import load_corpus


def tail_eval(model, ids_t, pos_t, dev, W, tail, batch, first=2048):
    """Score corpus positions [first, end) using ONLY each window's last `tail`
    slots, so every scored position had the full window of context behind it.

    Window k starts at  first - (W - tail) + k*tail, so the slots it scores are
    corpus positions [first + k*tail, first + (k+1)*tail) for ANY W. Same
    targets, same order, each model using as much history as its window allows.
    """
    assert first >= W, "need W characters of history before the first target"
    model.eval()
    starts = torch.arange(first - (W - tail), len(ids_t) - W - 1, tail, device=dev)
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(starts), batch):
            x, y, p = windows(ids_t, pos_t, starts[s:s + batch], dev)
            lg = model(x, p)[:, W - tail:]
            tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]),
                                   y[:, W - tail:].reshape(-1),
                                   reduction="sum").item()
            n += y[:, W - tail:].numel()
    model.train()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--chars", type=int, default=500_000)
    ap.add_argument("--tail", type=int, default=0,
                    help="score only the LAST N positions of each window, with "
                         "starts chosen so the SAME corpus positions are scored "
                         "for any window length. Required to compare models with "
                         "different --win: the default eval scores positions 64.."
                         "T-1, so a longer window scores a different and easier "
                         "mix and would win without being better.")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    cache = {}
    print(f"{'checkpoint':<34}{'blocks':>7}{'warmup':>8}{'params':>12}{'slice val':>11}")
    print("-" * 72)
    for path in args.models:
        ck = torch.load(path, weights_only=True, map_location="cpu")
        # key on (data, pos_cap): the POSITION array depends on the cap, so
        # caching on data alone silently scored a cap-2047 model with cap-67
        # positions, leaving rows 68..2047 of its embedding unused. Caught when
        # E2 read 0.7781 against E1's 0.7393 for what should be a near-tie.
        data, cap = str(ck["data"]), int(ck.get("pos_cap", CAP))
        if (data, cap) not in cache:
            _, val, itos = load_corpus(data)
            nv = args.chars
            cache[(data, cap)] = (
                torch.from_numpy(val[:nv].astype(np.int64)),
                torch.from_numpy(story_positions(val, cap)[:nv].astype(np.int64)),
                len(itos))
        idv, posv, V = cache[(data, cap)]
        bam.T = int(ck.get("win", 256))
        m = AvgModel(V, int(ck["E"]), int(ck["H"]), int(ck["n_pos"]), str(ck["mode"]),
                     int(ck.get("H2", 0)), int(ck.get("H3", 0)),
                     bool(ck.get("mm", False)), bool(ck.get("sc", False)),
                     bool(ck.get("fm", False)), bool(ck.get("ns", False)),
                     bam.T, int(ck.get("mem", 256)), int(ck.get("heads", 1)),
                     int(ck.get("dq", 32)), int(ck.get("dv", 0)),
                     int(ck.get("mem_stride", 1)), str(ck.get("mem_pool", "mean")),
                     bool(ck.get("norm", False)), bool(ck.get("res", False)),
                     bool(ck.get("spread", False)), bool(ck.get("gate_ctx", False)),
                     bool(ck.get("attn2", False)), int(ck.get("slots", 16)),
                     bool(ck.get("ckpt_mem", False)), int(ck.get("blocks", 0)),
                     int(ck.get("block_heads", 4)),
                     bool(ck.get("no_branch_attn", False)),
                     bool(ck.get("rope", False)),
                     bool(ck.get("no_att_dist", False)))
        m.load_state_dict(ck["model"]); m.eval()
        dev = args.device
        m = m.to(dev)
        batch = 16 if int(ck.get("mem_stride", 1)) == 1 else 64
        if args.tail:
            va = tail_eval(m, idv.to(dev), posv.to(dev), dev, bam.T,
                           args.tail, batch)
        else:
            va = evaluate(m, idv.to(dev), posv.to(dev), dev, batch=batch)
        n = sum(p.numel() for p in m.parameters())
        print(f"{path.split('/')[-1]:<34}{ck.get('blocks',0):>7}"
              f"{ck.get('warmup','-'):>8}{n:>12,}{va:>11.4f}")
        del m
        if dev == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
