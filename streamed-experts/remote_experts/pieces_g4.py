"""G4 driver for the SmallThinker piece test (G4 session). One script, one
session, logs + one JSON:

  1. load SmallThinker-4BA0.6B-Instruct (pinned revision, code hashes
     checked), bf16 on CUDA
  2. invariants: patched forward == transformers' forward; oracle mask
     (only needed pieces) leaves the logits bit-identical
  3. recording on the 12 domains, unmasked: loss, share of columns with
     gate > 0 per block, needed share per P, oracle and gate-first (C) bytes
  4. train the predictors (A: block input x, B: MLP input u; P = 8, 16,
     64, 768) on corpus6 text until the time budget leaves room for 5-6
  5. pooled thresholds on the 12 calibration halves (99 / 99.9 / 99.99% of
     needed pieces fetched)
  6. test halves: loss change and bytes for A and B at every P and target

    python pieces_g4.py --data /content/pt --out /content/pieces_st_s0.pt
    (the .pt is the result JSON: the queue banks a PY arm's log and .pt)

CPU rehearsal on a tiny random SmallThinker (needs .venv-st):
    nice -n 10 env OMP_NUM_THREADS=4 .venv-st/bin/python \
        remote_experts/pieces_g4.py --tiny --data kaggle/pieces_text \
        --out /tmp/pieces_tiny.json
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import statistics
import subprocess
import sys
import time

T0 = time.time()
TRANSFORMERS = "4.53.3"     # SmallThinker's code imports names gone in 5.x
REPO = "PowerInfer/SmallThinker-4BA0.6B-Instruct"
REV = "a24932bb880c85c04c794283202a9194b1b42709"
SHA = {"modeling_smallthinker.py":
       "a9920fc131f784e2a604a6028075b83330c2968546c7647d5361c9bd8704562a",
       "configuration_smallthinker.py":
       "56b9359093a9efdaad4ba1a3e065e5d1259e0c6a7274419362721204bd670aff"}
TARGETS = (0.99, 0.999, 0.9999)   # replaced by --targets
TURKISH = ("turkish", "freshtr")


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def ensure_transformers():
    try:
        v = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        v = None
    if v != TRANSFORMERS:
        log(f"transformers {v} -> installing {TRANSFORMERS}")
        subprocess.run([sys.executable, "-m", "pip", "-q", "install",
                        f"transformers=={TRANSFORMERS}"], check=True)


ensure_transformers()
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pieces  # noqa: E402


# ---- model and text

def load_real(dev):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = snapshot_download(REPO, revision=REV)
    for f, h in SHA.items():
        got = hashlib.sha256(open(os.path.join(path, f), "rb").read()).hexdigest()
        assert got == h, f"{f}: sha256 {got}, pinned {h}"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model = model.to(dev).eval()
    assert type(model).__name__ == "SmallThinkerForCausalLM", type(model)

    def encode(texts):
        return tok(texts, add_special_tokens=False).input_ids
    return model, encode


def load_tiny():
    """The CPU rehearsal: test_pieces.py's tiny random model, fp32, and a
    byte tokenizer folded into its 200-token vocabulary."""
    from test_pieces import tiny_model
    model = tiny_model()

    def encode(texts):
        return [[b % 200 for b in t.encode()] for t in texts]
    return model, encode


def windows(ids, win, n):
    return [ids[i * win:(i + 1) * win] for i in range(min(n, len(ids) // win))]


def score_domains(a, encode):
    doms = {}
    names = sorted(f[6:-4] for f in os.listdir(a.data)
                   if f.startswith("score_") and f.endswith(".txt"))
    assert len(names) == 12, names
    texts = [open(os.path.join(a.data, f"score_{d}.txt")).read() for d in names]
    for d, t, ids in zip(names, texts, encode(texts)):
        w = windows(ids, a.win, a.wins)
        assert len(w) == a.wins, (d, len(ids), a.wins)
        h = a.wins // 2
        doms[d] = {"cal": torch.tensor(w[:h]), "test": torch.tensor(w[h:]),
                   "chars_per_tok": len(t) / len(ids)}
    return doms


def train_windows(a, encode):
    t = open(os.path.join(a.data, "train.txt")).read(a.train_chars or None)
    docs = t.split("\n\n")
    chunks, cur, n = [], [], 0
    for d in docs:                       # ~1M-char chunks on document edges
        cur.append(d)
        n += len(d)
        if n > 1_000_000:
            chunks.append("\n\n".join(cur) + "\n\n")
            cur, n = [], 0
    if cur:
        chunks.append("\n\n".join(cur))
    ids = torch.tensor([i for c in encode(chunks) for i in c])
    n = len(ids) // a.win
    w = ids[:n * a.win].view(n, a.win)
    g = torch.Generator().manual_seed(0)
    return w[torch.randperm(len(w), generator=g)], len(t)


# ---- measurements

def scored_rows(B, T, skip, dev):
    return (torch.arange(B * T, device=dev) % T) >= skip


def nats(model, w, skip):
    """Sum of next-token losses on positions skip+1 .. T-1, and their count."""
    lg = model(w).logits[:, skip:-1].float()
    y = w[:, skip + 1:]
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1),
                           reduction="sum").item(), y.numel()


def run_half(model, w, a, dev, S):
    """Loss (nats/token) of one domain half, in batches of a.batch windows."""
    tot = cnt = 0
    for i in range(0, len(w), a.batch):
        s, c = nats(model, w[i:i + a.batch].to(dev), a.skip)
        tot, cnt = tot + s, cnt + c
    return tot / cnt


class Shapes:
    def __init__(self, cfg, ps):
        self.H = cfg.hidden_size
        self.F = cfg.moe_ffn_hidden_size
        self.E = cfg.moe_num_primary_experts
        self.k = cfg.moe_num_active_primary_experts
        self.L = cfg.num_hidden_layers
        self.PS = ps
        assert all(self.F % p == 0 for p in ps), (self.F, ps)


def record_pass(model, w, a, dev, S, sh, acc):
    """Unmasked forward of windows w with recording; adds to acc the loss,
    scored tokens, gate > 0 counts per block and needed pieces per P."""
    for i in range(0, len(w), a.batch):
        b = w[i:i + a.batch].to(dev)
        S.record = True
        s, c = nats(model, b, a.skip)
        S.record = False
        m = scored_rows(*b.shape, a.skip, dev)
        acc["nats"] += s
        acc["n"] += c
        acc["tok"] += int(m.sum())
        for li in range(sh.L):
            pos = S.rec[li]["pos"][m]                    # (n, k, F)
            acc["pos"][li] += int(pos.sum())
            for P in sh.PS:
                acc["need"][P] += int(pieces.labels_from(pos, P).sum())
        S.rec.clear()


def new_acc(sh):
    return {"nats": 0.0, "n": 0, "tok": 0, "pos": [0] * sh.L,
            "need": {P: 0 for P in sh.PS}}


def summarize_record(acc, sh):
    whole = acc["tok"] * sh.L * sh.k             # expert uses (token, block)
    out = {"loss": acc["nats"] / acc["n"], "scored_tokens": acc["tok"],
           "gate_pos_share_by_block": [p / (whole / sh.L * sh.F)
                                       for p in acc["pos"]],
           "gate_pos_share": sum(acc["pos"]) / (whole * sh.F), "P": {}}
    wb = pieces.bytes_whole(sh.H, sh.F, whole, 2)
    for P in sh.PS:
        nd = acc["need"][P]
        out["P"][str(P)] = {
            "needed_share": nd / (whole * P),
            "oracle_bytes_ratio": pieces.bytes_pieces(sh.H, sh.F, P, nd, 2) / wb,
            "gate_first_bytes_ratio":
                pieces.bytes_gate_first(sh.H, sh.F, P, whole, nd, 2) / wb}
    return out


# ---- predictors

def make_sets(sh, r, dev):
    """(input, P) -> list of one Predictor per block; input 'x' (arm A, block
    input) or 'u' (arm B, MLP input)."""
    torch.manual_seed(0)
    return {(inp, P): torch.nn.ModuleList(
                pieces.Predictor(sh.H, sh.E, P, r) for _ in range(sh.L)).to(dev)
            for inp in ("x", "u") for P in sh.PS}


def train(model, sets, tw, a, dev, S, sh, deadline):
    opts = {key: torch.optim.Adam(m.parameters(), lr=a.lr)
            for key, m in sets.items()}
    seen = 0
    hist = []
    for step, i in enumerate(range(0, len(tw), a.batch)):
        if time.time() > deadline or seen >= a.max_train_tokens:
            break
        b = tw[i:i + a.batch].to(dev)
        S.record = True
        with torch.no_grad():
            model.model(b)
        S.record = False
        losses = {key: 0.0 for key in sets}
        for li in range(sh.L):
            r = S.rec[li]
            for P in sh.PS:
                lab = pieces.labels_from(r["pos"], P)
                for inp in ("x", "u"):
                    with torch.autocast(dev.split(":")[0], torch.bfloat16,
                                        enabled=dev.startswith("cuda")):
                        loss = pieces.predictor_loss(
                            sets[(inp, P)][li], r[inp].float(), r["idx"], lab)
                    loss.backward()
                    losses[(inp, P)] += loss.item() / sh.L
        S.rec.clear()
        for o in opts.values():
            o.step()
            o.zero_grad(set_to_none=True)
        seen += b.numel()
        if step % a.log_every == 0:
            hist.append({"tokens": seen, **{f"{k[0]}{k[1]}": v
                                            for k, v in losses.items()}})
            log(f"train step {step} tokens {seen:,} " + " ".join(
                f"{k[0]}{k[1]}={v:.4f}" for k, v in losses.items()))
    return seen, hist


def calibrate(model, sets, doms, a, dev, S, sh):
    """One pooled histogram per (input, P) over all blocks and all 12
    calibration halves -> one threshold per recall target."""
    hists = {key: pieces.ScoreHist(device=dev) for key in sets}
    for D in doms.values():
        w = D["cal"]
        for i in range(0, len(w), a.batch):
            b = w[i:i + a.batch].to(dev)
            S.record = True
            with torch.no_grad():
                model.model(b)
            S.record = False
            m = scored_rows(*b.shape, a.skip, dev)
            for li in range(sh.L):
                r = S.rec[li]
                for (inp, P), ps in sets.items():
                    with torch.no_grad():
                        sc = pieces.chosen_scores(ps[li], r[inp][m].float(),
                                                  r["idx"][m])
                    hists[(inp, P)].add(sc, pieces.labels_from(r["pos"][m], P))
            S.rec.clear()
    return {key: {t: h.threshold(t) for t in TARGETS}
            for key, h in hists.items()}


def masked_test(model, doms, a, dev, S, sh, ps, inp, P, thr):
    """Test halves with only the predicted pieces kept: loss per domain,
    fetched share and realized recall (of the pieces needed under the
    mask)."""
    cnt = {"kept": 0, "need": 0, "miss": 0, "uses": 0}
    T = a.win

    def keep(li, e, rows, xr, ur, g):
        with torch.no_grad():
            k = ps[li].expert_scores((xr if inp == "x" else ur).float(), e) > thr
        m = (rows % T) >= a.skip
        nd = pieces.needed(g, P)[m]
        cnt["kept"] += int(k[m].sum())
        cnt["need"] += int(nd.sum())
        cnt["miss"] += int((nd & ~k[m]).sum())
        cnt["uses"] += int(m.sum())
        return k
    S.keep = keep
    out = {}
    try:
        for d, D in doms.items():
            out[d] = run_half(model, D["test"], a, dev, S)
    finally:
        S.keep = None
    # bytes ratio = fetched pieces / all pieces of the chosen experts
    return out, {"bytes_ratio": cnt["kept"] / (cnt["uses"] * P),
                 "recall": 1 - cnt["miss"] / max(1, cnt["need"])}


# ---- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiny", action="store_true",
                    help="CPU rehearsal on a tiny random SmallThinker")
    ap.add_argument("--win", type=int, default=512)
    ap.add_argument("--wins", type=int, default=24)
    ap.add_argument("--skip", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-train-tokens", type=int, default=20_000_000)
    ap.add_argument("--train-chars", type=int, default=0,
                    help="read only this many chars of train.txt (0 = all)")
    ap.add_argument("--budget-min", type=float, default=70.0,
                    help="whole script, incl. download; training stops "
                         "early enough to leave room for steps 5-6")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--targets", default="0.99,0.999,0.9999",
                    help="recall targets for the pooled thresholds")
    ap.add_argument("--save-preds", action="store_true",
                    help="--out becomes a torch file: {'result': the JSON "
                         "dict, 'predictors': bf16 state dicts per set}")
    a = ap.parse_args()
    global TARGETS
    TARGETS = tuple(float(t) for t in a.targets.split(","))
    if a.tiny:
        a.win, a.wins, a.skip, a.batch, a.rank = 64, 8, 8, 4, 32
        a.max_train_tokens, a.train_chars, a.log_every = 20_000, 200_000, 10
        dev, ps = "cpu", (8, 16, 48)
        model, encode = load_tiny()
    else:
        dev, ps = "cuda", pieces.PIECES
        model, encode = load_real(dev)
        log(f"GPU {torch.cuda.get_device_name()}")
    sh = Shapes(model.config, ps)
    log(f"model: {sh.L} blocks, width {sh.H}, {sh.E} experts x {sh.F} "
        f"columns, top-{sh.k}; pieces {ps}")
    res = {"config": vars(a), "pieces": list(ps), "revision": REV}
    doms = score_domains(a, encode)

    # 2. invariants
    S = pieces.State()
    probe = doms["wiki"]["cal"][:1].to(dev)
    with torch.no_grad():
        ref = model(probe).logits
        pieces.patch(model, S)
        out = model(probe).logits
        d = (ref - out).abs().max().item()
        S.keep = lambda li, e, rows, xr, ur, g: pieces.needed(g, ps[0])
        orc = model(probe).logits
        S.keep = None
    res["patch_check"] = {"max_logit_diff": d, "identical": torch.equal(ref, out),
                          "oracle_identical": torch.equal(out, orc)}
    log("patch check", res["patch_check"])
    assert d < (1e-6 if a.tiny else 0.05), d
    assert torch.equal(out, orc), "oracle mask changed the logits"

    # 3. unmasked recording on every half (timed: sets the training budget)
    t = time.time()
    res["record"] = {}
    tokens = 0
    with torch.no_grad():
        for dname, D in doms.items():
            res["record"][dname] = {}
            for half in ("cal", "test"):
                acc = new_acc(sh)
                record_pass(model, D[half], a, dev, S, sh, acc)
                res["record"][dname][half] = summarize_record(acc, sh)
                tokens += D[half].numel()
            r = res["record"][dname]["test"]
            log(f"{dname:<9} {D['chars_per_tok']:.2f} chars/tok, test loss "
                f"{r['loss']:.4f}, gate>0 {r['gate_pos_share']:.1%}, needed "
                + " ".join(f"P{P} {r['P'][str(P)]['needed_share']:.1%}"
                           for P in ps))
            res["record"][dname]["chars_per_tok"] = D["chars_per_tok"]
    rec_s = time.time() - t
    res["record_tokens_per_s"] = tokens / rec_s
    log(f"recording: {tokens:,} tokens in {rec_s:.1f} s")

    # 4. training. Steps 5-6 in units of one domain half (the recording
    # ran 24 of them in rec_s): calibration 12 halves with 8 predictor sets
    # scored (counted twice), test 12 halves per (input, P, target), each
    # counted twice for the per-expert predictor calls; reserve 2x that
    sets = make_sets(sh, a.rank, dev)
    res["predictor_params_per_set"] = {
        f"{k[0]}{k[1]}": sum(p.numel() for p in m.parameters())
        for k, m in sets.items()}
    halves = 12 * 2 + 12 * 2 * (2 * len(ps) * len(TARGETS))
    reserve = 2 * halves * rec_s / 24
    deadline = T0 + a.budget_min * 60 - reserve
    log(f"reserve for calibration + test {reserve / 60:.1f} min; training "
        f"until {(deadline - T0) / 60:.1f} min")
    tw, chars = train_windows(a, encode)
    log(f"training text: {chars:,} chars -> {tw.numel():,} tokens")
    t = time.time()
    seen, hist = train(model, sets, tw, a, dev, S, sh, deadline)
    res["train"] = {"tokens": seen, "seconds": time.time() - t,
                    "available_tokens": tw.numel(), "history": hist}
    log(f"trained on {seen:,} tokens in {time.time() - t:.0f} s")
    for m in sets.values():
        m.eval()

    # 5. pooled thresholds
    thr = calibrate(model, sets, doms, a, dev, S, sh)
    res["thresholds"] = {f"{k[0]}{k[1]}": v for k, v in thr.items()}
    log("thresholds", res["thresholds"])

    # 6. test halves
    base = {d: res["record"][d]["test"]["loss"] for d in doms}
    res["arms"] = {}
    best = None
    with torch.no_grad():
        for (inp, P), ps_ in sets.items():
            for tg in TARGETS:
                loss, c = masked_test(model, doms, a, dev, S, sh, ps_, inp, P,
                                      thr[(inp, P)][tg])
                delta = {d: loss[d] - base[d] for d in doms}
                other = [v for d, v in delta.items() if d not in TURKISH]
                row = {**c, "loss": loss, "delta": delta,
                       "median_delta": statistics.median(delta.values()),
                       "median_delta_turkish": statistics.median(
                           delta[d] for d in TURKISH),
                       "median_delta_other": statistics.median(other)}
                res["arms"][f"{'A' if inp == 'x' else 'B'} P{P} {tg}"] = row
                log(f"{'A' if inp == 'x' else 'B'} P{P:<3} recall target {tg}: "
                    f"bytes {c['bytes_ratio']:.1%} of whole, recall "
                    f"{c['recall']:.5f}, median loss change "
                    f"{row['median_delta']:+.4f} (Turkish "
                    f"{row['median_delta_turkish']:+.4f})")
                if (inp == "x" and row["median_delta"] <= 0.02
                        and c["bytes_ratio"] <= 0.5
                        and (best is None or c["bytes_ratio"] < best[1])):
                    best = (f"A P{P} {tg}", c["bytes_ratio"],
                            row["median_delta"])
    res["success"] = best
    res["minutes"] = (time.time() - T0) / 60
    if a.save_preds:
        torch.save({"result": res, "predictors": {
            f"{k[0]}{k[1]}": {n: v.to(torch.bfloat16).cpu()
                              for n, v in m.state_dict().items()}
            for k, m in sets.items()}}, a.out)
    else:
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("patch_check", "success",
                                         "minutes")}), flush=True)
    print(f"done: {a.out} success={best} minutes={res['minutes']:.1f}",
          flush=True)


if __name__ == "__main__":
    main()
