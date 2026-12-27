"""Score and sample from a rung-6 token-model checkpoint.

Usage:
    # score on the standard instrument (skip-64, val prefix covering 500k chars)
    .venv/bin/python test_token_model.py --model models/SWIGLU_s0.pt

    # generate text from a prompt
    .venv/bin/python test_token_model.py --model models/SWIGLU_s0.pt \
        --prompt "Once upon a time" --chars 600 --temp 0.8

The checkpoint stores its own architecture (blocks, swiglu, nope_heads, ...),
so any build_token_model.py checkpoint loads without flags. Generation
encodes the prompt with the SAME greedy BPE encoder used to build the corpus
(via build_tokenizer.make_encoder), feeds the last win-1 tokens, samples the
next token from the temperature-scaled distribution, and decodes by
concatenating token strings.
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from build_token_model import TokenModel, evaluate, load_ruler10, ruler10
from build_tokenizer import WORD_RE, ids_to_text, make_encoder
from prep_stories import load_corpus

def find_domains(data_dir):
    """Every <domain>_val.npy in the corpus dir is a report-card row
    (merged5: books/code/enwik8/news + char=stories; corpus2: 8 domains)."""
    import glob, os
    rows = ([("stories", "char_val.npy")]
            if os.path.exists(f"{data_dir}/char_val.npy") else [])
    for p in sorted(glob.glob(f"{data_dir}/*_val.npy")):
        name = os.path.basename(p)[:-len("_val.npy")]
        if name not in ("char", "stories") and not name.startswith("tok"):
            rows.append((name, os.path.basename(p)))
    return rows


def load_model(path, dev):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    assert ck.get("kind") == "token", "not a token-model checkpoint"
    # ReLU^2 has the SAME state dict as plain ReLU, so a missing relu2 flag
    # cannot be caught by load_state_dict -- it silently evaluates the wrong
    # activation. Checkpoints written before 2026-08-27 lack these keys; say
    # so loudly rather than reporting a confidently wrong card.
    legacy = [k for k in ("relu2", "init_scale", "drop_attn", "drop_mlp",
                          "embed_skip") if k not in ck]
    ffp = ck.get("ff_profile") or None
    if isinstance(ffp, str):
        ffp = [int(x) for x in ffp.split(",")]
    MODEL = TokenModel
    if ck.get("arch", "dense") == "loop":
        # Phase D looped core + shared bank (loop_model.py)
        from loop_model import builder
        MODEL = builder(ck["rounds"], ck["bank"], ck["bank_k"],
                        ck["bank_ff"], ck["share"])
    model = MODEL(ck["V"], ck["E"], ck["H"], ck["win"], ck["slots"],
                      ck["blocks"], ck["block_heads"], ck["dq"],
                      ck["ff_mult"], ck["swiglu"],
                      ck.get("nope_heads", 0), ck.get("canon", False),
                      ck.get("loop_gate", False), ck.get("tie", False),
                      ck.get("rmsnorm", False), ck.get("qk_norm", False),
                      ck.get("vres", False), ck.get("softcap", 0.0),
                      ff_profile=ffp, doc_mask=ck.get("doc_mask", False),
                      parallel=ck.get("parallel", False),
                      vres_learn=ck.get("vres_learn", False),
                      sandwich=ck.get("sandwich", False),
                      half_gate=ck.get("half_gate", False),
                      init_scale=ck.get("init_scale", 0.0),
                      relu2=ck.get("relu2", False),
                      drop_attn=ck.get("drop_attn", -1),
                      drop_mlp=ck.get("drop_mlp", -1),
                      embed_skip=ck.get("embed_skip", False),
                      fuse_ff=ck.get("fuse_ff", False),
                      canon_k=ck.get("canon_k", 3),
                      attn_gate=ck.get("attn_gate", False),
                      attn_gate_x2=ck.get("attn_gate_x2", False),
                      attn_gate_heads=ck.get("attn_gate_heads", False),
                      hash_tables=ck.get("hash_tables", ""),
                      value_embed=ck.get("value_embed", 0),
                      qk_embed=ck.get("qk_embed", 0),
                      mlp_cap=ck.get("mlp_cap", 0.0),
                      mlp_cap_blocks=([int(i) for i in
                                       ck["mlp_cap_blocks"].split(",")]
                                      if ck.get("mlp_cap_blocks") else None),
                      final_norm=ck.get("final_norm", False),
                      mtp=ck.get("mtp", 0), mtp_ff=ck.get("mtp_ff", 1.5),
                      # 2026-10-12 screens (ck["blocks"] counts an inserted
                      # block, ck["ff_mult"] is the --grow-ff width)
                      grow_at=ck.get("grow_at", 0), moe=ck.get("moe", 0),
                      conv_abc=ck.get("conv_abc", False),
                      char_emb=ck.get("char_emb", 0),
                      char_len=ck.get("char_len", 24)).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    n_par = sum(p.numel() for p in model.parameters())
    tag = ("swiglu" if ck["swiglu"] else
           "relu^2" if ck.get("relu2") else "relu") + f" ff{ck['ff_mult']}"
    if legacy:
        print(f"WARNING: {path} predates the architecture-flag fix and is "
              f"missing {', '.join(legacy)}. It is being rebuilt with the "
              f"DEFAULTS for those flags. If this run used --relu2 (or "
              f"--init-scale / --drop-attn / --drop-mlp / --embed-skip) the "
              f"numbers below are WRONG -- retrain or ignore.")
    print(f"{path}: {ck['blocks']} blocks, {tag}, nope_heads "
          f"{ck.get('nope_heads', 0)}, win {ck['win']}, {n_par:,} params, "
          f"data {ck['data']}")
    return model, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="merged5_data/tok2048",
                    help="tokenizer/corpus prefix (must match the checkpoint)")
    ap.add_argument("--prompt", default="",
                    help="generate a continuation of this text instead of "
                         "scoring val")
    ap.add_argument("--chars", type=int, default=600,
                    help="approximate characters to generate")
    ap.add_argument("--temp", type=float, default=0.8,
                    help="sampling temperature: <1 safer, >1 wilder, "
                         "0 = always the most likely token (greedy)")
    ap.add_argument("--top-k", type=int, default=0,
                    help="if >0, sample only among the k most likely tokens")
    ap.add_argument("--rep-penalty", type=float, default=1.0,
                    help="divide the logits of recently generated tokens by "
                         "this (1.0 = off, 1.2-1.5 typical). Masks loop "
                         "degeneration at sampling time; it does not fix the "
                         "model")
    ap.add_argument("--domains", action="store_true",
                    help="per-domain report card: tokenize each domain val "
                         "file with the checkpoint's tokenizer and score it "
                         "(nats/char per domain)")
    ap.add_argument("--ruler10", default="",
                    help="score the ten-domain ruler from this ruler10.npz "
                         "(the scoreboard from 2026-10-05) and exit")
    ap.add_argument("--eval-chars", type=int, default=500_000)
    ap.add_argument("--domain-chars", type=int, default=0,
                    help="with --domains: score only this many leading chars "
                         "of each domain (0 = the whole val file)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "mps", "cuda", "cpu"])
    args = ap.parse_args()

    if args.device == "auto":
        dev = ("cuda" if torch.cuda.is_available()
               else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = args.device
    torch.manual_seed(args.seed)
    model, ck = load_model(args.model, dev)
    meta = json.load(open(f"{args.data}_meta.json"))
    itos = meta["itos"]
    assert len(itos) == ck["V"], "tokenizer vocab does not match checkpoint"
    tok_lens = np.array([len(s) for s in itos], dtype=np.int32)

    if args.ruler10:
        lens_t = torch.from_numpy(tok_lens).to(dev)
        m, per = ruler10(model, load_ruler10(args.ruler10, dev), lens_t, dev,
                         ck["win"])
        print(f"ruler10 {m:.4f}  " + " ".join(f"{d}:{v:.4f}"
                                             for d, v in per.items()))
        return

    if args.domains:
        import re as _re
        base_itos = json.load(open(_re.sub(r"tok\d+$", "char",
                                           args.data) + "_meta.json"))["itos"]
        stoi = {c: i for i, c in enumerate(base_itos)}
        merges = [(tuple(p), nid) for p, nid in meta["merges"]]
        encode_word = make_encoder(merges, stoi)
        lens_t = torch.from_numpy(tok_lens).to(dev)
        data_dir = args.data.rsplit("/", 1)[0]
        print(f"{'domain':<10} {'chars':>10} {'chars/tok':>9} "
              f"{'nats/char':>9} {'nats/tok':>9}")
        for name, fname in find_domains(data_dir):
            chars = np.load(f"{data_dir}/{fname}")
            if args.domain_chars:
                chars = chars[:args.domain_chars]
            text = ids_to_text(chars, base_itos)
            words = WORD_RE.findall(text)
            ids = np.frombuffer(b"".join(map(encode_word, words)),
                                dtype=np.uint16)
            idv = torch.from_numpy(ids.astype(np.int16)).to(dev)
            vc, vt = evaluate(model, idv, lens_t, dev, ck["win"])
            print(f"{name:<10} {len(text):>10,} {len(text)/len(ids):>9.3f} "
                  f"{vc:>9.4f} {vt:>9.4f}", flush=True)
        return

    if not args.prompt:
        _, val, _ = load_corpus(args.data)
        n_eval = min(int(np.searchsorted(np.cumsum(tok_lens[val]),
                                         args.eval_chars)) + 1, len(val))
        idv = torch.from_numpy(val[:n_eval].astype(np.int16)).to(dev)
        lens_t = torch.from_numpy(tok_lens).to(dev)
        vc, vt = evaluate(model, idv, lens_t, dev, ck["win"])
        print(f"val/char {vc:.4f}   val/tok {vt:.4f}   "
              f"(skip-64, val prefix of {args.eval_chars:,} chars)")
        return

    # ---- generation ----
    # the base alphabet is everything before the first merge's new id
    # (236 on merged5, 211 on corpus2)
    base_itos = itos[:meta["merges"][0][1]]
    stoi = {c: i for i, c in enumerate(base_itos)}
    merges = [(tuple(p), nid) for p, nid in meta["merges"]]
    encode_word = make_encoder(merges, stoi)
    words = WORD_RE.findall(args.prompt)
    ids = list(np.frombuffer(b"".join(encode_word(w) for w in words),
                             dtype=np.uint16).astype(np.int64))
    if not ids:
        raise SystemExit("empty prompt after encoding")
    print(f"prompt = {len(ids)} tokens; generating ~{args.chars} chars at "
          f"temp {args.temp}" + (f", top-k {args.top_k}" if args.top_k else ""))
    print("-" * 60)
    out_chars = 0
    with torch.no_grad():
        while out_chars < args.chars:
            ctx = torch.tensor([ids[-(ck["win"] - 1):]], device=dev)
            logits = model(ctx)[0, -1]
            if args.rep_penalty > 1.0:
                recent = torch.tensor(sorted(set(ids[-128:])), device=dev)
                pen = logits[recent]
                logits[recent] = torch.where(pen > 0, pen / args.rep_penalty,
                                             pen * args.rep_penalty)
            if args.temp <= 0:
                nxt = int(logits.argmax())
            else:
                logits = logits / args.temp
                if args.top_k:
                    kth = logits.topk(args.top_k).values[-1]
                    logits[logits < kth] = float("-inf")
                nxt = int(torch.multinomial(torch.softmax(logits, -1), 1))
            ids.append(nxt)
            out_chars += len(itos[nxt])
    text = "".join(itos[i] for i in ids)
    print(text.replace("\x00", "\n----[story break]----\n"))


if __name__ == "__main__":
    main()
