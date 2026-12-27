"""Score public Hugging Face models on corpus3's per-domain val text, in
nats/char, under the same protocol as our evaluate():

  ours:  windows of 256 tokens, stride 192, score tokens 64..255
  here:  windows of the SAME CHARACTER SPAN in the model's own tokens, i.e.
         T = round(256 * c_ours / c_model), skip = round(64 * c_ours / c_model)
         where c = chars per token on that domain's text

nats/char is tokenizer-independent (total nats / total chars of the scored
targets), so models with different vocabularies land on one axis. Matching
the character span keeps context length out of the comparison: a 2048-token
model scored with full context would see ~8x more text than ours does.

    .venv/bin/python compare_hf.py EleutherAI/pythia-70m gpt2 \
        --chars 200000 --ours-cpt cpt.json
"""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from build_tokenizer import ids_to_text
from test_token_model import find_domains


def domain_texts(data_dir, n_chars):
    base_itos = json.load(open(f"{data_dir}/char_meta.json"))["itos"]
    out = {}
    for name, fname in find_domains(data_dir):
        text = ids_to_text(np.load(f"{data_dir}/{fname}")[:n_chars], base_itos)
        out[name] = text.replace("\x00", "\n\n")    # story break
    return out


def score(model, tok, text, c_ours, dev, batch=None, ctx_mult=1):
    enc = tok(text, return_tensors="pt", add_special_tokens=False,
              return_offsets_mapping=True)
    ids = enc["input_ids"][0]
    # char offset where each token ENDS; the scored targets of a window are
    # positions i+skip+1 .. i+T, which cover exactly the text between the
    # end of token i+skip and the end of token i+T (byte-level tokens that
    # split one multi-byte char share a span, so per-token lengths would
    # double count, a span difference does not)
    ends = enc["offset_mapping"][0][:, 1]
    c_model = len(text) / len(ids)
    # ctx_mult > 1 widens BOTH window and skip, so every scored token gets
    # ctx_mult times our context: measures what the 256-token match costs a
    # long-context model (ours cannot be scored that way)
    T = max(32, round(256 * ctx_mult * c_ours / c_model))
    skip = round(64 * ctx_mult * c_ours / c_model)
    cfg = model.config
    maxpos = (getattr(cfg, "max_position_embeddings", None)
              or getattr(cfg, "n_positions", None) or T)
    if T > maxpos:              # gpt2 tops out at 1024: clip, keep the 1:4 skip
        T, skip = maxpos, maxpos // 4
    starts = list(range(0, len(ids) - T - 1, T - skip))
    # ~4k tokens per forward: 16 windows at our length, fewer when
    # --ctx-mult widens them (Qwen at x4 died silently on MPS at 16)
    batch = batch or max(1, 4096 // T)
    tot, n_char, n_tok = 0.0, 0, 0
    with torch.no_grad():
        for b in range(0, len(starts), batch):
            s = starts[b:b + batch]
            x = torch.stack([ids[i:i + T] for i in s]).to(dev)
            y = torch.stack([ids[i + 1:i + T + 1] for i in s])
            logits = model(x).logits[:, skip:].float()
            yy = y[:, skip:].to(dev)
            tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                   yy.reshape(-1), reduction="sum").item()
            n_char += sum(int(ends[i + T] - ends[i + skip]) for i in s)
            n_tok += yy.numel()
    assert abs(n_char / n_tok - c_model) / c_model < 0.1, (n_char, n_tok, c_model)
    return tot / n_char, c_model, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--data", default="corpus3_data")
    ap.add_argument("--chars", type=int, default=200_000)
    ap.add_argument("--ours-cpt", required=True,
                    help="json {domain: our chars/token}, from the champion's "
                         "report card")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--ctx-mult", type=int, default=1)
    args = ap.parse_args()
    cpt = json.load(open(args.ours_cpt))
    texts = domain_texts(args.data, args.chars)
    for name in args.models:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(
            name, torch_dtype=torch.float32).to(args.device).eval()
        n = sum(p.numel() for p in model.parameters())
        emb = {id(m.weight): m.weight.numel() for m in
               (model.get_input_embeddings(), model.get_output_embeddings())
               if m is not None}         # tied tables share one id
        row = {"ctx_mult": args.ctx_mult, "model": name, "params": n, "nonemb": n - sum(emb.values())}
        for d, text in texts.items():
            vc, c_model, T = score(model, tok, text, cpt[d], args.device,
                                   ctx_mult=args.ctx_mult)
            row[d] = round(vc, 4)
            print(f"{name:<36} {d:<9} {vc:.4f}  ({c_model:.2f} chars/tok, "
                  f"window {T})", flush=True, file=sys.stderr)
        print(json.dumps(row), flush=True)
        del model
        torch.mps.empty_cache() if args.device == "mps" else None


if __name__ == "__main__":
    main()
