"""Write esp32/fw/model.bin: the flash data the firmware reads, plus the expected tokens.

python esp32/fw_export.py <ckpt> [n_tokens]

Everything is quantized the way the chip stores it: every 2-D weight as per-row int8 + one scale per
row (device weights fp32 scale; server rows fp16 scale = the 66-byte wire format), norms, normalized
subkeys and temperatures in fp32. The expected tokens come from fw_ref.Ref running on exactly these
numbers, so the firmware must reproduce them (up to float summation order at near-ties).

Because the Wokwi free tier cannot reach the Mac, the expert rows the test prompt fetches are stored in
the same file (sorted ids per fetch layer); the firmware's fetch function looks them up there. On the
real board only that function changes (a TCP request to the row server).

File format: magic "ESPM", u32 entry count, then entries of (char name[24], u32 offset, u32 bytes);
data blocks follow, each 16-byte aligned. Names: see main().
"""
import json
import math
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fw_ref import Ref, keys8, load, q8_rows  # noqa: E402
from llama import ffn_hidden, load_llama2c  # noqa: E402


def main():
    path = sys.argv[1]
    ntok = int(sys.argv[2]) if len(sys.argv) > 2 else 48
    if path.endswith("stories260K.pt"):  # dense llama2.c checkpoint, for timing calibration
        m = load_llama2c(path)[0].eval(); c = m.c
    else:
        m, c = load(path)
    blocks = {}

    def q8(name, w, half=False):
        if os.environ.get("FW_FP32") and not half:  # fp32 build: device weights as plain floats
            blocks[name + ".f"] = w.detach().float().numpy()
            return
        q, s, deq = q8_rows(w.detach().float())
        blocks[name + ".q"] = q.numpy().astype(np.int8)
        blocks[name + ".s"] = s.numpy().astype(np.float16) if half else s.float().numpy()
        with torch.no_grad():
            w.copy_(deq)

    fl = sorted({int(v) for v in c.fetch_layers.split(",")}) if c.fetch_layers else ([c.fetch_layer] if c.fetch_layer >= 0 else [])
    q8("emb", m.tok_embeddings.weight)  # tied with the output head
    for l, b in enumerate(m.layers):
        a = b.attention
        for n in ("wq", "wk", "wv", "wo"):
            q8(f"l{l}.{n}", getattr(a, n).weight)
        blocks[f"l{l}.an"] = b.attention_norm.weight.detach().float().numpy()
        blocks[f"l{l}.fn"] = b.ffn_norm.weight.detach().float().numpy()
        f = b.feed_forward
        if l in fl:
            q8(f"l{l}.query", f.query.weight)
            k = f.keys.detach().float()
            kn = k / k.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            if os.environ.get("FW_KEYS8") == "1":
                # int8 subkeys (a quarter of the flash reads): per-row scale, with 1/|dequantized row| folded in so
                # q . (k8 * scale) is the cosine with the renormalized dequantized key, which is what the reference
                # (and the model's cosine routing) computes from the dequantized keys below
                k8, ks8, deq = keys8(kn.numpy())  # one function for export and reference
                blocks[f"l{l}.keys.q"] = k8
                blocks[f"l{l}.keys.s"] = ks8
                blocks[f"l{l}.keys"] = deq  # for the reference only; removed before writing
            else:
                blocks[f"l{l}.keys"] = kn.numpy()
            t = min(math.exp(float(f.log_t)), c.pk_tmax)
            blocks[f"l{l}.temp"] = np.array([t], np.float32)
            if os.environ.get("FW_ROWS4") == "1":
                # 4-bit rows: per-row fp16 scale, values -7..7. Flash keeps them unpacked (int8 blocks, test path);
                # the server bank (FW_BANK4_DIR) gets the packed 68-byte wire records from the same numbers
                hd = f.up.weight.shape[1] // 2 + 2  # one half-record: dim/2 packed bytes + fp16 scale (34 at dim 64)
                rec = np.zeros((f.up.weight.shape[0], 2 * hd), np.uint8)
                for j, (nm, w) in enumerate((("up", f.up.weight), ("down", f.down.weight))):
                    wf = w.detach().float()
                    sc = (wf.abs().amax(1, keepdim=True) / 7.0).clamp(min=1e-12).half().float()
                    q = torch.round(wf / sc).clamp(-7, 7)
                    with torch.no_grad():
                        w.copy_(q * sc)
                    qi = q.to(torch.int8).numpy()
                    blocks[f"l{l}.{nm}.q"] = qi
                    blocks[f"l{l}.{nm}.s"] = sc.squeeze(1).half().numpy()
                    nib = qi.astype(np.uint8) & 0x0F
                    rec[:, j * hd: j * hd + hd - 2] = nib[:, 0::2] | (nib[:, 1::2] << 4)
                    rec[:, j * hd + hd - 2: j * hd + hd] = sc.squeeze(1).half().numpy().view(np.uint8).reshape(-1, 2)
                if os.environ.get("FW_BANK4_DIR"):
                    os.makedirs(os.environ["FW_BANK4_DIR"], exist_ok=True)
                    rec.tofile(os.path.join(os.environ["FW_BANK4_DIR"], f"bank4_l{l}.bin"))
            else:
                q8(f"l{l}.up", f.up.weight, half=True)  # dequantized in the model; rows saved below
                q8(f"l{l}.down", f.down.weight, half=True)
        else:
            for n in ("w1", "w2", "w3"):
                q8(f"l{l}.{n}", getattr(f, n).weight)
    blocks["norm"] = m.norm.weight.detach().float().numpy()

    # expected tokens: greedy from BOS + prompt, NumPy reference on the quantized numbers
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=os.path.join(HERE, "data", "ref", "tok512.model"))
    prompt = [1] + sp.encode("Once upon a time")
    r = Ref(m, c)
    # the reference normalizes subkeys itself; use the stored normalized ones so both see identical numbers
    for l in fl:
        r.sd[f"layers.{l}.feed_forward.keys"] = blocks[f"l{l}.keys"]
    toks = list(prompt)
    for i in range(ntok - 1):
        lg = r.step(toks[i], i)
        if i >= len(prompt) - 1:
            toks.append(int(lg.argmax()))
    print("expected text:", sp.decode(toks[1:]))

    # rows of the experts these tokens fetch (the full bank stays out: 4 x 65,536 x 132 B = 33 MB)
    for k, l in enumerate(fl):
        # FW_ROW_TOKENS=n keeps rows for the first n tokens only (timing runs longer than the flash can hold;
        # later lookups miss and are zero-filled, so the text diverges but the work per token is the same)
        nkeep = int(os.environ.get("FW_ROW_TOKENS", "0")) or len(r.fetched)
        ids = np.array(sorted({int(e) for t in r.fetched[:nkeep] for e in t[k]}), np.uint32)
        blocks[f"l{l}.ids"] = ids
        for n in ("up", "down"):
            blocks[f"l{l}.{n}.q"] = blocks[f"l{l}.{n}.q"][ids]
            blocks[f"l{l}.{n}.s"] = blocks[f"l{l}.{n}.s"][ids]
        print(f"layer {l}: {len(ids)} distinct experts")
    if os.environ.get("FW_KEYS8") == "1":
        for l in fl:
            del blocks[f"l{l}.keys"]
    blocks["tokens"] = np.array(toks, np.int32)
    blocks["nprompt"] = np.array([len(prompt)], np.int32)
    # vocab strings for printing: llama2.c tokenizer.bin layout (max_len, then score/len/bytes per token)
    tb = open(os.path.join(HERE, "data", "ref", "tok512.bin"), "rb").read()
    blocks["vocab"] = np.frombuffer(tb, np.uint8)
    cfg = np.array([c.dim, c.n_layers, c.n_heads, c.n_kv_heads, c.vocab_size, ffn_hidden(c),
                    c.pk_sub, c.pk_dim, c.pk_topk, c.fetch_k, sum(1 << l for l in fl),
                    getattr(c, "route_from", -2), 2 if os.environ.get("FW_KV8") == "1" else int(os.environ.get("FW_KV_BF16") == "1"),
                    4 if os.environ.get("FW_ROWS4") == "1" else 8], np.int32)
    blocks["cfg"] = cfg

    names = list(blocks)
    hdr = 8 + 32 * len(names)
    off, table, data = (hdr + 15) // 16 * 16, [], b""
    for n in names:
        b = np.ascontiguousarray(blocks[n]).tobytes()
        assert len(n) < 24
        table.append(struct.pack("<24sII", n.encode(), off + len(data), len(b)))
        data += b + b"\0" * ((-len(b)) % 16)
    out = struct.pack("<4sI", b"ESPM", len(names)) + b"".join(table)
    out += b"\0" * (off - len(out)) + data
    os.makedirs(os.path.join(HERE, "fw"), exist_ok=True)
    open(os.path.join(HERE, "fw", os.environ.get("FW_OUT", "model.bin")), "wb").write(out)
    json.dump({"tokens": toks, "nprompt": len(prompt), "text": sp.decode(toks[1:])},
              open(os.path.join(HERE, "fw", os.environ.get("FW_OUT", "model.bin").replace(".bin", "_expected.json")), "w"))
    print(f"model.bin {len(out) / 1024:.0f} KB, {len(names)} blocks")


if __name__ == "__main__":
    main()
