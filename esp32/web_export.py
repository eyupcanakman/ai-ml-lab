"""Files for the browser demo (lab.eyupcanakman.com/esp32llm).

python esp32/web_export.py <ckpt>

  esp32/web/site/esp32llm/device.bin   what the ESP32 keeps in flash: all weights except the expert
                                        bank, int8 per row (same named-block format as fw/model.bin)
  esp32/web/rowsrv/bank_l<l>.bin        the server bank, one file per fetch layer: 65,536 experts x
                                        68 bytes (4-bit: up 32 packed bytes + fp16 scale, down the same),
                                        the same records the ESP32 gets over WiFi (fw_export.py FW_ROWS4)
  Subkeys are int8 on the chip (fw_ref.keys8); device.bin holds their dequantized, renormalized float
  equivalent, which gives the same scores.

The row server only reads these 132-byte records and sends them back; it does no arithmetic.
"""
import math
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fw_ref import keys8, load, q8_rows  # noqa: E402
from llama import ffn_hidden  # noqa: E402


def write_blocks(path, blocks):
    names = list(blocks)
    hdr = 8 + 32 * len(names)
    off, table, data = (hdr + 15) // 16 * 16, [], b""
    for n in names:
        b = np.ascontiguousarray(blocks[n]).tobytes()
        table.append(struct.pack("<24sII", n.encode(), off + len(data), len(b)))
        data += b + b"\0" * ((-len(b)) % 16)
    out = struct.pack("<4sI", b"ESPM", len(names)) + b"".join(table)
    out += b"\0" * (off - len(out)) + data
    open(path, "wb").write(out)
    return len(out)


def main():
    m, c = load(sys.argv[1])
    site = os.path.join(HERE, "web", "site", "esp32llm")
    srv = os.path.join(HERE, "web", "rowsrv")
    os.makedirs(site, exist_ok=True)
    os.makedirs(srv, exist_ok=True)
    blocks = {}

    def q8(name, w):
        q, s, _ = q8_rows(w.detach().float())
        blocks[name + ".q"] = q.numpy().astype(np.int8)
        blocks[name + ".s"] = s.float().numpy()

    fl = sorted({int(v) for v in c.fetch_layers.split(",") if v != ""})  # empty for a dense model
    q8("emb", m.tok_embeddings.weight)
    for l, b in enumerate(m.layers):
        for n in ("wq", "wk", "wv", "wo"):
            q8(f"l{l}.{n}", getattr(b.attention, n).weight)
        blocks[f"l{l}.an"] = b.attention_norm.weight.detach().float().numpy()
        blocks[f"l{l}.fn"] = b.ffn_norm.weight.detach().float().numpy()
        f = b.feed_forward
        if l in fl:
            q8(f"l{l}.query", f.query.weight)
            k8, ks, _ = keys8(f.keys.detach().float().numpy())
            blocks[f"l{l}.keys"] = (k8.astype(np.float32) * ks[..., None]).astype(np.float32)
            blocks[f"l{l}.temp"] = np.array([min(math.exp(float(f.log_t.detach())), c.pk_tmax)], np.float32)
            hd = c.dim // 2 + 2
            rec = np.zeros((c.pk_sub ** 2, 2 * hd), np.uint8)
            for j, w in enumerate((f.up.weight, f.down.weight)):  # as fw_export.py FW_ROWS4: scale max/7, -7..7
                wf = w.detach().float()
                sc = (wf.abs().amax(1, keepdim=True) / 7.0).clamp(min=1e-12).half().float()
                nib = torch.round(wf / sc).clamp(-7, 7).to(torch.int8).numpy().astype(np.uint8) & 0x0F
                rec[:, j * hd: j * hd + hd - 2] = nib[:, 0::2] | (nib[:, 1::2] << 4)
                rec[:, j * hd + hd - 2: j * hd + hd] = sc.squeeze(1).half().numpy().view(np.uint8).reshape(-1, 2)
            rec.tofile(os.path.join(srv, f"bank_l{l}.bin"))
        else:
            for n in ("w1", "w2", "w3"):
                q8(f"l{l}.{n}", getattr(f, n).weight)
    blocks["norm"] = m.norm.weight.detach().float().numpy()
    blocks["vocab"] = np.frombuffer(open(os.path.join(HERE, "data", "ref", "tok512.bin"), "rb").read(), np.uint8)
    blocks["cfg"] = np.array([c.dim, c.n_layers, c.n_heads, c.n_kv_heads, c.vocab_size, ffn_hidden(c),
                              c.pk_sub, c.pk_dim, c.pk_topk, c.fetch_k, sum(1 << l for l in fl),
                              getattr(c, "route_from", -2), int(bool(fl)), 4], np.int32)  # bf16 KV as on the board (dense rival: fp32), 4-bit rows
    n = write_blocks(os.path.join(site, os.environ.get("WEB_OUT", "device.bin")), blocks)  # WEB_OUT=dense.bin for the dense rival
    print(f"device.bin {n / 1024:.0f} KB; banks: {len(fl)} x {c.pk_sub ** 2 * (c.dim + 4) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
