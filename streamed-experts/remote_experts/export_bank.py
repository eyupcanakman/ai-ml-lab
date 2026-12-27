"""Cut Granite 3.0 1B-A400M into an expert bank the server can send.

Every expert of every layer becomes one file:
    BANK/bf16/L{layer:02d}_E{expert:02d}.bin  gate_up (1024 x 1024) then down
                                              (1024 x 512), bf16, row-major
    BANK/int4/L{layer:02d}_E{expert:02d}.bin  the same weights at 4 bits: two
                                              weights per byte, then one fp16
                                              scale per 32 weights
The client keeps everything else (embedding, attention, norms, routers) and
loads it from the original checkpoint, then drops the experts.

    .venv/bin/python remote_experts/export_bank.py
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM

GROUP = 32


def quant_int4(w):
    """Symmetric 4-bit: q in -8..7, w ~ q * scale, one scale per GROUP weights."""
    g = w.reshape(-1, GROUP)
    scale = (g.abs().amax(1, keepdim=True) / 7).clamp_min(1e-12).half()
    q = torch.clamp(torch.round(g / scale.float()), -8, 7).to(torch.int16) + 8
    q = q.reshape(-1).to(torch.uint8)
    packed = q[0::2] | (q[1::2] << 4)
    return packed.numpy().tobytes() + scale.reshape(-1).numpy().tobytes()


def dequant_int4(buf, n):
    """Inverse of quant_int4 for n weights; returns a flat float32 tensor."""
    packed = torch.frombuffer(bytearray(buf[:n // 2]), dtype=torch.uint8)
    scale = torch.frombuffer(bytearray(buf[n // 2:]), dtype=torch.float16)
    q = torch.stack([packed & 15, packed >> 4], 1).reshape(-1).to(torch.int16)
    return ((q - 8).float().reshape(-1, GROUP) * scale.float()[:, None]).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/granite-3.0-1b-a400m-base")
    ap.add_argument("--bank", default="models/granite_bank")
    a = ap.parse_args()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32)
    cfg = model.config
    for fmt in ("bf16", "int4"):
        os.makedirs(f"{a.bank}/{fmt}", exist_ok=True)
    sizes = {}
    worst = 0.0
    for li, layer in enumerate(model.model.layers):
        ex = layer.block_sparse_moe.experts
        for e in range(cfg.num_local_experts):
            gu = ex.gate_up_proj[e].detach().contiguous()
            dn = ex.down_proj[e].detach().contiguous()
            flat = torch.cat([gu.reshape(-1), dn.reshape(-1)])
            name = f"L{li:02d}_E{e:02d}.bin"
            b16 = flat.to(torch.bfloat16).view(torch.int16).numpy().tobytes()
            b4 = quant_int4(flat)
            with open(f"{a.bank}/bf16/{name}", "wb") as f:
                f.write(b16)
            with open(f"{a.bank}/int4/{name}", "wb") as f:
                f.write(b4)
            sizes = {"bf16": len(b16), "int4": len(b4)}
            back = dequant_int4(b4, flat.numel())
            worst = max(worst, ((back - flat).abs().max() /
                                flat.abs().max()).item())
    meta = {
        "model": a.model,
        "layers": cfg.num_hidden_layers,
        "experts": cfg.num_local_experts,
        "top_k": cfg.num_experts_per_tok,
        "gate_up_shape": list(model.model.layers[0].block_sparse_moe.experts
                              .gate_up_proj.shape[1:]),
        "down_shape": list(model.model.layers[0].block_sparse_moe.experts
                           .down_proj.shape[1:]),
        "group": GROUP,
        "bytes_per_expert": sizes,
        "int4_worst_rel_err": worst,
    }
    json.dump(meta, open(f"{a.bank}/meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
