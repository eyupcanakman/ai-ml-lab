"""Where does a training step of the byte-bits model spend its time on the
Mac GPU, and which switches make it faster? (2026-10-10)

Same model and step as build_byte_bits.py (width 128, 14 blocks, 8-output
head, batch 32 x 256 bytes, bf16 autocast). Each variant runs WARM steps,
then TIMED steps with a GPU sync around every phase.

    .venv/bin/python bench_byte_bits.py
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import build_token_model as btm
from build_byte_bits import BitEmbed, bits_of, byte_data
from build_token_model import TokenModel, adamw_param_groups

WARM, TIMED = 30, 60
dev = "mps"


def build(hidden=128, blocks=14, heads=4, T=256):
    torch.manual_seed(0)
    m = TokenModel(256, hidden, hidden, T, 4, blocks, heads, 32, 4,
                   swiglu=True, nope_heads=1, canon=True, tie=False,
                   qk_norm=True, vres=True, final_norm=True)
    m.emb = BitEmbed(hidden)
    del m.fc2
    m.return_h = True
    head = nn.Linear(hidden, 8)
    return m.to(dev), head.to(dev)


_SDPA = F.scaled_dot_product_attention


def _sdpa_fp32(q, k, v, *a, **kw):
    return _SDPA(q.float(), k.float(), v.float(), *a, **kw).to(q.dtype)


def run(name, taps=False, fused=False, gpu_data=False, amp=True,
        clip=True, compile_=False, B=32, T=256, attn32=False, hidden=128,
        blocks=14, heads=4):
    btm.CANON_TAPS = taps
    btm.F.scaled_dot_product_attention = _sdpa_fp32 if attn32 else _SDPA
    model, head = build(hidden, blocks, heads, T)
    groups = adamw_param_groups(model, wd=0.1)
    groups.append({"params": list(head.parameters()), "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=1e-3, **({"fused": True} if fused
                                                 else {}))
    fwd = torch.compile(model) if compile_ else model
    train = torch.from_numpy(np.asarray(byte_data("train")[:50_000_000],
                                        np.uint8))
    train_d = train.to(dev) if gpu_data else None
    params = list(model.parameters()) + list(head.parameters())
    tt = {k: 0.0 for k in ("data", "fwd", "bwd", "clip", "opt")}

    def sync():
        torch.mps.synchronize()

    for step in range(WARM + TIMED):
        on = step >= WARM
        sync(); t0 = time.time()
        s = torch.randint(0, len(train) - T - 1, (B,))
        ix = s[:, None] + torch.arange(T + 1)
        w = (train_d[ix.to(dev)].long() if gpu_data
             else train[ix].long().to(dev))
        sync(); t1 = time.time()
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
            z = head(fwd(w[:, :T])).float()
        loss = F.binary_cross_entropy_with_logits(
            z, bits_of(w[:, 1:]), reduction="sum") / w[:, 1:].numel()
        sync(); t2 = time.time()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        sync(); t3 = time.time()
        if clip:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        sync(); t4 = time.time()
        opt.step()
        sync(); t5 = time.time()
        if on:
            for k, a, b in (("data", t0, t1), ("fwd", t1, t2),
                            ("bwd", t2, t3), ("clip", t3, t4),
                            ("opt", t4, t5)):
                tt[k] += (b - a) * 1000 / TIMED
    tot = sum(tt.values())
    print(f"{name:<34} {tot:7.1f} ms/step  {tot * 1000 / (B * T):5.2f} "
          f"ms/1k bytes  " + "  ".join(
        f"{k} {v:5.1f}" for k, v in tt.items()), flush=True)
    return tot


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["shapes"]:
        for name, kw in (
                ("w128 T256 B32 (now)", dict(hidden=128, heads=4)),
                ("w192 T256 B32 (2.2x weights)", dict(hidden=192, heads=6)),
                ("w128 28 blocks T256 B32 (2x)", dict(blocks=28)),
                ("w192 T1024 B8", dict(hidden=192, heads=6, T=1024, B=8)),
                ("w128 T1024 B8", dict(T=1024, B=8))):
            run(name, compile_=True, fused=True, **kw)
        raise SystemExit
    if sys.argv[1:] == ["more"]:
        run("baseline")
        run("attention in fp32", attn32=True)
        run("fused AdamW + attention fp32", fused=True, attn32=True)
        run("batch 64", B=64)
        run("batch 128", B=128)
        run("torch.compile", compile_=True)
        raise SystemExit
    run("baseline")
    run("canon as shifted adds (taps)", taps=True)
    run("fused AdamW", fused=True)
    run("data indexed on the GPU", gpu_data=True)
    run("fp32 (no bf16 autocast)", amp=False)
    run("no gradient clipping", clip=False)
