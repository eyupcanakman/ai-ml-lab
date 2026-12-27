"""What does ternary training cost on this GPU, and what is the fastest way
to do it? (2026-10-10)

Ternary = BitNet b1.58 (Ma et al. 2024): every weight of a block matrix is
-1, 0 or +1 times one per-matrix scale (the mean |w|); the layer's input is
rounded to 8-bit integers with a per-row scale (the row's max |x|). The
float weights stay and get the gradient through the rounding as if it were
not there (straight-through estimator).

Sections, each on its own so one failure cannot hide the rest:
  1  environment
  2  raw matmul speed: bf16, int8 (torch._int_mm), fp8 and fp4
     (torch._scaled_mm) at the bit model's, the token model's and a large
     shape
  3  one ternary layer, forward + backward: plain PyTorch (fake-quantized
     bf16), our int8 version (torch._int_mm forward), torchao's
     bitnet_training, torchao's int8 mixed-precision training
  4  the multi-byte bit model's whole training step (width 192, 1,024-byte
     window, 4 bytes ahead): float vs each ternary version, batch 8/32/128,
     CUDA graphs, and the trainer's real CPU-side data path

    python bench_ternary_g4.py [--device cuda] [--quick]
"""
import argparse
import os
import subprocess
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_byte_bits import BitEmbed, codebook, parity_sets  # noqa: E402
from build_token_model import TokenModel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda")
ap.add_argument("--quick", action="store_true", help="tiny counts (smoke)")
args = ap.parse_args()
dev = args.device
CUDA = dev == "cuda"
WARM, N = (2, 3) if args.quick else (15, 40)


def sync():
    if CUDA:
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


def timeit(f, warm=WARM, n=N):
    for _ in range(warm):
        f()
    sync()
    t = time.time()
    for _ in range(n):
        f()
    sync()
    return (time.time() - t) * 1000 / n


def safe(name, f):
    try:
        return f()
    except Exception as e:
        print(f"  {name}: FAILED {type(e).__name__}: {str(e)[:220]}",
              flush=True)
        return None


def section(t):
    print(f"\n== {t}", flush=True)


# ---------------------------------------------------------------- 1
section("1 environment")
print(f"  torch {torch.__version__}", flush=True)
if CUDA:
    p = torch.cuda.get_device_properties(0)
    print(f"  GPU {p.name}, capability {p.major}.{p.minor}, "
          f"{p.total_memory / 2**30:.0f} GB, CUDA {torch.version.cuda}",
          flush=True)
    if not args.quick:
        r = subprocess.run([sys.executable, "-m", "pip", "-q", "install",
                            "torchao"], capture_output=True, text=True)
        print(f"  pip install torchao: rc {r.returncode} "
              f"{r.stderr.strip()[-160:]}", flush=True)
try:
    import torchao
    from torchao import quantize_
    from torchao.prototype.quantized_training import (
        bitnet_training, int8_mixed_precision_training)
    print(f"  torchao {torchao.__version__}", flush=True)
    HAVE_AO = True
except Exception as e:
    print(f"  torchao unavailable: {type(e).__name__}: {str(e)[:160]}",
          flush=True)
    HAVE_AO = False

SHAPES = [("bit model MLP   ", 8192, 192, 768),
          ("token model MLP ", 32768, 512, 2048),
          ("large           ", 8192, 8192, 8192)]


def ru(a, b):
    return (a + b - 1) // b * b


# ---------------------------------------------------------------- 2
if CUDA:
    section("2 raw matmul speed, TFLOPS (int8: TOPS), M x K x N")
    for name, M, K, N_ in SHAPES:
        fl = 2 * M * K * N_
        a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        b = torch.randn(K, N_, device=dev, dtype=torch.bfloat16)
        out = {}
        out["bf16"] = safe("bf16", lambda: timeit(lambda: a @ b))
        a8 = torch.randint(-128, 127, (M, K), device=dev, dtype=torch.int8)
        b8 = torch.randint(-1, 2, (N_, K), device=dev,
                           dtype=torch.int8).t()          # column-major
        out["int8"] = safe("int8", lambda: timeit(
            lambda: torch._int_mm(a8, b8)))
        af = a.to(torch.float8_e4m3fn)
        bf = b.t().contiguous().to(torch.float8_e4m3fn).t()
        one = torch.tensor(1.0, device=dev)
        out["fp8"] = safe("fp8", lambda: timeit(lambda: torch._scaled_mm(
            af, bf, one, one, out_dtype=torch.bfloat16)))
        # fp4 (MXFP4: 32-value blocks, power-of-two scales; all scales 1.0,
        # so their layout cannot change the values, only the size matters)
        a4 = torch.randint(0, 256, (M, K // 2), device=dev,
                           dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        b4 = torch.randint(0, 256, (N_, K // 2), device=dev,
                           dtype=torch.uint8).view(torch.float4_e2m1fn_x2).t()
        sa = torch.full((ru(M, 128) * ru(K // 32, 4),), 127, device=dev,
                        dtype=torch.uint8).view(torch.float8_e8m0fnu)
        sb = torch.full((ru(N_, 128) * ru(K // 32, 4),), 127, device=dev,
                        dtype=torch.uint8).view(torch.float8_e8m0fnu)
        out["fp4"] = safe("fp4", lambda: timeit(lambda: torch._scaled_mm(
            a4, b4, sa, sb, out_dtype=torch.bfloat16)))
        print(f"  {name} {M}x{K}x{N_}: " + "  ".join(
            f"{k} {fl / v / 1e9:7.1f} ({v:.3f} ms)" if v else f"{k} -"
            for k, v in out.items()), flush=True)
        del a, b, a8, b8, af, bf, a4, b4


# ---------------------------------------------------------------- 3
class TernarySTE(nn.Module):
    """BitNet b1.58 in plain PyTorch: ternary weights and 8-bit inputs,
    both rounded in bf16 (fake quantization), straight-through gradients."""

    def __init__(self, lin):
        super().__init__()
        self.weight, self.bias = lin.weight, lin.bias

    def forward(self, x):
        w = self.weight
        s = w.abs().mean().clamp_min(1e-5)
        w = w + ((w / s).round().clamp(-1, 1) * s - w).detach()
        xs = x.abs().amax(-1, keepdim=True).clamp_min(1e-5) / 127
        x = x + ((x / xs).round().clamp(-128, 127) * xs - x).detach()
        return F.linear(x, w, self.bias)


class _Int8Ternary(torch.autograd.Function):
    """Forward on the int8 tensor cores (ternary weights x 8-bit inputs ->
    exact int32 sums); backward in bf16 (input grad through the ternary
    weights, weight grad straight through to the float weights)."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, x, w, bias):
        s = w.abs().mean().clamp_min(1e-5)
        wq = (w / s).round().clamp(-1, 1)
        xs = x.abs().amax(-1, keepdim=True).float().clamp_min(1e-5) / 127
        xq = (x.float() / xs).round().clamp(-128, 127).to(torch.int8)
        y = torch._int_mm(xq, wq.to(torch.int8).t()).float() * (xs * s)
        # the weight gradient uses the rounded inputs, as the plain
        # recipe's straight-through version does
        ctx.save_for_backward((xq.float() * xs).to(torch.bfloat16), wq, s)
        return (y + bias).to(torch.bfloat16)

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, g):
        xr, wq, s = ctx.saved_tensors
        g = g.to(torch.bfloat16)
        gx = g @ (wq * s).to(torch.bfloat16)
        gw = g.t() @ xr
        return gx, gw.float(), g.float().sum(0)


class TernaryInt8(nn.Module):
    def __init__(self, lin):
        super().__init__()
        self.weight, self.bias = lin.weight, lin.bias

    def forward(self, x):
        sh = x.shape
        y = _Int8Ternary.apply(x.reshape(-1, sh[-1]), self.weight, self.bias)
        return y.reshape(*sh[:-1], -1)


def swap(module, cls):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, cls(child))
        else:
            swap(child, cls)


def ternary(model, variant):
    """Make the blocks' matrices ternary (embedding, slot mixer, head and
    norms stay float, as in BitNet)."""
    if variant == "ste":
        swap(model.blocks, TernarySTE)
    elif variant == "int8mm":
        swap(model.blocks, TernaryInt8)
    elif variant == "ao_bitnet":
        quantize_(model.blocks, bitnet_training())
    elif variant == "ao_int8mp":
        quantize_(model.blocks, int8_mixed_precision_training())
    return model


if CUDA:
    section("3 one layer, forward + backward, ms (vs bf16)")
    for name, M, K, N_ in SHAPES[:2]:
        res = {}
        for variant in ("bf16", "ste", "ste+compile", "int8mm",
                        "int8mm+compile", "ao_bitnet+compile",
                        "ao_int8mp+compile"):
            if variant.startswith("ao_") and not HAVE_AO:
                continue

            def make():
                m = nn.Sequential(nn.Linear(K, N_, device=dev))
                base = variant.split("+")[0]
                if base == "ste":
                    swap(m, TernarySTE)
                elif base == "int8mm":
                    swap(m, TernaryInt8)
                elif base == "ao_bitnet":
                    quantize_(m, bitnet_training())
                elif base == "ao_int8mp":
                    quantize_(m, int8_mixed_precision_training())
                if "compile" in variant:
                    m = torch.compile(m)
                x = torch.randn(M, K, device=dev, dtype=torch.bfloat16,
                                requires_grad=True)

                def f():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        y = m(x)
                    y.float().sum().backward()
                return timeit(f)
            res[variant] = safe(variant, make)
        b = res.get("bf16")
        print(f"  {name}: " + "  ".join(
            f"{k} {v:.3f}" + (f" ({v / b:.2f}x)" if b else "")
            for k, v in res.items() if v), flush=True)


# ---------------------------------------------------------------- 4
def build(T=1024, hidden=192, heads=6, n_out=12, K=4):
    torch.manual_seed(0)
    m = TokenModel(256, hidden, hidden, T, 4, 14, heads, 32, 4, swiglu=True,
                   nope_heads=1, canon=True, tie=False, qk_norm=True,
                   vres=True, final_norm=True)
    m.emb = BitEmbed(hidden)
    del m.fc2
    m.return_h = True
    head = nn.Linear(hidden, K * n_out)
    return m.to(dev), head.to(dev)


def step_bench(label, B, variant="float", mode=None, cpu_data=False, T=1024,
               K=4):
    model, head = build(T)
    if variant != "float":
        ternary(model, variant)
    params = [p for p in list(model.parameters()) + list(head.parameters())
              if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, fused=CUDA)
    fwd = torch.compile(model, mode=mode)
    C = codebook(parity_sets(12)).to(dev)
    wts = torch.tensor([1.0] + [0.1] * (K - 1), device=dev)
    data = (torch.randint(0, 256, (50_000_000,), dtype=torch.uint8)
            if cpu_data else None)
    amp_dev = "cuda" if CUDA else dev

    def one():
        if cpu_data:                       # the trainer's path
            s = torch.randint(0, len(data) - T - K, (B,))
            w = data[s[:, None] + torch.arange(T + K)].long().to(dev)
        else:
            w = torch.randint(0, 256, (B, T + K), device=dev)
        with torch.autocast(amp_dev, dtype=torch.bfloat16):
            z = head(fwd(w[:, :T])).float().unflatten(-1, (K, 12))
        y = torch.stack([w[:, k:T + k] for k in range(1, K + 1)], -1)
        per = F.binary_cross_entropy_with_logits(
            z, C[y], reduction="none").sum(-1)
        loss = (per * wts).sum() / per[..., 0].numel()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    ms = timeit(one, warm=WARM + 5)
    print(f"  {label:<44} {ms:7.2f} ms/step  "
          f"{B * T / ms:7.0f}k bytes/s", flush=True)
    del model, head, opt, fwd
    if CUDA:
        torch.cuda.empty_cache()
    return ms


section("4 multi-byte bit model training step (w192, 1,024 window, 4 ahead)")
runs = [("float, batch 8 (today's run)", 8, "float", None, False),
        ("float, batch 8, trainer's CPU data path", 8, "float", None, True),
        ("float, batch 8, CUDA graphs", 8, "float", "reduce-overhead", False),
        ("float, batch 32", 32, "float", None, False),
        ("float, batch 128", 128, "float", None, False),
        ("ternary plain PyTorch, batch 8", 8, "ste", None, False),
        ("ternary plain PyTorch, batch 32", 32, "ste", None, False),
        ("ternary plain PyTorch, batch 128", 128, "ste", None, False),
        ("ternary int8 forward, batch 8", 8, "int8mm", None, False),
        ("ternary int8 forward, batch 32", 32, "int8mm", None, False),
        ("ternary int8 forward, batch 128", 128, "int8mm", None, False),
        ("ternary torchao bitnet, batch 8", 8, "ao_bitnet", None, False),
        ("ternary torchao bitnet, batch 32", 32, "ao_bitnet", None, False),
        ("ternary torchao bitnet, batch 128", 128, "ao_bitnet", None, False),
        ("ternary plain PyTorch, batch 8, CUDA graphs", 8, "ste",
         "reduce-overhead", False)]
if not CUDA:
    runs = [r for r in runs if r[2] in ("float", "ste") and not r[4]
            and r[3] is None and r[1] == 8]
for label, B, variant, mode, cpu in runs:
    if variant.startswith("ao_") and not HAVE_AO:
        continue
    if variant == "int8mm" and not CUDA:
        continue
    safe(label, lambda: step_bench(label, B, variant, mode, cpu))

print("\ndone: probe finished", flush=True)
