"""Design options for 'big bank on a server, small compute on the device'.
All weights 4-bit (0.5 byte). Decode speed = memory bandwidth / bytes of active
weights read per token, times 0.5 for real-world overhead (assumption)."""
B = 0.5          # bytes per weight
EFF = 0.5        # share of the bandwidth limit reached in practice (assumption)

DEV = {  # name: (memory bandwidth GB/s, RAM usable for the model GB)
    "phone 8 GB":            (68, 3),
    "phone 12 GB":           (77, 6),
    "MacBook Air M5 16 GB":  (153.6, 10),
    "MacBook Pro M5 Pro 64": (307, 48),
    "PC + RTX 4060 8 GB":    (272, 7),
    "PC + RTX 4090 24 GB":   (1008, 22),
}
print("1) local decode speed, tokens/s (4-bit), '-' = does not fit")
acts = (0.5, 1, 2, 4, 8, 16, 32)
print(f"{'device':<24}" + "".join(f"{a:>7}B" for a in acts))
for d, (bw, ram) in DEV.items():
    row = f"{d:<24}"
    for a in acts:
        gb = a * B
        row += f"{(bw / gb * EFF):>8.0f}" if gb <= ram else f"{'-':>8}"
    print(row)

# 2) one task on a phone over median 5G: a 32B model would write 500 tokens
BW_MBIT, RTT = 200, 0.029
phone_bw = 68
def local_tps(active_b):
    return phone_bw / (active_b * B) * EFF
def dl(mb):                       # seconds to download mb megabytes
    return mb * 8 / BW_MBIT
print("\n2) one task, phone 8 GB on 5G (200 Mbit/s, 29 ms); 32B model writes 500 tokens")
print("   slice writes m x 500 tokens; time = wait before first token + generation")
rows = []
# name, MB before first token, MB per token, round trips per token, active B on device, server-side tok/s
opts = [
    ("server runs a 32B model (text over network)", 0, 0.0005, 0, None, 40),
    ("per-token expert streaming, 32B active", 0, 16000, 16, 32, None),
    ("per-token expert streaming, 2B active", 0, 950, 16, 2, None),
    ("full 2B slice downloaded per task", 1000, 0, 0, 2, None),
    ("2B public base on device + 70M-weight task delta", 35, 0, 0, 2, None),
    ("base + delta + fact-row lookups (5 KB/token)", 35, 0.005, 1, 2, None),
    ("same, rows prefetched for top-4 next tokens", 35, 0.020, 0, 2, None),
    ("base + delta + per-conversation knowledge bundle 200M", 135, 0, 0, 2.2, None),
]
for name, mb0, mbt, rt, act, srv in opts:
    out = f"{name:<52} first token {dl(mb0) + RTT:>6.1f} s |"
    for m in (1, 3, 10):
        n = 500 * (1 if srv else m)
        if srv:
            t = RTT + n / srv
        else:
            per_tok = 1 / local_tps(act) + mbt * 8 / BW_MBIT + rt * RTT
            t = dl(mb0) + RTT + n * per_tok
        out += f" m={m}: {t:>9.0f} s" if t < 1e6 else f" m={m}: {'>11 days':>11}"
        if srv:
            out += " " * 0
    mb_task = mb0 + mbt * 500 * 3
    out += f" | data (m=3) {mb_task/1000:>8.2f} GB"
    print(out)

# 3) the bank as a library of slices
print("\n3) bank = library (4-bit)")
for bank_t in (10, 100):
    for name, w in (("full 2B slices", 2e9), ("full 8B slices", 8e9), ("70M-weight deltas", 7e7), ("200M knowledge bundles", 2e8)):
        print(f"   {bank_t}T bank as {name:<24}: {bank_t*1e12/w:>12,.0f} of them, {bank_t*1e12*B/1e12:.0f} TB")

# 4) cost to build one slice by distillation (rough)
GPU_FLOPS, PRICE = 989e12, 2.0     # H100 bf16 dense peak, $ per GPU-hour (assumption)
def cost(flops, util):
    h = flops / (GPU_FLOPS * util) / 3600
    return h, h * PRICE
print("\n4) building one slice by distillation from a 32B-active teacher (rough)")
for name, w, toks in (("full 2B slice", 2e9, 40e9), ("70M delta on a 2B base", 2e9, 0.5e9)):
    gen_h, gen_c = cost(2 * 32e9 * toks, 0.2)        # teacher writes the training text
    tr_h, tr_c = cost(6 * w * toks, 0.4)              # student training (delta: still runs the base)
    print(f"   {name:<24} {toks/1e9:>5.1f}B teacher tokens: generate {gen_h:>7,.0f} GPU-h + train {tr_h:>6,.0f} GPU-h"
          f" = ${gen_c + tr_c:>9,.0f}")
