# Gemma 4 26B-A4B byte budget for remote experts (config.json values)
d, eh, n_exp, topk, L = 2816, 704, 128, 8, 30
dense_h, vocab = 2112, 262144
B = 0.5  # bytes per weight at 4-bit (same convention as options.py)
exp_w = 3 * d * eh
bank_w = exp_w * n_exp * L
dense_w = 3 * d * dense_h * L
emb_w = vocab * d
print(f"one expert: {exp_w:,} weights = {exp_w*B/1e6:.2f} MB")
print(f"expert bank: {bank_w/1e9:.2f}B weights = {bank_w*B/1e9:.1f} GB")
print(f"always-on dense MLP: {dense_w/1e9:.3f}B, embedding {emb_w/1e9:.3f}B")
per_tok = topk * L * exp_w * B
print(f"expert bytes per token if nothing cached: {per_tok/1e6:.0f} MB")
net = 25e6; rtt = 0.029; cap_compute = 17.0  # 5G 200 Mbit/s; phone 4B-active speed from table 1
print()
print("tok/s on 5G: rows = share of expert fetches that miss the RAM cache, cols = share of columns fetched per expert")
fs = [1.0, 0.5, 0.25, 0.1]
print("miss   " + "  ".join(f"f={f:<5}" for f in fs))
for r in [1.0, 0.5, 0.2, 0.1, 0.05, 0.02]:
    row = []
    for f in fs:
        b = per_tok * f * r
        t = b / net + rtt
        row.append(min(1 / t, cap_compute))
    print(f"{r:<6} " + "  ".join(f"{x:7.2f}" for x in row))
print()
print("MB per 500-token answer:")
for r in [1.0, 0.2, 0.05]:
    print(r, "  ".join(f"{per_tok*f*r*500/1e9:6.1f}GB" for f in fs))
print()
print("per-task download (experts the task uses, fetched once):")
for share in [1.0, 0.5, 0.25, 0.125, 0.0625]:
    for f in [1.0, 0.5]:
        gb = bank_w * B * share * f / 1e9
        print(f"  experts used {share:.4f}, columns kept {f}: {gb:5.2f} GB, 5G {gb*1e9/net:6.0f} s")
# split into sub-experts
for g in [88, 44, 22, 1]:
    n = eh // g
    print(f"split into {n} pieces of {g} columns: {3*d*g*B/1e3:.1f} KB each, {n*n_exp*L:,} pieces")
