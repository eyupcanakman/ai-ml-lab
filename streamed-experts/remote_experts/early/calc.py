"""Remote-expert streaming: per-token cost for 10B-A0.2B and 100B-A0.2B.
Shape: width 1024, 16 blocks, vocab 32,000. Shared part (embedding 32.8M +
attention 67.1M) = 0.1B, always in RAM. Routed: 4 experts per block per token,
each a SwiGLU MLP 1024 -> 512 -> 1024 = 1,572,864 weights; 400 experts per
block (10B) or 4,000 (100B). Weights 4-bit (0.5 byte) unless noted."""
import numpy as np
W_EXP = 3 * 1024 * 512
BLK, K = 16, 4
SHARED = 32000 * 1024 + 16 * 4 * 1024**2
BPW = 0.5
exp_mb = W_EXP * BPW / 1e6
tok_mb = BLK * K * exp_mb                                   # all routed experts of one token
print(f"expert {W_EXP:,} weights = {exp_mb:.3f} MB (4-bit); routed per token {tok_mb:.1f} MB; "
      f"shared {SHARED/1e6:.1f}M weights = {SHARED*BPW/1e6:.0f} MB")
for name, E in (("10B", 400), ("100B", 4000)):
    tot = SHARED + BLK * E * W_EXP
    print(f"{name}: {tot/1e9:.2f}B weights, routed bank {BLK*E*W_EXP*BPW/1e9:.1f} GB at 4-bit, "
          f"{BLK*E*W_EXP*2/1e9:.0f} GB at 16-bit; active {(SHARED+BLK*K*W_EXP)/1e9:.3f}B")

# measured on corpus6 val (token_skew.py): token-id routing, frequency-grouped table, static cache
def hit_tokenid(c):
    xs, ys = [0, .06, .12, .30, .60, 1.0], [0, .642, .736, .867, .959, 1.0]
    return float(np.interp(c, xs, ys))

LINKS = {  # download Mbit/s, round trip ms
    "4G": (35, 40), "5G country avg": (169, 30), "5G global median": (200, 29), "5G good (US T-Mobile)": (314, 44),
    "home broadband": (50, 15), "Fiber 1G over Wi-Fi": (600, 12), "Fiber 1G wired": (940, 10),
    "Fiber 10G wired": (9400, 5), "Home server over Wi-Fi 6/7": (1500, 3),
}
DEV = {  # RAM the model may use for cached experts (GB), memory bandwidth GB/s
    "phone 8 GB": (3, 68), "phone 12 GB": (6, 77), "MacBook Air M5 16 GB": (10, 153.6),
    "MacBook Air M5 32 GB": (24, 153.6), "MacBook Pro M5 Pro 64 GB": (48, 307), "PC 32 GB DDR5": (24, 80),
}
CASES = [("phone 8 GB", "4G"), ("phone 8 GB", "5G country avg"), ("phone 8 GB", "5G global median"),
         ("phone 12 GB", "5G good (US T-Mobile)"), ("phone 8 GB", "Home server over Wi-Fi 6/7"),
         ("MacBook Air M5 16 GB", "home broadband"), ("MacBook Air M5 16 GB", "Fiber 1G over Wi-Fi"),
         ("MacBook Pro M5 Pro 64 GB", "Fiber 1G over Wi-Fi"), ("PC 32 GB DDR5", "Fiber 1G wired"),
         ("PC 32 GB DDR5", "Fiber 10G wired")]

def token_time(m, mbps, rtt_ms, per_block):
    mb = tok_mb * m
    if m <= 0:
        return 0.0, 0.0, 0.0
    waits = BLK * (1 - (1 - m) ** K) if per_block else 1     # round trips that cannot overlap
    lat = waits * rtt_ms / 1000
    return lat + mb * 8 / mbps, mb, lat

for name, E in (("10B", 400), ("100B", 4000)):
    bank = BLK * E * W_EXP * BPW / 1e9
    print(f"\n=== {name}-A0.2B, bank {bank:.1f} GB at 4-bit")
    print(f"{'device':<26}{'link':<26}{'cache':>6} | {'learned router':^34} | {'token-id router':^34}")
    print(f"{'':<58} | {'miss':>5} {'tok/s':>6} {'need@1':>8} {'GB/h':>6} | {'miss':>5} {'tok/s':>6} {'need@1':>8} {'GB/h':>6}")
    for d, l in CASES:
        cache, mem_bw = DEV[d]
        mbps, rtt = LINKS[l]
        c = min(1.0, cache / bank)
        row = f"{d:<26}{l:<26}{c:>6.0%} |"
        for per_block, miss in ((True, 1 - c), (False, 1 - hit_tokenid(c))):
            t, mb, lat = token_time(miss, mbps, rtt, per_block)
            run = (SHARED + BLK * K * W_EXP) * BPW / 1e9 / mem_bw   # one read of the active weights
            tps = 1 / (t + run)
            need = mb * 8 / (1 - lat) if lat < 1 else float("inf")
            gbh = mb * 3600 / 1000
            row += f" {miss:>5.0%} {min(tps, 999):>6.1f} {need:>6.0f}Mb {gbh:>6.0f} |"
        print(row)

print("\nper-device local run time per token (read 0.2B active weights once, 4-bit = "
      f"{(SHARED + BLK*K*W_EXP)*BPW/1e6:.0f} MB):")
for d, (cache, bw) in DEV.items():
    print(f"  {d:<26} {((SHARED + BLK*K*W_EXP)*BPW/1e9/bw)*1000:5.2f} ms  (bank 10B fits in RAM: {cache >= 5.03})")
print(f"\nwarm-up when the whole 10B bank fits (no disk => every session): 5.03 GB at "
      + ", ".join(f"{l} {5.03e3*8/LINKS[l][0]:.0f} s" for l in ("5G global median", "Fiber 1G wired", "Fiber 10G wired")))
