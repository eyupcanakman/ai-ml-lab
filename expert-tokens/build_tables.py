"""Rebuild every results table in README.md and the write-up from the logs.

Each training log ends with a RESULTS line (JSON, one entry per model in the
stack). This script reads those lines and prints the seed means.

    python build_tables.py            # reads ./logs
"""
import glob
import json
import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "logs")


def results(path):
    rows = []
    with open(os.path.join(ROOT, path), errors="replace") as f:
        for line in f:
            if line.startswith("RESULTS "):
                rows += json.loads(line[8:])
    return rows


def pick(path, has=(), field="val_nats_per_byte"):
    rows = [r for r in results(path) if all(h in r["name"] for h in has)]
    vals = [r[field] for r in rows if r.get(field) is not None]
    return vals, rows


def line(label, path, has=(), field="val_nats_per_byte", extra=None):
    vals, rows = pick(path, has, field)
    mean = sum(vals) / len(vals) if vals else float("nan")
    seeds = ", ".join(f"{v:.4f}" for v in vals)
    more = ""
    if extra:
        more = "  " + ", ".join(f"{k} {[r.get(k) for r in rows]}" for k in extra)
    print(f"| {label} | {mean:.4f} | {seeds} | `{path}`{more}")


def at16(label, path, has=()):
    """Looped and chained runs: the mean over seeds of the score after 16 passes (the number the write-up quotes)."""
    vals = []
    for r in results(path):
        if all(h in r["name"] for h in has):
            d = r.get("val_at_passes") or {}
            v = d.get("16", d.get(16))
            if v is not None:
                vals.append(v)
    mean = sum(vals) / len(vals) if vals else float("nan")
    print(f"| {label}, after 16 passes | {mean:.4f} | {', '.join(f'{v:.4f}' for v in vals)} | `{path}`")


def per_pass(path, has=()):
    for r in results(path):
        if all(h in r["name"] for h in has):
            print(f"    {path}: {r.get('val_at_passes')}")


print("## 1. Bytes, TinyStories, about 270K weights, 4,000 steps, lr 0.005, raw weights, nats per byte")
line("whole bank switched off", "wave_C/te_off_s0.log", ("lr 0.005,", "margin 0.02"))
line("random expert every pass", "wave_C/te_random_s0.log", ("lr 0.005,",))
line("one reader, plain skip", "wave_C/te_r1k0_s0.log", ("lr 0.005, k 4, passes 3, margin 0.02, seed",))
line("two readers, gated skip", "wave_B/te_r2k3_s0.log", ("lr 0.005, k 4, passes 3, margin 0.02",), extra=("mean_passes", "experts_used"))
line("dense 5 layers, 268K weights (lr 0.005)", "dense/te_dense_270k.log", ("lr 0.005,",))
line("dense 5 layers, 268K weights (lr 0.01)", "dense/te_dense_270k.log", ("lr 0.01,",))

print("\n## 2. One epoch of TinyStories (230,511 steps), see logs/final/RESULTS.md (picked model on validation)")
line("dense, EMA", "final/te_final_dense.log", (), "val_ema0.999")
line("two readers, gated skip, 3 passes, EMA", "final/te_final_r2k3_p3.log", (), "val_ema0.999")
line("attention-expert bank of 32, 10 passes, EMA", "final/te_final_rb32k3_p10.log", (), "val_ema0.999")

print("\n## 3. After the core sees context, lr 0.01, EMA 0.999, 4,000 steps, nats per byte")
F = "val_ema0.999"
line("no experts at all", "wave3b/te_off_post.log", ("lr 0.01,",), F)
line("experts, best-of-k labels", "wave3b/te_r2k3_post_lr01.log", ("lr 0.01,",), F, extra=("mean_passes",))
line("labels, losses train only experts and router", "wave3e/te_r2k3_post_det.log", ("lr 0.01,",), F, extra=("mean_passes",))
line("softmax routing, fixed balance loss, 3 passes", "wave3f/te_soft_balfix.log", ("lr 0.01,",), F, extra=("mean_passes", "experts_used"))
line("same loop, expert outputs zeroed", "wave3g/te_soft_zero.log", ("lr 0.01,",), F)
line("one pass, top-3 experts", "wave3g/te_soft_top3_p1.log", ("lr 0.01,",), F)
line("labels with every fix", "wave3g/te_labels_fixall.log", ("lr 0.01,",), F)
line("dense 5 x 288, same multiply-adds as the loop", "wave3g/te_dense_eqmac.log", ("lr 0.01,",), F)
print("  16 large experts, top-2, one pass: see logs/wave3h/RESULTS.md (EMA 0.9999, equal to 0.999 at 4,000 steps)")

def ema_bits(path):
    """Bits per byte of the averaged (EMA) weights, one per model. The log stores
    them in nats per token, so scale by the raw model's bits-per-byte ratio."""
    return [r["val_ema0.999"] * r["val_bits_per_byte"] / r["val_nats_per_byte"]
            for r in results(f"wave4a/{path}.log")]


print("\n## 4. TinyStories tokens, tiny experts vs dense, same weights per token, bits per byte")
print("| experts per layer | with bank (best) | dense (best) | gap on best | with bank (mean) | dense (mean) | gap on means |")
for label, bank, dense in (("no bank", "pk_zero", None), ("64", "pk_E64", "pk_dense_h60"),
                           ("1,024", "pk_E1K", "pk_dense_h64"), ("4,096", "pk_E4K", "pk_dense_h69"),
                           ("16,384", "pk_E16K", "pk_dense_h80"), ("65,536", "pk_E65K", "pk_dense_h101"),
                           ("262,144", "pk_E262K", "pk_dense_h144"),
                           ("1,048,576, shorter search vectors", "pk_E1M_dk16", "pk_dense_h123")):
    b = ema_bits(bank)
    bm = sum(b) / len(b)
    if dense is None:
        print(f"| {label} | {min(b):.4f} | | | {bm:.4f} | | |")
        continue
    d = ema_bits(dense)
    dm = sum(d) / len(d)
    print(f"| {label} | {min(b):.4f} | {min(d):.4f} | {min(d) - min(b):.4f} | {bm:.4f} | {dm:.4f} | {dm - bm:.4f} |")

print("\n## 5. FineWeb-Edu, 16K BPE, context 1,024, bits per byte")
B = "val_bits_per_byte"
line("4.19M experts, one pass, 20B tokens", "wave6/g4r_pk4m.log", (), B)
line("dense MLP 224, 20B tokens", "wave6/g4r_dense224.log", (), B)
for t in ("dense60", "dense97", "dense191", "dense321", "single16"):
    line(f"{t}, 2B tokens", f"wave7/g4/{t}.log", (), B)
line("chained, pointers, full gradient, 2B tokens (32 passes)", "wave7/g4/chain_ptr.log", (), B)
at16("chained, pointers, full gradient, 2B tokens", "wave7/g4/chain_ptr.log")
per_pass("wave7/g4/chain_ptr.log")
line("looped dense 191, full gradient (32 passes)", "wave7/g4/loopdense191_lr015_full.log", (), B)
at16("looped dense 191, full gradient", "wave7/g4/loopdense191_lr015_full.log")
line("looped dense 191, 8-pass gradient window (32 passes)", "wave7/g4/loopdense191_lr015.log", (), B)
line("262K experts, no pointers, 12..32 passes, 1B tokens", "wave7/g4/design_512k.log", (), B)
at16("262K experts, no pointers, 1B tokens", "wave7/g4/design_512k.log")
line("4.19M experts, flat lr, 3B tokens", "wave7/g4/design4m.log", (), B)
at16("4.19M experts, flat lr, 3B tokens", "wave7/g4/design4m.log")
line("4.19M experts, after decay, 3.5B tokens", "wave7/g4/design4m_decay.log", (), B)
at16("4.19M experts, after decay, 3.5B tokens", "wave7/g4/design4m_decay.log")
line("4.19M experts, fixed Adam eps, 1,000 steps", "wave7/g4/design4m_eps.log", (), B)
line("4.19M experts, repaired, 7,200 steps (3.8B tokens)", "wave7/g4/design4m_rfix4.log", (), B)
at16("4.19M experts, repaired, 3.8B tokens", "wave7/g4/design4m_rfix4.log")
per_pass("wave7/g4/design4m_rfix4.log")

print("\n## 6. BLiMP (67,000 pairs)")
for f in sorted(glob.glob(os.path.join(ROOT, "wave7/g4/bench_*.json"))) + [os.path.join(ROOT, "wave6/evals_pk4m.json")]:
    d = json.load(open(f))
    if "blimp" in d and "accuracy" in d["blimp"]:
        print(f"| {os.path.relpath(f, ROOT)} | {d['blimp']['accuracy']:.4f} |")
with open(os.path.join(ROOT, "wave6/evals_dense224.log"), errors="replace") as f:
    for ln in f:
        if ln.startswith("BLIMP "):
            print(f"| wave6/evals_dense224.log | {float(ln.split()[1]):.4f} |")

print("\n## 7. Paloma, 20B-token runs, first 100 documents per source, bits per byte")
print("| source | one pass, 4.19M experts | dense MLP 224 | experts minus dense |")
with open(os.path.join(ROOT, "wave6/evals_pk4m.json")) as f:
    pk = json.load(f)["paloma"]
with open(os.path.join(ROOT, "wave6/evals_dense224_paloma.json")) as f:
    dn = json.load(f)["paloma"]
for name in pk:
    if "bits_per_byte" in pk[name] and "bits_per_byte" in dn.get(name, {}):
        a, b = pk[name]["bits_per_byte"], dn[name]["bits_per_byte"]
        print(f"| {name} | {a:.4f} | {b:.4f} | {a - b:+.4f} |")
