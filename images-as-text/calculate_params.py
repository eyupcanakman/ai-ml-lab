"""
Calculate: How many parameters do we actually need to learn CIFAR-10 image generation?
Analyze the dataset to understand the complexity of what we're asking the model to learn.

Warning. The LoRA sizes this script prints are hand-written and wrong (the
trainer reported 35.2M for rank 64 on all layers, not 3.6M). Its parameter
"minimum" and its recommendations are not sound either. Only the dataset
statistics are kept for reference.
"""


import numpy as np
from PIL import Image
from pathlib import Path
from collections import Counter

CIFAR_DIR = Path("cifar10_images/train")
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
QUANTIZE = 16
IMG_SIZE = 32
CHANNELS = 3
PIXELS = IMG_SIZE * IMG_SIZE * CHANNELS  # 3072

# ============================
# Load a sample of images per class
# ============================
print("Loading images for analysis...")
images_by_class = {}
for cls in CLASSES:
    imgs = []
    for p in sorted((CIFAR_DIR / cls).glob("*.png"))[:500]:  # 500 per class
        img = np.array(Image.open(p).convert("RGB"), dtype=np.float32)
        quantized = np.round(img / 255.0 * (QUANTIZE - 1)).astype(int)
        imgs.append(quantized.flatten())  # (3072,)
    images_by_class[cls] = np.array(imgs)
    print(f"  {cls}: {len(imgs)} images loaded")

# ============================
# LEVEL 1: Average color per class
# ============================
print(f"\n{'='*70}")
print("LEVEL 1: Average color per class")
print("="*70)
print("Question: What's the average R,G,B for each class?\n")

for cls in CLASSES:
    imgs = images_by_class[cls]
    # Reshape to (N, 32, 32, 3) to get per-channel means
    reshaped = imgs.reshape(-1, IMG_SIZE, IMG_SIZE, CHANNELS)
    mean_rgb = reshaped.mean(axis=(0, 1, 2))
    print(f"  {cls:12s}: R={mean_rgb[0]:5.2f}  G={mean_rgb[1]:5.2f}  B={mean_rgb[2]:5.2f}")

params_level1 = 10 * 3  # 10 classes × 3 channels
print(f"\n  Parameters needed: {params_level1}")
print(f"  What this gives: One flat color per class (useless)")

# ============================
# LEVEL 2: Average color per pixel position per class
# ============================
print(f"\n{'='*70}")
print("LEVEL 2: Average color at each pixel position, per class")
print("="*70)

params_level2 = 10 * PIXELS
print(f"  Parameters needed: {params_level2:,}")
print(f"  = 10 classes × {PIXELS} pixel values")
print(f"  What this gives: One 'average image' per class (blurry template)")

# Calculate and show variance to understand how much diversity exists
print(f"\n  Per-class pixel variance (how much images differ within a class):")
for cls in CLASSES:
    imgs = images_by_class[cls]
    variance = imgs.var(axis=0).mean()
    std = imgs.std(axis=0).mean()
    print(f"    {cls:12s}: variance={variance:6.2f}  std={std:5.2f}  (out of 0-15 range)")

# ============================
# LEVEL 3: Full distribution per pixel per class
# ============================
print(f"\n{'='*70}")
print("LEVEL 3: Full probability distribution at each pixel, per class")
print("="*70)

params_level3 = 10 * PIXELS * (QUANTIZE - 1)  # 16 values but only 15 free (sum to 1)
print(f"  Parameters needed: {params_level3:,}")
print(f"  = 10 classes × {PIXELS} positions × {QUANTIZE-1} free probabilities")
print(f"  What this gives: Can sample any pixel independently with correct distribution")
print(f"  Problem: No spatial correlation — pixels are independent, images look like noise")

# ============================
# LEVEL 4: Pixel correlations (neighboring pixels)
# ============================
print(f"\n{'='*70}")
print("LEVEL 4: Correlations between neighboring pixels")
print("="*70)

# Calculate average correlation between adjacent pixels
print(f"\n  Average correlation between adjacent pixels (per class):")
for cls in CLASSES:
    imgs = images_by_class[cls].reshape(-1, IMG_SIZE, IMG_SIZE, CHANNELS)
    # Horizontal correlation
    h_corr = np.corrcoef(imgs[:, :, :-1, :].flatten(), imgs[:, :, 1:, :].flatten())[0, 1]
    # Vertical correlation
    v_corr = np.corrcoef(imgs[:, :-1, :, :].flatten(), imgs[:, 1:, :, :].flatten())[0, 1]
    print(f"    {cls:12s}: horizontal={h_corr:.3f}  vertical={v_corr:.3f}")

# For pairwise correlations between all pixel positions
params_level4_pairwise = 10 * PIXELS * PIXELS
print(f"\n  Full pairwise correlation matrix:")
print(f"  Parameters needed: {params_level4_pairwise:,}")
print(f"  = 10 classes × {PIXELS}² = way too many")
print(f"  But: most correlations are local (nearby pixels), not global")

# Practical estimate: local correlations within 3x3 neighborhood
neighbors = 8  # each pixel has ~8 neighbors
params_level4_local = 10 * PIXELS * neighbors * CHANNELS
print(f"\n  Local correlations only (3×3 neighborhood):")
print(f"  Parameters needed: ~{params_level4_local:,}")

# ============================
# LEVEL 5: What we actually need (information theory)
# ============================
print(f"\n{'='*70}")
print("LEVEL 5: Information-theoretic analysis")
print("="*70)

# Entropy of pixel values per class
print(f"\n  Entropy of pixel values (bits per pixel, per class):")
print(f"  (Maximum possible: {np.log2(QUANTIZE):.2f} bits = completely random)")
total_entropy_per_class = {}
for cls in CLASSES:
    imgs = images_by_class[cls].flatten()
    counts = np.bincount(imgs, minlength=QUANTIZE)
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    entropy = -np.sum(probs * np.log2(probs))
    total_entropy_per_class[cls] = entropy
    print(f"    {cls:12s}: {entropy:.3f} bits/pixel")

avg_entropy = np.mean(list(total_entropy_per_class.values()))
total_bits = avg_entropy * PIXELS * 10  # bits for all classes
print(f"\n  Average entropy: {avg_entropy:.3f} bits/pixel")
print(f"  Total information content: {total_bits:,.0f} bits = {total_bits/8:,.0f} bytes")
print(f"  Minimum parameters (1 param ≈ 4-8 bits): {int(total_bits/6):,} - {int(total_bits/4):,}")

# ============================
# SUMMARY
# ============================
print(f"\n{'='*70}")
print("SUMMARY: Parameter Requirements")
print("="*70)
print(f"""
  Level 1 — Flat color per class:              {params_level1:>12,} params
  Level 2 — Average image per class:           {params_level2:>12,} params
  Level 3 — Per-pixel distributions:           {params_level3:>12,} params
  Level 4 — Local spatial correlations:       ~{params_level4_local:>12,} params
  Level 5 — Information-theoretic minimum:    ~{int(total_bits/5):>12,} params

  ────────────────────────────────────────────────────────────────

  LoRA rank 8, 8 layers:                        {458752:>12,} params
  LoRA rank 64, all 24 layers:                ~{3600000:>12,} params
  Half model fine-tune (layers 13-24):       ~{250000000:>12,} params
  Full fine-tune:                            ~{500000000:>12,} params

  ────────────────────────────────────────────────────────────────

  CONCLUSION:
  - Level 2 (blurry templates): LoRA rank 8 might handle this ({458752:,} > {params_level2:,})
  - Level 3 (correct distributions): LoRA rank 8 is borderline ({458752:,} vs {params_level3:,})
  - Level 4 (spatial coherence): Needs much more — half fine-tune territory

  RECOMMENDATION based on math:
  - LoRA rank 8:    Will likely produce class-colored blobs
  - LoRA rank 64:   Might produce recognizable but noisy images
  - Half fine-tune: Best shot at spatially coherent images
""")
