"""
Pipeline: CIFAR-10 PNGs → LLM training data (token sequences)

Steps:
  1. Load each 32x32 RGB image
  2. Quantize pixel values from 0-255 → 0-15 (16 levels)
  3. Flatten to token sequence with row markers
  4. Format as chat/completion training pairs
  5. Save as JSONL ready for fine-tuning
"""

import json
import numpy as np
from PIL import Image
from pathlib import Path
from collections import Counter

# ============================
# CONFIG
# ============================
CIFAR_DIR = Path("cifar10_images")
OUTPUT_DIR = Path("training_data")
OUTPUT_DIR.mkdir(exist_ok=True)

QUANTIZE_LEVELS = 16  # 0-15
IMG_SIZE = 32
CHANNELS = 3  # RGB

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


# ============================
# STEP 1 & 2: Load + Quantize
# ============================
def load_and_quantize(img_path, levels=QUANTIZE_LEVELS):
    """Load a PNG image and quantize pixel values to fewer levels."""
    img = Image.open(img_path).convert("RGB")
    arr = np.array(img, dtype=np.float32)  # (32, 32, 3), values 0-255
    quantized = np.round(arr / 255.0 * (levels - 1)).astype(int)  # → 0-15
    return quantized


# ============================
# STEP 3: Flatten to tokens
# ============================
def image_to_token_string(quantized_img):
    """
    Convert (32, 32, 3) quantized array to a token string.

    Format: row-by-row, RGB interleaved, with <row> markers.

    Example for a 4x4 image:
    <row>R G B R G B R G B R G B</row>
    <row>R G B R G B R G B R G B</row>
    <row>R G B R G B R G B R G B</row>
    <row>R G B R G B R G B R G B</row>

    For 32x32 RGB: 32 rows × 96 values per row = 3072 total values
    """
    rows = []
    for y in range(quantized_img.shape[0]):
        # Each row: 32 pixels × 3 channels = 96 values
        row_values = quantized_img[y].flatten()  # (32, 3) → (96,)
        row_str = " ".join(str(v) for v in row_values)
        rows.append(f"<row>{row_str}</row>")
    return "\n".join(rows)


def token_string_to_image(token_string, levels=QUANTIZE_LEVELS):
    """Reverse: convert token string back to (32, 32, 3) uint8 array."""
    rows = []
    for line in token_string.strip().split("\n"):
        # Strip <row> tags
        line = line.replace("<row>", "").replace("</row>", "").strip()
        values = [int(v) for v in line.split()]
        rows.append(values)
    arr = np.array(rows, dtype=np.float32).reshape(IMG_SIZE, IMG_SIZE, CHANNELS)
    # Scale back to 0-255
    arr = (arr / (levels - 1) * 255.0).astype(np.uint8)
    return arr


# ============================
# STEP 4: Format as training pairs
# ============================
def make_chat_example(class_name, token_string):
    """Chat format for instruct models."""
    return {
        "messages": [
            {"role": "user", "content": f"Generate a 32x32 RGB image of: {class_name}"},
            {"role": "assistant", "content": f"<image>\n{token_string}\n</image>"}
        ]
    }


def make_completion_example(class_name, token_string):
    """Completion format for base models."""
    return {
        "prompt": f"Generate image of {class_name}:\n<image>\n",
        "completion": f"{token_string}\n</image>"
    }


# ============================
# MAIN: Process all images
# ============================
def process_split(split):
    """Process train or test split."""
    split_dir = CIFAR_DIR / split
    chat_data = []
    completion_data = []
    class_counts = Counter()

    # Get all image paths sorted
    all_images = []
    for cls in CLASSES:
        cls_dir = split_dir / cls
        if not cls_dir.exists():
            print(f"  WARNING: {cls_dir} not found, skipping")
            continue
        for img_path in sorted(cls_dir.glob("*.png")):
            all_images.append((cls, img_path))

    print(f"\n  Processing {len(all_images)} images...")

    for i, (cls, img_path) in enumerate(all_images):
        # Step 1-2: Load + quantize
        quantized = load_and_quantize(img_path)

        # Step 3: Flatten to tokens
        token_string = image_to_token_string(quantized)

        # Step 4: Format
        chat_data.append(make_chat_example(cls, token_string))
        completion_data.append(make_completion_example(cls, token_string))
        class_counts[cls] += 1

        if (i + 1) % 10000 == 0:
            print(f"    {i + 1}/{len(all_images)} done")

    return chat_data, completion_data, class_counts


# ============================
# RUN
# ============================
print("=" * 60)
print("BUILDING LLM TRAINING DATA FROM CIFAR-10")
print("=" * 60)

# Show what one example looks like
print("\n--- EXAMPLE: What one training sample looks like ---\n")

sample_path = next((CIFAR_DIR / "train" / "cat").glob("*.png"))
sample_q = load_and_quantize(sample_path)
sample_tokens = image_to_token_string(sample_q)

print(f"Image: {sample_path.name} (32x32 RGB)")
print(f"Quantized shape: {sample_q.shape}")
print(f"Value range: {sample_q.min()} - {sample_q.max()}")
print(f"\nToken string (first 3 rows of 32):")
for line in sample_tokens.split("\n")[:3]:
    print(f"  {line[:80]}...")
print(f"  ... ({32 - 3} more rows)")

total_tokens = sum(len(line.replace("<row>", "").replace("</row>", "").split())
                   for line in sample_tokens.split("\n"))
print(f"\nTotal pixel values per image: {total_tokens}")
print(f"Total tokens (approx): ~{len(sample_tokens.split())} text tokens")

# Verify round-trip
reconstructed = token_string_to_image(sample_tokens)
original = np.array(Image.open(sample_path).convert("RGB"))
# Quantization loses some info, so we compare against quantized version
max_error = np.abs(reconstructed.astype(int) - original.astype(int)).max()
print(f"Max reconstruction error: {max_error} (out of 255, due to quantization)")

# Save the reconstruction comparison
sample_orig = Image.fromarray(original).resize((128, 128), Image.NEAREST)
sample_recon = Image.fromarray(reconstructed).resize((128, 128), Image.NEAREST)
comparison = Image.new("RGB", (280, 150), (255, 255, 255))
comparison.paste(sample_orig, (10, 10))
comparison.paste(sample_recon, (150, 10))
comparison.save("reconstruction_test.png")
print(f"Saved: reconstruction_test.png (original vs reconstructed from tokens)")

# Process train and test
print(f"\n{'=' * 60}")
print("Processing TRAIN split...")
train_chat, train_completion, train_counts = process_split("train")

print(f"\nProcessing TEST split...")
test_chat, test_completion, test_counts = process_split("test")

# ============================
# STEP 5: Save as JSONL
# ============================
print(f"\n{'=' * 60}")
print("SAVING TRAINING FILES")
print("=" * 60)

for name, data in [
    ("train_chat.jsonl", train_chat),
    ("train_completion.jsonl", train_completion),
    ("test_chat.jsonl", test_chat),
    ("test_completion.jsonl", test_completion),
]:
    path = OUTPUT_DIR / name
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    size_mb = path.stat().st_size / 1024 / 1024
    print(f"  {name}: {len(data)} examples ({size_mb:.1f} MB)")

# ============================
# FINAL STATS
# ============================
print(f"\n{'=' * 60}")
print("PIPELINE COMPLETE")
print("=" * 60)
print(f"  Image size:        32x32 RGB")
print(f"  Quantize levels:   {QUANTIZE_LEVELS} (values 0-{QUANTIZE_LEVELS - 1})")
print(f"  Pixels per image:  {IMG_SIZE * IMG_SIZE * CHANNELS} (32×32×3)")
print(f"  Token format:      Row-structured with <row> tags")
print(f"  Train examples:    {len(train_chat)}")
print(f"  Test examples:     {len(test_chat)}")
print(f"  Classes:           {', '.join(CLASSES)}")
print(f"  Output dir:        {OUTPUT_DIR.absolute()}/")
print(f"\n  Chat format file:       train_chat.jsonl")
print(f"  Completion format file: train_completion.jsonl")
print(f"\n  Next step: Fine-tune an LLM on these files!")
