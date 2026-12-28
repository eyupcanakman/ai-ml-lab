"""
Build compact training data using hex encoding.

Each pixel value (0-15) becomes a single hex character (0-9, a-f).
The tokenizer covers about 1.2 of these characters per token, so one pixel
(3 characters) takes about 2.5 tokens.

Before: "<row>14 12 8 0 3 15 7 2</row>"
After:  "ec803f72"
"""


import json
import random
import numpy as np
from PIL import Image
from pathlib import Path

CIFAR_DIR = Path("cifar10_images")
OUTPUT_DIR = Path("mlx_data")
QUANTIZE_LEVELS = 16
IMG_SIZE = 32
CHANNELS = 3
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

HEX_CHARS = "0123456789abcdef"  # 0-15 → one char each


def image_to_hex(img_path):
    """Load image, quantize, convert to hex string."""
    img = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
    quantized = np.round(img / 255.0 * (QUANTIZE_LEVELS - 1)).astype(int)

    # Flatten row by row, RGB interleaved
    # 32 rows, each row = 32 pixels × 3 channels = 96 hex chars
    rows = []
    for y in range(IMG_SIZE):
        row_hex = ""
        for x in range(IMG_SIZE):
            for c in range(CHANNELS):
                row_hex += HEX_CHARS[quantized[y, x, c]]
        rows.append(row_hex)

    # Join rows with newline for readability (each row = 96 chars)
    return "\n".join(rows)


def hex_to_image(hex_string):
    """Reverse: hex string → numpy image array."""
    pixels = []
    for char in hex_string:
        if char in HEX_CHARS:
            pixels.append(int(char, 16))

    arr = np.array(pixels, dtype=np.float32)
    arr = arr / (QUANTIZE_LEVELS - 1) * 255.0
    return arr.reshape(IMG_SIZE, IMG_SIZE, CHANNELS).astype(np.uint8)


# ============================
# Show token count improvement
# ============================
print("=" * 60)
print("TOKENIZER COMPARISON")
print("=" * 60)

from mlx_lm import load
_, tokenizer = load("Qwen/Qwen2.5-0.5B-Instruct")

sample_path = next((CIFAR_DIR / "train" / "cat").glob("*.png"))
hex_data = image_to_hex(sample_path)

# Old format
old_img = np.array(Image.open(sample_path).convert("RGB"), dtype=np.float32)
old_q = np.round(old_img / 255.0 * 15).astype(int)
old_rows = []
for y in range(32):
    row_str = " ".join(str(v) for v in old_q[y].flatten())
    old_rows.append(f"<row>{row_str}</row>")
old_format = "\n".join(old_rows)

old_msg = [
    {"role": "user", "content": "Generate a 32x32 RGB image of: cat"},
    {"role": "assistant", "content": f"<image>\n{old_format}\n</image>"}
]
old_text = tokenizer.apply_chat_template(old_msg, tokenize=False)
old_tokens = tokenizer.encode(old_text)

# New format
new_msg = [
    {"role": "user", "content": "Generate a 32x32 RGB image of: cat"},
    {"role": "assistant", "content": f"<img>\n{hex_data}\n</img>"}
]
new_text = tokenizer.apply_chat_template(new_msg, tokenize=False)
new_tokens = tokenizer.encode(new_text)

print(f"\n  Old format (decimal + row tags): {len(old_tokens)} tokens")
print(f"  New format (hex, no tags):       {len(new_tokens)} tokens")
print(f"  Reduction:                       {len(old_tokens) - len(new_tokens)} fewer ({100*(1-len(new_tokens)/len(old_tokens)):.0f}%)")
print(f"  Fits in 4096 context?            {'YES' if len(new_tokens) <= 4096 else 'NO'}")

# Show sample
print(f"\n  Sample hex row (first row of a cat image):")
print(f"  {hex_data.split(chr(10))[0]}")
print(f"  ↑ 96 chars = 32 pixels × 3 channels (RGB)")

# Verify round-trip
reconstructed = hex_to_image(hex_data)
original = np.array(Image.open(sample_path).convert("RGB"))
max_err = np.abs(reconstructed.astype(int) - original.astype(int)).max()
print(f"\n  Round-trip max error: {max_err}/255 (same as before, quantization only)")

# ============================
# Build full dataset
# ============================
print(f"\n{'=' * 60}")
print("BUILDING TRAINING DATA")
print("=" * 60)

def process_split(split, max_per_class):
    data = []
    for cls in CLASSES:
        cls_dir = CIFAR_DIR / split / cls
        paths = sorted(cls_dir.glob("*.png"))[:max_per_class]
        for p in paths:
            hex_str = image_to_hex(p)
            data.append({
                "messages": [
                    {"role": "user", "content": f"Generate a 32x32 RGB image of: {cls}"},
                    {"role": "assistant", "content": f"<img>\n{hex_str}\n</img>"}
                ]
            })
    random.seed(42)
    random.shuffle(data)
    return data

print("\nProcessing train (5000 per class = 50000 total)...")
train_data = process_split("train", 5000)

print("Processing test (100 per class = 1000 total)...")
test_data = process_split("test", 100)
valid_data = test_data[:500]
test_data = test_data[500:]

# Save
OUTPUT_DIR.mkdir(exist_ok=True)
for name, data in [("train.jsonl", train_data), ("valid.jsonl", valid_data), ("test.jsonl", test_data)]:
    path = OUTPUT_DIR / name
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    size_mb = path.stat().st_size / 1024 / 1024
    print(f"  {name}: {len(data)} examples ({size_mb:.1f} MB)")

# Verify token lengths
print(f"\nVerifying token lengths...")
max_len = 0
for item in train_data[:100]:
    text = tokenizer.apply_chat_template(item["messages"], tokenize=False)
    tokens = tokenizer.encode(text)
    max_len = max(max_len, len(tokens))
print(f"  Max token length (sample of 100): {max_len}")
print(f"  Fits in 4096? {'YES' if max_len <= 4096 else 'NO — need to increase max-seq-length'}")

print(f"\n{'=' * 60}")
print("DONE — Ready to train!")
print("=" * 60)
