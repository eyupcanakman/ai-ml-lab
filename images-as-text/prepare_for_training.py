"""
Prepare training data in MLX format and create a smaller subset for first experiment.
MLX expects: train.jsonl, valid.jsonl, test.jsonl in a data directory.
"""

import json
import random
from pathlib import Path

INPUT_DIR = Path("training_data")
OUTPUT_DIR = Path("mlx_data")
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================
# Load full dataset
# ============================
print("Loading full training data...")
train_data = []
with open(INPUT_DIR / "train_chat.jsonl") as f:
    for line in f:
        train_data.append(json.loads(line))

test_data = []
with open(INPUT_DIR / "test_chat.jsonl") as f:
    for line in f:
        test_data.append(json.loads(line))

print(f"  Full train: {len(train_data)}")
print(f"  Full test:  {len(test_data)}")

# ============================
# Create subset for first experiment
# ============================
# 5000 train (500 per class), 1000 test (100 per class)
TRAIN_PER_CLASS = 500
TEST_PER_CLASS = 100

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

random.seed(42)

# Group by class
train_by_class = {c: [] for c in CLASSES}
for item in train_data:
    cls = item["messages"][0]["content"].split(": ")[-1]
    train_by_class[cls].append(item)

test_by_class = {c: [] for c in CLASSES}
for item in test_data:
    cls = item["messages"][0]["content"].split(": ")[-1]
    test_by_class[cls].append(item)

# Sample subset
train_subset = []
for cls in CLASSES:
    sampled = random.sample(train_by_class[cls], TRAIN_PER_CLASS)
    train_subset.extend(sampled)

test_subset = []
for cls in CLASSES:
    sampled = random.sample(test_by_class[cls], TEST_PER_CLASS)
    test_subset.extend(sampled)

random.shuffle(train_subset)
random.shuffle(test_subset)

# Split test into valid + test
valid_subset = test_subset[:500]
test_subset_final = test_subset[500:]

print(f"\n  Subset train: {len(train_subset)}")
print(f"  Subset valid: {len(valid_subset)}")
print(f"  Subset test:  {len(test_subset_final)}")

# ============================
# Convert to MLX text format
# ============================
# MLX chat format expects {"messages": [...]} — we already have this!
# But we can also use a simpler text format that's more token-efficient

def to_mlx_chat(item):
    """Keep as chat format — MLX supports this directly."""
    return item

def to_mlx_text(item):
    """Convert to plain text format for completion-style training."""
    user_msg = item["messages"][0]["content"]
    assistant_msg = item["messages"][1]["content"]
    return {"text": f"<|user|>\n{user_msg}\n<|assistant|>\n{assistant_msg}<|end|>"}

# ============================
# Save MLX data files
# ============================
print("\nSaving MLX training files...")

for name, data in [
    ("train.jsonl", train_subset),
    ("valid.jsonl", valid_subset),
    ("test.jsonl", test_subset_final),
]:
    path = OUTPUT_DIR / name
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(to_mlx_chat(item)) + "\n")
    size_mb = path.stat().st_size / 1024 / 1024
    print(f"  {name}: {len(data)} examples ({size_mb:.1f} MB)")

# ============================
# Stats
# ============================
# Check token length of one example
sample = train_subset[0]
content = sample["messages"][1]["content"]
approx_tokens = len(content.split())
print(f"\n  Approx tokens per example: ~{approx_tokens}")
print(f"  Approx total train tokens: ~{approx_tokens * len(train_subset):,}")
print(f"\n  Files saved to: {OUTPUT_DIR.absolute()}/")
