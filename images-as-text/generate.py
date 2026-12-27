"""
Generate a 32x32 RGB image from the LoRA fine-tuned Qwen2.5-0.5B.

Flow:
  1. Load base model + trained LoRA adapter (./adapters)
  2. Prompt: "Generate a 32x32 RGB image of: <class>"
  3. Model emits hex token stream inside <img> ... </img>
  4. Decode hex (0-15 per channel) back to pixels, scale 0-15 -> 0-255
  5. Save as PNG (upscaled so 32x32 is actually visible)

Examples:
  python generate.py cat
  python generate.py truck --temp 0.9 --out truck.png
  python generate.py --all                  # one image per class -> grid
  python generate.py cat --seed 42          # reproducible
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

# ============================
# CONFIG (must match build_training_data_hex.py)
# ============================
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = Path("./adapters")
HEX_CHARS = "0123456789abcdef"   # 0-15 -> one char each
QUANTIZE_LEVELS = 16
IMG_SIZE = 32
CHANNELS = 3
PIXELS = IMG_SIZE * IMG_SIZE * CHANNELS   # 3072 hex chars per image
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# Enough room for 3072 hex chars + newlines + tags, then the model stops on EOS.
DEFAULT_MAX_TOKENS = 3600


# ============================
# Decode model output -> image
# ============================
def hex_to_image(text):
    """
    Robustly turn the model's text into a (32,32,3) uint8 image.

    The model is supposed to emit exactly 3072 hex chars. Early in training it
    won't, so we keep only valid hex chars, then pad (mid-gray) or truncate to
    the exact length instead of crashing.

    Returns (image_array, n_valid_hex, was_padded).
    """
    cleaned = "".join(c for c in text.lower() if c in HEX_CHARS)
    n_valid = len(cleaned)

    was_padded = n_valid < PIXELS
    if was_padded:
        cleaned = cleaned + "8" * (PIXELS - n_valid)   # '8' ~ mid-gray
    else:
        cleaned = cleaned[:PIXELS]

    pixels = np.array([int(c, 16) for c in cleaned], dtype=np.float32)
    arr = pixels / (QUANTIZE_LEVELS - 1) * 255.0
    arr = arr.reshape(IMG_SIZE, IMG_SIZE, CHANNELS).astype(np.uint8)
    return arr, n_valid, was_padded


# ============================
# Run the model for one class
# ============================
def generate_one(model, tokenizer, sampler, class_name, max_tokens, verbose):
    messages = [{"role": "user",
                 "content": f"Generate a 32x32 RGB image of: {class_name}"}]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)

    # mlx_lm's generate accepts a token-id list or a string; sampler controls
    # temperature/top-p. Fall back if an older signature is installed.
    try:
        text = generate(model, tokenizer, prompt=prompt,
                        max_tokens=max_tokens, sampler=sampler, verbose=verbose)
    except TypeError:
        text = generate(model, tokenizer, prompt=prompt,
                        max_tokens=max_tokens, verbose=verbose)

    arr, n_valid, padded = hex_to_image(text)
    completeness = min(100, round(100 * n_valid / PIXELS))
    note = "padded" if padded else "OK"
    print(f"  [{class_name}] {n_valid}/{PIXELS} hex chars ({completeness}%, {note})")
    return arr


def upscale(arr, size):
    return Image.fromarray(arr).resize((size, size), Image.NEAREST)


# ============================
# Main
# ============================
def main():
    ap = argparse.ArgumentParser(description="Generate images from the fine-tuned model")
    ap.add_argument("class_name", nargs="?", help=f"one of: {', '.join(CLASSES)}")
    ap.add_argument("--all", action="store_true", help="generate one image per class as a grid")
    ap.add_argument("--temp", type=float, default=0.7, help="sampling temperature (0 = greedy)")
    ap.add_argument("--top-p", type=float, default=0.95, help="nucleus sampling top-p")
    ap.add_argument("--seed", type=int, default=-1, help="random seed (-1 = random)")
    ap.add_argument("--scale", type=int, default=256, help="output PNG size in px (upscaled)")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--out", type=str, default=None, help="output PNG path")
    args = ap.parse_args()

    if not args.all and args.class_name is None:
        ap.error("provide a class name or use --all")
    if args.class_name and args.class_name not in CLASSES:
        ap.error(f"unknown class '{args.class_name}'. choose from: {', '.join(CLASSES)}")

    adapter_file = ADAPTER_PATH / "adapters.safetensors"
    if not adapter_file.exists():
        print(f"WARNING: {adapter_file} not found.")
        print("  Training saves it at iter 100 (save_every). Either wait for the")
        print("  first checkpoint, or this will run on the BASE model (untrained).")
        print()

    if args.seed >= 0:
        mx.random.seed(args.seed)

    print(f"Loading {MODEL} + adapter ({ADAPTER_PATH}) ...")
    model, tokenizer = load(MODEL, adapter_path=str(ADAPTER_PATH))
    sampler = make_sampler(temp=args.temp, top_p=args.top_p)
    print(f"Sampling: temp={args.temp}, top_p={args.top_p}, "
          f"seed={'random' if args.seed < 0 else args.seed}\n")

    # ---- Single class ----
    if not args.all:
        cls = args.class_name
        print(f"Generating '{cls}' ...")
        arr = generate_one(model, tokenizer, sampler, cls,
                           args.max_tokens, verbose=True)
        out = args.out or f"generated_{cls}.png"
        upscale(arr, args.scale).save(out)
        print(f"\nSaved: {out}  ({args.scale}x{args.scale}, from 32x32)")
        return

    # ---- All classes -> labeled grid ----
    print("Generating all 10 classes ...\n")
    cell = args.scale // 2          # keep the grid a reasonable size
    cols, rows = 5, 2
    pad, label_h = 6, 16
    grid_w = cols * (cell + pad) + pad
    grid_h = rows * (cell + label_h + pad) + pad
    grid = Image.new("RGB", (grid_w, grid_h), (255, 255, 255))
    draw = ImageDraw.Draw(grid)

    for i, cls in enumerate(CLASSES):
        arr = generate_one(model, tokenizer, sampler, cls,
                           args.max_tokens, verbose=False)
        r, c = divmod(i, cols)
        x = pad + c * (cell + pad)
        y = pad + r * (cell + label_h + pad)
        draw.text((x, y), cls, fill=(0, 0, 0))
        grid.paste(upscale(arr, cell), (x, y + label_h))

    out = args.out or "generated_all.png"
    grid.save(out)
    print(f"\nSaved: {out}  (10-class grid)")


if __name__ == "__main__":
    main()
