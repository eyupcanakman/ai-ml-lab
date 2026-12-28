"""
Fine-tune Qwen2.5-0.5B to generate images using MLX LoRA.

This script:
  1. Loads Qwen2.5-0.5B-Instruct (already downloaded)
  2. Applies LoRA rank 16 adapters to all 24 layers
  3. Trains on CIFAR-10 token sequences
  4. Saves the fine-tuned adapter
"""

import subprocess
import sys
from pathlib import Path

# Auto-resume: if a trained adapter already exists, continue training from it.
# Training runs in short chunks. Each run resumes from the last adapter
# instead of starting over.
ADAPTER_FILE = Path("./adapters/adapters.safetensors")
RESUMING = ADAPTER_FILE.exists()

# MLX LoRA training command
#
# --model:             The base model (already cached)
# --data:              Directory with train.jsonl, valid.jsonl, test.jsonl
# --train:             Enable training mode
# --config:            YAML file with LoRA rank/alpha/keys + LR schedule
# --batch-size 5:      5 images/step. Measured: batch 4 = 18 GB, batch 8 = 34 GB,
#                      so batch 5 ~ 22 GB — under the 25 GB budget, steadier grads.
# --num-layers -1:     Apply LoRA to ALL 24 layers
# --learning-rate:     2e-4 peak (LR schedule in lora_config.yaml controls it)
# --iters 300:         one chunk = one cosine cycle (warmup -> 2e-4 ->
#                      decay to floor). Run repeatedly to keep training; each
#                      resume is a "warm restart" that anneals the LR again.
# --val-batches 25:    25 batches (~100 examples) for the validation loss check
# --steps-per-eval:    Check validation loss every 100 steps
# --steps-per-report:  Print training loss every 20 steps
# --save-every 50:     Checkpoint often so a mid-run Ctrl+C keeps recent weights
# --max-seq-length:    Must be > 3072 tokens per image + prompt overhead
# --grad-checkpoint:   REQUIRED here — storing all 24 layers' attention
#                      activations is O(seq^2) and blows past 64 GB otherwise.
# --adapter-path:      Where to save the trained LoRA weights

cmd = [
    sys.executable, "-m", "mlx_lm", "lora",
    "--model", "Qwen/Qwen2.5-0.5B-Instruct",
    "--data", "./mlx_data",
    "--config", "./lora_config.yaml",
    "--train",
    "--batch-size", "5",
    "--num-layers", "-1",
    "--learning-rate", "2e-4",
    "--iters", "300",
    "--val-batches", "25",
    "--steps-per-eval", "100",
    "--steps-per-report", "20",
    "--save-every", "50",
    "--max-seq-length", "4096",
    "--grad-checkpoint",
    "--adapter-path", "./adapters",
]

# Continue from the existing adapter if there is one.
if RESUMING:
    cmd += ["--resume-adapter-file", str(ADAPTER_FILE)]

print("=" * 60)
print("FINE-TUNING CONFIG")
print("=" * 60)
print(f"\n  Model:          Qwen2.5-0.5B-Instruct")
print(f"  Data:           ./mlx_data/ (50000 train, 500 valid, 500 test)")
print(f"  LoRA rank:      16")
print(f"  LoRA alpha:     32 (scale 2.0)")
print(f"  LoRA layers:    ALL 24 layers")
print(f"  LoRA targets:   Q,K,V,O attention + gate,up,down MLP")
print(f"  Batch size:     5")
print(f"  Learning rate:  2e-4 peak (warmup 30 + cosine decay)")
print(f"  Iterations:     300  (one chunk, Ctrl+C ok)")
print(f"  Max seq length: 4096 tokens")
print(f"  Grad checkpoint: ON (required for 3.1K-token sequences)")
print(f"  Adapter output: ./adapters/ (saves every 50 iters)")
print(f"  Trainable params: ~8.8M (1.8% of 494M)")
print(f"  Resume:         {'YES - continuing from adapters.safetensors' if RESUMING else 'NO - fresh start'}")
print(f"\n  Command:\n  {' '.join(cmd)}")
print(f"\n{'=' * 60}\n")

subprocess.run(cmd)
