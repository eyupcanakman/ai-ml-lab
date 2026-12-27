"""Dense comparison for the browser model (2026-10-21):
small dense models rounded to our 4-bit format, through the same lm-eval
settings as qwen_ws.py (max_length 2048, the Stage A few-shot counts), so
their scores compare like for like with our per-conversation model at the
same download.

Rounding: every 2-D weight whose rows split into groups of 128 (linear
layers, the embedding = tied output head) to 4-bit symmetric
round-to-nearest with one 2-byte scale per 128 weights
(qwen_pieces.fake_quant, the format our download sizes assume); norms,
biases and conv kernels stay 16-bit. Download MB = 4-bit weights + scales
+ 16-bit rest.

First full MMLU unrounded (bf16), to check the harness against the
published number, then the whole suite rounded.

    python dense_suite.py --model qwen3_1p7b --out dense_qwen3_1p7b_s0.pt
    python dense_suite.py --tiny --model qwen3_1p7b      (CPU check)
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gptq as gq                 # noqa: E402
import qwen_stage_a as qa         # noqa: E402
import rounding as rd             # noqa: E402

MODELS = {"qwen3_1p7b": "Qwen/Qwen3-1.7B-Base",
          "qwen35_2b": "Qwen/Qwen3.5-2B-Base"}
# (label, lm_eval task, few-shot examples, limit): qwen_ws.TASK_SPEC
SUITE = [("mmlu", "mmlu", 5, None), ("mmlu0", "mmlu", 0, 100),
         ("arc_challenge", "arc_challenge", 25, None),
         ("hellaswag", "hellaswag", 10, 2000),
         ("winogrande", "winogrande", 5, None),
         ("gsm8k", "gsm8k", 5, 400)]
GROUP = 128
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def load(repo, tiny, dev):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import snapshot_download
    if tiny:
        path = snapshot_download(repo, allow_patterns=[
            "*.json", "*.txt", "*.model", "merges*"])
        cfg = AutoConfig.from_pretrained(path)
        cfg = getattr(cfg, "text_config", cfg)
        small = dict(hidden_size=128, num_hidden_layers=4,
                     num_attention_heads=4, num_key_value_heads=2,
                     head_dim=32, intermediate_size=256)
        if getattr(cfg, "layer_types", None) and hasattr(
                cfg, "linear_num_key_heads"):
            small.update(layer_types=["linear_attention"] * 3
                         + ["full_attention"], linear_num_key_heads=2,
                         linear_num_value_heads=4, linear_key_head_dim=32,
                         linear_value_head_dim=32)
        cfg.update(small)
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    else:
        path = snapshot_download(repo, ignore_patterns=[
            "*.md", ".gitattributes"])
        model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.bfloat16, device_map=dev)
    tok = AutoTokenizer.from_pretrained(path)
    log(f"loaded {repo} as {type(model).__name__}")
    return model.eval(), tok


def download_mb(model, method="rtn"):
    """-> (MB at that format, 4-bit weights, 16-bit weights). Tied tensors
    count once (named_parameters skips repeats)."""
    nq = n16 = 0
    for _, p in model.named_parameters():
        if p.dim() == 2 and p.shape[-1] % GROUP == 0:
            nq += p.numel()
        else:
            n16 += p.numel()
    mb = (nq * 0.5 + nq / GROUP * (2 + rd.EXTRA_BYTES[method])
          + n16 * 2) / 1e6
    return mb, nq, n16


def round_4bit(model, method="rtn"):
    """Round in place with rounding.quant(method); -> download_mb."""
    for _, p in model.named_parameters():
        if p.dim() == 2 and p.shape[-1] % GROUP == 0:
            rd.quant_(p, method, 4, GROUP)
    return download_mb(model, method)


def calib_rows(tok, tiny, dev):
    """GPTQ calibration: 128 rows of 2,048 tokens from the training mix
    (FineWeb-Edu 70 / FineMath 15 / code 10 / Wikipedia 5, data seed 5000:
    no run read these files first)."""
    import qwen_pieces as qp
    B, T, n = (2, 64, 2) if tiny else (8, 2048, 16)
    mix = qp.Mix(tok, 5000, B, T, tiny)
    return [mix.next(dev)[0] for _ in range(n)]


def snapshot(model):
    """CPU copy of every weight round_4bit changes, to undo it."""
    return {n: p.detach().to("cpu", copy=True)
            for n, p in model.named_parameters()
            if p.dim() == 2 and p.shape[-1] % GROUP == 0}


def restore(model, snap):
    import torch
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in snap:
                p.copy_(snap[n].to(p.device))


def run(model, tok, tasks, batch, tiny):
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=batch,
              max_length=2048, device="cpu" if tiny else "cuda")
    out = {}
    for label, task, shots, limit in tasks:
        if tiny:
            limit = 2
        t = time.time()
        try:
            r = simple_evaluate(model=lm, tasks=[task], num_fewshot=shots,
                                limit=limit, bootstrap_iters=1000,
                                log_samples=False, random_seed=0,
                                numpy_random_seed=0, torch_random_seed=0,
                                fewshot_random_seed=0)
            res = {k: v for k, v in r["results"][task].items()
                   if isinstance(v, (int, float))}
        except Exception as ex:                       # report, go on
            res = {"error": f"{type(ex).__name__}: {str(ex)[:300]}"}
        res["seconds"] = round(time.time() - t, 1)
        out[label] = res
        log(f"  {label:<14} {qa.summary(task, res)}  "
            f"({res['seconds']:.0f} s)")
    return out


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", default=None)
    # 2026-10-21: full MMLU for each rounding method
    # instead of the suite (rtn = the suite's rounding)
    ap.add_argument("--roundings", default=None,
                    help="comma list of rounding.py methods, gptq, gptq_clip: MMLU each")
    a = ap.parse_args()
    if not a.tiny:
        qa.ensure_packages()
    dev = "cpu" if a.tiny else "cuda"
    repo = MODELS[a.model]
    model, tok = load(repo, a.tiny, dev)
    res = {"model": repo}
    if a.roundings:
        snap = snapshot(model)
        res["roundings"] = {}
        rows = None
        for m in a.roundings.split(","):
            if m.startswith("gptq"):
                # gptq = GPTQ with plain scales, gptq_clip = clip scales
                base = m.split("_", 1)[1] if "_" in m else "rtn"
                if rows is None:
                    rows = calib_rows(tok, a.tiny, dev)
                t = time.time()
                st = gq.gptq_model(model, rows, base, log=log)
                mb = download_mb(model, base)[0]
                log(f"rounding {m}: {mb:.1f} MB download; output error "
                    f"{st['gptq_vs_plain']:.3f} of plain {base} "
                    f"({time.time() - t:.0f} s)")
            else:
                st = None
                mb, nq, n16 = round_4bit(model, m)
                log(f"rounding {m}: {mb:.1f} MB download")
            r = run(model, tok, SUITE[:1], a.batch, a.tiny)
            r["download_MB"] = mb
            if st is not None:
                r["gptq"] = st
            res["roundings"][m] = r
            restore(model, snap)
    else:
        log("bf16 (unrounded): full MMLU, to check the harness against "
            "the published number")
        res["bf16"] = run(model, tok, SUITE[:1], a.batch, a.tiny)
        mb, nq, n16 = round_4bit(model)
        res["download_MB"], res["n_4bit"], res["n_16bit"] = mb, nq, n16
        log(f"rounded to 4 bits: {nq / 1e9:.3f}B weights 4-bit, "
            f"{n16 / 1e6:.2f}M 16-bit -> {mb:.1f} MB download")
        res["int4"] = run(model, tok, SUITE, a.batch, a.tiny)
    out = a.out or f"dense_{a.model}_s0.pt"
    torch.save(res, out)
    log(f"-> {out}")
    print("\ndone: dense suite", flush=True)


if __name__ == "__main__":
    main()
