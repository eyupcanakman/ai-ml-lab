"""Stage A of the Qwen3.5-35B-A3B compression plan (2026-10-17). Measurement only, no training
of weights that are kept.

The plan (fine-tuning later, stages B/C): fewer attention heads, top-2
instead of top-8 routed experts, maybe lighter expert precision. Stage A
measures, on the base model as released and with each change applied
WITHOUT training:

  variants   base        the model as released (top-8)
             top4, top2  routed experts per token (router weights of the
                         chosen experts rescaled to sum to 1, as the model
                         already does for its 8)
             attn75, attn50
                         keep 75% / 50% of each layer's attention heads,
                         the ones with the largest output contribution on
                         calibration text (see below); the rest removed
             attn50top2  both
             int8, int4  routed expert weights rounded to 8 / 4 bits,
                         symmetric, one scale per 128 input weights, then
                         used as bf16 (round-to-nearest)
  per variant lm-evaluation-harness 0.4.13: MMLU 5-shot, ARC-Challenge
             25-shot, HellaSwag 10-shot (first 2,000), WinoGrande 5-shot,
             GSM8K 5-shot (first 400), WikiText bits per byte
  --bench-train
             memory and tokens/s of one distillation training step: the
             released model as teacher (no gradient, top-8) and the same
             weights as student (attn50 heads masked, top-2) trained on
             attention + routers + shared experts, the routed experts
             frozen and shared by both. The masked heads still compute,
             so this is an upper bound on step time.

Removing a head. A full-attention layer has 16 heads (head width 256) that
share 2 key/value groups; removing head h removes its query and gate rows
and its 256 output-projection columns. A linear-attention (Gated DeltaNet)
layer has 16 key heads, each feeding 2 of its 32 value heads; a value
head's output depends only on its own inputs and its key head, so removing
key head k removes value heads 2k and 2k+1 and nothing else. Both are
exact as an input mask on the output projection, which is how they are
applied here (reversible, no reshaping). Score of a head (or key-head
group): mean over calibration tokens of the length of its contribution to
the layer output, i.e. its slice of the output-projection input times the
matching projection columns (activation-based importance as in Minitron,
Muralidharan et al. 2024). Calibration: 64 FineWeb-Edu documents x 1,024
tokens.

    python qwen_stage_a.py --variants base,attn75 --bench-train --out X.pt
    (G4 queue QWEN_A1 / QWEN_A2 / QWEN_A3; the .pt is the result JSON)

CPU rehearsal on a tiny random Qwen3.5-MoE (scratch venv with lm_eval):
    nice -n 10 env OMP_NUM_THREADS=4 /tmp/qa_venv/bin/python \\
        remote_experts/qwen_stage_a.py --tiny --variants base,top2,attn50,int4 \\
        --bench-train --out /tmp/qa_tiny.json
"""
import argparse
import gc
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
# 72 GB of weights leave ~20 GB: fragmentation decides OOM or not
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
REPO = "Qwen/Qwen3.5-35B-A3B-Base"
REV = "0f0813072d2358973511097385626f21fcb6d422"
# fla-core holds the kernels (fla.ops); flash-linear-attention alone does not
PKGS = {"lm_eval": "0.4.13", "fla-core": "0.5.2",
        "flash-linear-attention": "0.5.2"}
# (task, few-shot examples, limit); the same for every variant
TASKS = [("mmlu", 5, None), ("arc_challenge", 25, None),
         ("hellaswag", 10, 2000), ("winogrande", 5, None),
         ("gsm8k", 5, 400), ("wikitext", 0, None)]
KEEP = {"attn75": 0.75, "attn50": 0.5, "attn50top2": 0.5}
TOPK = {"top4": 4, "top2": 2, "attn50top2": 2}
QBITS = {"int8": 8, "int4": 4}
GROUP = 128


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


def ensure_packages():
    for pkg, ver in PKGS.items():
        try:
            have = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            have = None
        if have != ver:
            log(f"{pkg} {have} -> installing {ver}")
            # --no-deps for the kernel package: it must not touch torch
            # (lm_eval: keep the image's transformers, which has Qwen3.5)
            extra = (["--no-deps"] if pkg.startswith(("fla", "flash")) else
                     ["transformers=="
                      + importlib.metadata.version("transformers")])
            subprocess.run([sys.executable, "-m", "pip", "-q", "install",
                            f"{pkg}=={ver}", *extra], check=True)


# ---------------------------------------------------------------- model

def load(a, dev):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if a.tiny:
        from transformers import AutoConfig
        from huggingface_hub import snapshot_download
        path = snapshot_download(REPO, revision=REV,
                                 allow_patterns=["*.json", "*.txt",
                                                 "*.model", "merges*"])
        tok = AutoTokenizer.from_pretrained(path)
        cfg = AutoConfig.from_pretrained(path).text_config
        cfg.update(dict(hidden_size=64, num_hidden_layers=4,
                        layer_types=["linear_attention"] * 3
                        + ["full_attention"],
                        num_attention_heads=4, num_key_value_heads=2,
                        head_dim=16, linear_num_key_heads=4,
                        linear_num_value_heads=8, linear_key_head_dim=8,
                        linear_value_head_dim=8, num_experts=8,
                        num_experts_per_tok=4, moe_intermediate_size=32,
                        shared_expert_intermediate_size=32))
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
        return model.eval(), tok
    from huggingface_hub import snapshot_download
    t = time.time()
    path = snapshot_download(REPO, revision=REV,
                             ignore_patterns=["*.md", ".gitattributes"])
    log(f"snapshot {path} ({time.time() - t:.0f} s)")
    tok = AutoTokenizer.from_pretrained(path)
    t = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map=dev)
    log(f"loaded {type(model).__name__} in {time.time() - t:.0f} s, "
        f"experts implementation "
        f"{getattr(model.config, '_experts_implementation', None)}")
    return model.eval(), tok


def layers(model):
    return model.model.layers


def moe_blocks(model):
    return [ly.mlp for ly in layers(model)]


def attn_parts(model):
    """-> per layer (kind, module, output projection, n units, unit width,
    columns per unit). Units: query heads (full attention) or key-head
    groups (linear attention: key head k + value heads 2k, 2k+1)."""
    out = []
    for ly in layers(model):
        if hasattr(ly, "self_attn"):
            m = ly.self_attn
            cfg = m.config
            n, w = cfg.num_attention_heads, m.head_dim
            out.append(("full", m, m.o_proj, n, w))
        else:
            m = ly.linear_attn
            per = m.num_v_heads // m.num_k_heads
            out.append(("linear", m, m.out_proj, m.num_k_heads,
                        per * m.head_v_dim))
    return out


def set_topk(model, k):
    for b in moe_blocks(model):
        b.gate.top_k = k


class Masks:
    """Input masks on the attention output projections (reversible)."""

    def __init__(self, model):
        self.parts = attn_parts(model)
        self.handles = []

    def clear(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def apply(self, keep_sets):
        import torch
        self.clear()
        for (kind, m, proj, n, w), keep in zip(self.parts, keep_sets):
            mask = torch.zeros(n, w, dtype=proj.weight.dtype,
                               device=proj.weight.device)
            mask[sorted(keep)] = 1
            mask = mask.reshape(-1)

            def pre(mod, args, mask=mask):
                return (args[0] * mask,) + tuple(args[1:])
            self.handles.append(proj.register_forward_pre_hook(pre))


def importance(model, batches):
    """Mean length of each unit's contribution to its layer's output."""
    import torch
    parts = attn_parts(model)
    sums = [torch.zeros(n, dtype=torch.float64) for _, _, _, n, _ in parts]
    count = [0]
    hooks = []
    for i, (kind, m, proj, n, w) in enumerate(parts):
        def pre(mod, args, i=i, n=n, w=w):
            x = args[0].reshape(-1, n, w).float()           # (N, n, w)
            W = mod.weight.float().reshape(mod.weight.shape[0], n, w)
            for u in range(n):
                y = x[:, u] @ W[:, u].T                     # (N, out)
                sums[i][u] += y.norm(dim=-1).sum().double().cpu()
        hooks.append(proj.register_forward_pre_hook(pre))
    with torch.no_grad():
        for x in batches:
            model(x)
            count[0] += x.numel()
    for h in hooks:
        h.remove()
    return [(s / count[0]).tolist() for s in sums]


def keep_sets(imp, frac):
    out = []
    for s in imp:
        n = len(s)
        k = max(1, round(n * frac))
        out.append(sorted(sorted(range(n), key=lambda u: -s[u])[:k]))
    return out


def quantize_experts(model, bits):
    """Round every routed expert weight to `bits` (symmetric, one scale per
    GROUP input weights) and write it back as the model's dtype."""
    import torch
    qmax = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for b in moe_blocks(model):
            for p in (b.experts.gate_up_proj, b.experts.down_proj):
                for e in range(p.shape[0]):          # one expert at a time
                    w = p.data[e].float()
                    g = min(GROUP, w.shape[-1])
                    v = w.reshape(w.shape[0], -1, g)
                    s = v.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qmax
                    q = torch.clamp(torch.round(v / s), -qmax, qmax)
                    p.data[e] = (q * s).reshape(w.shape).to(p.dtype)


def expert_bytes(model, bits):
    b = moe_blocks(model)[0].experts
    n = b.gate_up_proj[0].numel() + b.down_proj[0].numel()
    if bits is None:
        return n * 2
    return n * bits // 8 + (n // GROUP) * 2          # fp16 scales


# ---------------------------------------------------------------- data

def calib_batches(tok, a, dev):
    import torch
    n_docs, T = (4, 32) if a.tiny else (64, 1024)
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT",
                      split="train", streaming=True)
    seqs = []
    for doc in ds:
        ids = tok(doc["text"])["input_ids"]
        if len(ids) >= T:
            seqs.append(ids[:T])
        if len(seqs) == n_docs:
            break
    x = torch.tensor(seqs, device=dev)
    bs = 4 if a.tiny else 8
    return list(x.split(bs))


# ---------------------------------------------------------------- eval

def evaluate(model, tok, a):
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=a.batch,
              max_length=2048, device="cpu" if a.tiny else "cuda")
    out = {}
    for task, shots, limit in TASKS:
        if a.tiny:
            limit = 3
        t = time.time()
        try:
            r = simple_evaluate(model=lm, tasks=[task], num_fewshot=shots,
                                limit=limit, bootstrap_iters=1000,
                                log_samples=False, random_seed=0,
                                numpy_random_seed=0, torch_random_seed=0,
                                fewshot_random_seed=0)
            res = {k: v for k, v in r["results"][task].items()
                   if isinstance(v, (int, float))}
            res["n"] = (r.get("n-samples", {}).get(task, {})
                        .get("effective"))
        except Exception as ex:                       # report, go on
            res = {"error": f"{type(ex).__name__}: {str(ex)[:300]}"}
        res["seconds"] = round(time.time() - t, 1)
        out[task] = res
        log(f"  {task:<14} {summary(task, res)}  ({res['seconds']:.0f} s)")
    return out


def summary(task, res):
    if "error" in res:
        return "ERROR " + res["error"]
    keys = {"mmlu": "acc,none", "arc_challenge": "acc_norm,none",
            "hellaswag": "acc_norm,none", "winogrande": "acc,none",
            "gsm8k": "exact_match,flexible-extract",
            "wikitext": "bits_per_byte,none"}
    k = keys[task]
    v, se = res.get(k), res.get(k.replace(",", "_stderr,"))
    return (f"{k.split(',')[0]} {v:.4f}" if v is not None else "?") + (
        f" +- {se:.4f}" if isinstance(se, float) else "")


# ---------------------------------------------------------------- bench

def bench_train(model, tok, imp, batches, a, dev):
    """Distillation step: teacher (top-8, all heads, no gradient) and
    student (top-2, attn50 masks) on the same frozen routed experts."""
    import torch
    import torch.nn.functional as F
    res = {}
    for p in model.parameters():
        p.requires_grad_(False)
    train = []
    for ly in layers(model):
        mods = [getattr(ly, "self_attn", None) or ly.linear_attn,
                ly.mlp.gate, ly.mlp.shared_expert, ly.mlp.shared_expert_gate]
        for m in mods:
            for p in m.parameters():
                p.requires_grad_(True)
                train.append(p)
    n_train = sum(p.numel() for p in train)
    res["trainable"] = n_train
    log(f"bench: trainable {n_train / 1e9:.3f}B weights "
        f"(attention + routers + shared experts)")
    # lr 0: the step runs in full (states, update arithmetic) but leaves
    # the weights exactly as released, so the evals that follow see them
    opt = torch.optim.AdamW(train, lr=0.0, weight_decay=0.0)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    masks = Masks(model)
    stud_keep = keep_sets(imp, 0.5)
    T = 64 if a.tiny else 2048
    seq = torch.cat([b.reshape(-1) for b in batches])
    rows = []
    # B = 4 ran out of memory on the G4 (2026-10-17, 85 GB at B = 2)
    for B in (1, 2):
        if seq.numel() < B * T:
            break
        x = seq[:B * T].reshape(B, T)
        times = []
        try:
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            for step in range(2 if a.tiny else 6):
                if dev == "cuda":
                    torch.cuda.synchronize()
                t = time.time()
                model.eval()
                masks.clear()
                set_topk(model, 8 if not a.tiny else 4)
                with torch.no_grad():
                    tl = model(x).logits
                model.train()
                masks.apply(stud_keep)
                set_topk(model, 2)
                sl = model(x).logits
                # KL(teacher || student) per token, chunked over positions
                loss = 0
                for c in range(0, T, 512):
                    tp = F.log_softmax(tl[:, c:c + 512].float(), -1)
                    sp = F.log_softmax(sl[:, c:c + 512].float(), -1)
                    loss = loss + (tp.exp() * (tp - sp)).sum() / (B * T)
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
                del tl, sl, loss
                if dev == "cuda":
                    torch.cuda.synchronize()
                times.append(time.time() - t)
            st = sorted(times[2:] if len(times) > 2 else times)
            med = st[len(st) // 2]
            peak = (torch.cuda.max_memory_allocated() / 2 ** 30
                    if dev == "cuda" else 0.0)
            row = {"B": B, "T": T, "s_per_step": round(med, 3),
                   "tokens_per_s": round(B * T / med, 1),
                   "peak_GB": round(peak, 2)}
        except torch.OutOfMemoryError as ex:
            row = {"B": B, "T": T, "error": "OOM " + str(ex)[:120]}
            tl = sl = loss = None
            opt.zero_grad(set_to_none=True)
            gc.collect()
            if dev == "cuda":
                torch.cuda.empty_cache()
        rows.append(row)
        log(f"bench: {row}")
        if "error" in row:
            break
    masks.clear()
    del opt
    for p in train:
        p.grad = None
    # optimizer states here are bf16 like the weights; fp32 states would
    # add 4 bytes per trainable weight per state (2 states)
    res["steps"] = rows
    res["fp32_adam_extra_GB"] = round(n_train * 8 / 2 ** 30 / 2, 2)
    # forward-only speed (the eval budget): base model, top-8
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    model.eval()
    set_topk(model, 8 if not a.tiny else 4)
    for p in model.parameters():
        p.requires_grad_(False)
    x = seq[:2 * T].reshape(-1, T)
    try:
        with torch.no_grad():
            for i in range(3):
                if dev == "cuda":
                    torch.cuda.synchronize()
                t = time.time()
                model(x, logits_to_keep=1)
                if dev == "cuda":
                    torch.cuda.synchronize()
                dt = time.time() - t
        res["forward_tokens_per_s"] = round(x.numel() / dt, 1)
        log(f"bench: forward {res['forward_tokens_per_s']} tokens/s "
            f"({x.shape[0]} x {T}, head on the last position only)")
    except torch.OutOfMemoryError as ex:
        res["forward_tokens_per_s"] = "OOM " + str(ex)[:120]
        log("bench: forward OOM")
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
    model.gradient_checkpointing_disable()
    return res


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="base")
    ap.add_argument("--bench-train", action="store_true")
    # 248k-entry vocabulary: one 2,048-token row of fp32 log-probs is 2 GB
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.tiny:
        ensure_packages()
    import torch
    dev = "cpu" if a.tiny else "cuda"
    env = {"torch": torch.__version__,
           "transformers": importlib.metadata.version("transformers"),
           "lm_eval": importlib.metadata.version("lm_eval")}
    if dev == "cuda":
        env["gpu"] = torch.cuda.get_device_name()
        du = shutil.disk_usage("/content" if os.path.isdir("/content")
                               else "/")
        env["disk_free_GB"] = round(du.free / 1e9, 1)
        try:
            env["fla"] = importlib.metadata.version("flash-linear-attention")
            import fla.ops.gated_delta_rule  # noqa: F401  (kernel imports)
            env["fla_import"] = "ok"
        except Exception as ex:
            env["fla_import"] = f"{type(ex).__name__}: {str(ex)[:120]}"

    log("env", env)
    variants = a.variants.split(",")
    bad = [v for v in variants
           if v not in ("base", *KEEP, *TOPK, *QBITS)]
    assert not bad, f"unknown variants {bad}"
    # quantized variants destroy the weights: run them last, reload first
    variants = ([v for v in variants if v not in QBITS]
                + [v for v in variants if v in QBITS])
    result = {"repo": REPO, "rev": REV, "env": env, "tasks": TASKS,
              "variants": {}}

    def save():
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)

    model, tok = load(a, dev)
    n_all = sum(p.numel() for p in model.parameters())
    log(f"model {n_all / 1e9:.2f}B weights; routed expert "
        f"{expert_bytes(model, None) / 1e6:.2f} MB bf16, "
        f"{expert_bytes(model, 8) / 1e6:.2f} MB int8, "
        f"{expert_bytes(model, 4) / 1e6:.2f} MB int4")
    result["expert_MB"] = {str(b): expert_bytes(model, b) / 1e6
                           for b in (None, 8, 4)}
    need_imp = a.bench_train or any(v in KEEP for v in variants)
    imp = None
    if need_imp:
        batches = calib_batches(tok, a, dev)
        t = time.time()
        imp = importance(model, batches)
        result["importance"] = imp
        log(f"head scores from {sum(b.numel() for b in batches)} tokens "
            f"({time.time() - t:.0f} s)")
        save()
    if a.bench_train:
        result["bench"] = bench_train(model, tok, imp, batches, a, dev)
        save()
        if dev == "cuda":
            torch.cuda.empty_cache()
    masks = Masks(model)
    reloaded = False
    for v in variants:
        if v in QBITS:
            if reloaded or any(x in QBITS for x in result["variants"]):
                del model
                gc.collect()
                if dev == "cuda":
                    torch.cuda.empty_cache()
                model, tok = load(a, dev)
                masks = Masks(model)
            reloaded = True
            t = time.time()
            quantize_experts(model, QBITS[v])
            log(f"{v}: experts rounded ({time.time() - t:.0f} s)")
        masks.clear()
        set_topk(model, TOPK.get(v, 8 if not a.tiny else 4))
        if v in KEEP:
            masks.apply(keep_sets(imp, KEEP[v]))
        log(f"variant {v}")
        t = time.time()
        result["variants"][v] = {"tasks": evaluate(model, tok, a),
                                 "seconds": round(time.time() - t, 1)}
        save()
    log(f"done: stage A {','.join(variants)}"
        f"{' + bench' if a.bench_train else ''}")
    print("done: stage A", flush=True)


if __name__ == "__main__":
    main()
