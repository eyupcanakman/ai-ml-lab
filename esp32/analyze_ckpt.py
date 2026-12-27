"""Inspect an expert-model checkpoint: weight health, routing on real val tokens, how much the model
leans on the fetched experts, and the loss with fewer experts per token.

    python esp32/analyze_ckpt.py esp32/runs/colab_experts/ckpts/ckpt_010000.pt [n_windows]
"""
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

from llama import Cfg, Llama

path = sys.argv[1]
nw = int(sys.argv[2]) if len(sys.argv) > 2 else 64
s = torch.load(path, map_location="cpu", weights_only=False)
sd = s["model"]
c = Cfg(**s["cfg"])
c.dropout = 0.0
m = Llama(c)
m.load_state_dict(sd)
m.eval()
L = c.fetch_layer
f = m.layers[L].feed_forward
P = f"layers.{L}.feed_forward."

print(f"== {path}\niter {s['iter']}  best_val {s['best_val']:.4f}  fp16 scale {s['scaler'].get('scale')}")
bad = [k for k, v in sd.items() if not torch.isfinite(v.float()).all()]
print("non-finite tensors:", bad or "none")

print("\n-- weights (rms / absmax)")
for k, v in sd.items():
    if v.dim() >= 2 and "feed_forward.up" not in k and "feed_forward.down" not in k:
        v = v.float()
        print(f"  {k:38s} rms {v.pow(2).mean().sqrt():.3f}  absmax {v.abs().max():.3f}")
print("  norm weights rms:", {k.replace(".weight", ""): round(v.float().pow(2).mean().sqrt().item(), 3)
                             for k, v in sd.items() if k.endswith("norm.weight")})

print("\n-- routing parameters")
t = sd[P + "log_t"].exp().item() if P + "log_t" in sd else float("nan")
print(f"  temperature {t:.3f} (cap {c.pk_tmax})")
K = sd[P + "keys"].float()
for h in range(2):
    kn = K[h].norm(dim=-1)
    u = F.normalize(K[h], dim=-1)
    cs = u @ u.T
    cs.fill_diagonal_(0)
    print(f"  half {h}: raw key norm median {kn.median():.3f} max/med {(kn.max() / kn.median()):.2f}; "
          f"pairwise cosine mean|.| {cs.abs().mean():.3f} max {cs.max():.3f}; pairs >0.9: {(cs > 0.9).sum().item() // 2}")

print("\n-- expert bank rows")
for nm in ("up", "down"):
    r = sd[P + nm + ".weight"].float().norm(dim=1)
    q = torch.quantile(r, torch.tensor([0.01, 0.5, 0.99]))
    print(f"  {nm}: row norm p1 {q[0]:.3f} median {q[1]:.3f} p99 {q[2]:.3f} max {r.max():.3f}")
up_init = 0.02 * math.sqrt(c.dim)
r_up = sd[P + "up.weight"].float().norm(dim=1)
print(f"  up rows still near init size (< {2 * up_init:.2f}): {(r_up < 2 * up_init).float().mean():.2%}")

# ---- run on val windows (data00), 128-token windows like training
d = np.memmap("esp32/data/tok512/data00.bin", dtype=np.uint16, mode="r")
x = torch.from_numpy(d[: nw * 129].astype(np.int64)).view(nw, 129)
inp, tgt = x[:, :-1], x[:, 1:]
cap = {}
hooks = [m.layers[i].register_forward_hook(lambda mod, a, o, i=i: cap.__setitem__(f"res{i}", o.detach()))
         for i in range(c.n_layers)]
hooks.append(f.register_forward_hook(lambda mod, a, o: cap.__setitem__("fetch_out", o.detach())))
hooks.append(f.register_forward_pre_hook(lambda mod, a: cap.__setitem__("fetch_in", a[0].detach())))
for i in range(c.n_layers):
    if i != L:
        hooks.append(m.layers[i].feed_forward.register_forward_hook(
            lambda mod, a, o, i=i: cap.__setitem__(f"ffn{i}", o.detach())))
with torch.no_grad():
    base = m(inp, tgt).item()
for h in hooks:
    h.remove()

print(f"\n-- on {nw} val windows of 128 tokens: loss {base:.4f}")
xi = cap["fetch_in"].reshape(-1, c.dim)
with torch.no_grad():
    q = f.query(xi).view(-1, 2, c.pk_dim)
    sc, ids = f.route(xi)
    g = F.softmax(sc, -1)
print(f"  raw routing vector rms {q.pow(2).mean().sqrt():.3f}")
ent = -(g * g.clamp_min(1e-12).log()).sum(-1)
print(f"  gates: top-1 weight mean {g.max(-1).values.mean():.3f}  top-16 share {g.topk(16, -1).values.sum(-1).mean():.3f}  "
      f"entropy {ent.mean():.2f} nats (uniform over {c.fetch_k} = {math.log(c.fetch_k):.2f}) -> effective {ent.exp().mean():.0f} experts")
print(f"  score spread rank1 - rank{c.fetch_k}: {(sc[:, 0] - sc[:, -1]).mean():.2f}")
uniq = torch.unique(ids).numel()
print(f"  distinct experts fetched over {len(ids):,} tokens: {uniq:,} of {c.pk_sub ** 2:,}")
# token-to-token overlap of fetched sets (cache-free design: overlap would only matter for a cache)
a, b = ids[:-1], ids[1:]
ov = torch.tensor([np.intersect1d(a[i].numpy(), b[i].numpy()).size for i in range(0, len(a), 7)]).float()
print(f"  consecutive tokens share {ov.mean():.1f} of {c.fetch_k} experts on average")

print("\n-- size of each layer's feed-forward output vs the residual stream (rms)")
for i in range(c.n_layers):
    o = cap["fetch_out"] if i == L else cap[f"ffn{i}"]
    print(f"  layer {i}{' (fetched)' if i == L else ''}: ffn out {o.pow(2).mean().sqrt():.3f}   residual after layer {cap[f'res{i}'].pow(2).mean().sqrt():.3f}")


def loss_with(k=None, zero=False):
    orig = f.forward

    def fwd(xx):
        if zero:
            return torch.zeros_like(xx)
        B, T, D = xx.shape
        xf = xx.reshape(-1, D)
        scc, idd = f.route(xf)
        scc, idd = scc[:, :k], idd[:, :k]
        gg = F.softmax(scc, -1)
        uu = f.up(idd)
        aa = F.gelu(torch.einsum("nkd,nd->nk", uu, xf)) * gg
        return torch.einsum("nk,nkd->nd", aa, f.down(idd)).view(B, T, D)

    f.forward = fwd
    with torch.no_grad():
        v = m(inp, tgt).item()
    f.forward = orig
    return v


print("\n-- loss on the same windows with fewer fetched experts (no retraining)")
print(f"  experts removed entirely: {loss_with(zero=True):.4f}  (+{loss_with(zero=True) - base:.4f})")
for k in (16, 64, 128, c.fetch_k):
    v = loss_with(k)
    print(f"  top {k:3d} experts ({k * 2 * c.dim} B int8 per token): {v:.4f}  (+{v - base:.4f})")
