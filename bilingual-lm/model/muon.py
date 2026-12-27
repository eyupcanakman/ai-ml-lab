"""Muon: momentum, then orthogonalise the update.

Source: Keller Jordan, https://kellerjordan.github.io/posts/muon/ (the
modded-nanogpt speedrun's record 3). Ported here 2026-08-26 after the study
session; see BACKLOG_NANOGPT.md for the gate on external methods.

The idea in one paragraph. A weight matrix is a transformation: it stretches
its input along a set of perpendicular directions, each by its own amount
(the "singular values"). The gradient update is a matrix too, and in practice
its singular values are wildly uneven -- one direction is often a hundred
times stronger than the rest, so the step is effectively "move along that one
direction" and every weaker direction is buried. Muon keeps the directions
and flattens the strengths to roughly 1, so every direction that carried
signal contributes equally.

Doing that exactly needs an SVD, which is slow and does not use tensor cores.
Instead a fixed quintic polynomial is applied to the matrix repeatedly. It is
equivalent to applying p(s) = a*s + b*s^3 + c*s^5 to every singular value
separately, and with these coefficients five rounds land every value in a
band around 1 (it oscillates rather than converging exactly, which is fine --
the coefficients are tuned for speed of approach, not exactness).

Only genuine 2-D transformations get Muon. Embeddings and output heads are
lookups rather than transformations, and norms/biases/scalars have no
directions to flatten, so those stay on Adam.
"""
import torch


def newton_schulz(G, steps=5, eps=1e-7):
    """Return a matrix with the same directions as G but singular values ~1.

    Only matrix multiplications, so it runs on tensor cores. The matrix is
    transposed when tall so that the G @ G.T product is the smaller of the
    two possible shapes, and normalised first so the singular values start
    inside the polynomial's basin of attraction.
    """
    assert G.ndim == 2, "Muon orthogonalises 2-D matrices only"
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def newton_schulz_batched(G, steps=5, eps=1e-7):
    """Same maths as newton_schulz, on a stack of equally-shaped matrices.

    Our blocks are identical, so all eight ff1 matrices (and ffg, ff2, and
    each slice of the fused query/key/value matrix) can be orthogonalised in
    one batched call. The unbatched loop issues ~640 tiny matrix multiplies
    per step at our size, which is launch-bound rather than compute-bound and
    cost 81% extra wall-clock. This is their record 20, "batched Muon".
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)   # per matrix, not global
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """SGD-with-Nesterov-momentum, with the update orthogonalised.

    A parameter may carry a `_muon_splits` attribute: a list of row counts.
    The fused query/key/value matrix must be orthogonalised as separate Q, K
    and V blocks rather than as one matrix (Keller's note on transformers),
    and this is how that is expressed without unfusing the weight.
    """

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True,
                 ns_steps=5, wd=0.0):
        super().__init__(list(params),
                         dict(lr=lr, momentum=momentum, nesterov=nesterov,
                              ns_steps=ns_steps, wd=wd))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, mom = group["lr"], group["momentum"]
            # pass 1: momentum, and collect every piece that needs
            # orthogonalising, bucketed by shape so equal shapes batch
            buckets = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(p.grad)
                buf = state["buf"]
                buf.mul_(mom).add_(p.grad)
                g = p.grad.add(buf, alpha=mom) if group["nesterov"] else buf

                pieces, at = [], 0
                for n in getattr(p, "_muon_splits", None) or []:
                    pieces.append((slice(at, at + n), g[at:at + n]))
                    at += n
                if at < g.size(0):
                    pieces.append((slice(at, None), g[at:]))
                for sl, t in pieces:
                    buckets.setdefault(tuple(t.shape), []).append((p, sl, t))

            # pass 2: one batched Newton-Schulz per shape, then apply
            for items in buckets.values():
                ortho = newton_schulz_batched(
                    torch.stack([t for _, _, t in items]), group["ns_steps"])
                for (p, sl, _), upd in zip(items, ortho):
                    # a wider-than-tall update moves more per row; the shape
                    # correction keeps step sizes comparable across matrices
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                    if group["wd"]:
                        # DECOUPLED weight decay, same form as AdamW: shrink
                        # the weight itself rather than adding to the
                        # gradient. It must be decoupled here for a stronger
                        # reason than in Adam -- Muon ORTHOGONALISES the
                        # update, so an L2 term folded into the gradient
                        # would be normalised away almost entirely and the
                        # decay would silently do nothing.
                        p[sl].mul_(1 - lr * group["wd"])
                    p[sl].add_(upd, alpha=-lr * scale)


def split_parameters(model, muon_fc1=False):
    """Decide which tensors Muon may touch.

    Muon: the attention projection and the MLP matrices inside each block.
    Adam: the tied vocabulary matrix (a lookup, not a transformation), the
    input adapter fc1 (an input layer, per Keller's prescription), the
    depthwise canon conv (H independent 3-tap filters, not one
    transformation), and every norm gain, bias and learned scalar.
    Returns (muon_params, adam_params).
    """
    muon, adam = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        in_block = name.startswith("blocks.")
        is_matrix = p.ndim == 2
        is_conv = ".cv." in name
        if in_block and is_matrix and not is_conv:
            if name.endswith("Wqkv.weight"):
                # rows are [queries | keys | values]; each is its own
                # transformation and must be orthogonalised on its own
                blk = model.blocks[int(name.split(".")[1])]
                p._muon_splits = [blk.qk // 2, blk.qk // 2]
            elif name.endswith("ff12.weight"):
                # fused MLP (--fuse-ff): rows are [up | gate], two separate
                # transformations sharing storage
                p._muon_splits = [p.size(0) // 2]
            muon.append(p)
        elif muon_fc1 and name == "fc1.weight":
            muon.append(p)       # variant: treat the input adapter as a
        else:                    # transformation rather than an input layer
            adam.append(p)
    return muon, adam
