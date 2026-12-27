"""GPTQ rounding (Frantar, Ashkboos, Hoefler, Alistarh 2022, "GPTQ: Accurate
Post-Training Quantization for Generative Pre-trained Transformers"),
written for our 4-bit format (2026-10-21: test it on the dense models
first, on our expert pieces only if it beats clip).

Same grid and bytes as rounding.py: symmetric levels -7..7 times one scale
per 128 consecutive input weights of a row. What changes is which grid
point each weight gets.

A linear layer maps inputs x to W x. Rounding W to Q changes the output by
(W - Q) x; over calibration inputs the mean squared change is
  sum over rows r of (W_r - Q_r) H (W_r - Q_r)^T,  H = mean of x x^T.
GPTQ rounds the columns of W one at a time, left to right. After rounding
column c, it changes the columns not rounded yet so that, given H, they
cancel as much of column c's error in the output as possible. With
U = the upper Cholesky factor of H^-1 (H^-1 = U^T U):
  err = (w_c - q_c) / U[c, c];   w_right -= err * U[c, right]
Columns are handled in blocks of 128; the update of the columns right of a
block is applied once per block (same result, fewer passes over memory).
A group's scale is set from its weights as they are when the group starts
(already corrected for the columns before it). A small damping (1% of the
mean diagonal) is added to H. A column whose input was always 0 in the
calibration gets plain rounding (the paper zeroes it; in our model a head
unit dropped in every calibration document may be kept in another one).

Layers are rounded in order (embedding first, then decoder layers, then an
untied output head), each from inputs that passed through the layers
already rounded, as in the paper. The embedding (a table, no inputs to
weigh) and a tied head are rounded with the plain method.
"""
import rounding as rd

GROUP = 128
BLOCK = 128
DAMP = 0.01


class _Stop(Exception):
    pass


def group_scale(g, method, bits=4):
    """Per row scale of the group g (rows, group): largest |w| / qmax, or
    with clip the shrink ratio of least squared error (rounding.py)."""
    import torch
    qmax = 2 ** (bits - 1) - 1
    amax = g.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    if method == "rtn":
        return amax / qmax
    if method != "clip":
        raise ValueError(method)
    best, err = None, None
    for c in rd.CLIP_RATIOS:
        s = amax * c / qmax
        e = ((g / s).round().clamp(-qmax, qmax) * s - g).pow(2).sum(
            -1, keepdim=True)
        if best is None:
            best, err = s, e
        else:
            m = e < err
            best = torch.where(m, s, best)
            err = torch.minimum(e, err)
    return best


def gptq(W, H, method="rtn", bits=4, group=GROUP, block=BLOCK, damp=DAMP):
    """W (out, in), H (in, in) = mean of x x^T. -> (Q (out, in) float32 on
    the grid, scales (out, in / group))."""
    import torch
    assert block % group == 0 and W.shape[1] % group == 0
    W = W.float().clone()
    out, n = W.shape
    H = H.float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    eye = torch.eye(n, device=H.device)
    for k in range(4):          # more damping if H is not positive definite
        try:
            Hd = H + damp * 10 ** k * torch.diag(H).mean() * eye
            Hinv = torch.cholesky_inverse(torch.linalg.cholesky(Hd))
            U = torch.linalg.cholesky(Hinv, upper=True)
            break
        except RuntimeError:
            if k == 3:
                raise
    del H, Hd, Hinv, eye
    qmax = 2 ** (bits - 1) - 1
    Q = torch.zeros_like(W)
    S = torch.zeros(out, n // group, device=W.device)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            c = i1 + i
            if c % group == 0:
                s = group_scale(W1[:, i:i + group], method, bits)
                S[:, c // group] = s[:, 0]
            w = W1[:, i]
            q = (w / s[:, 0]).round().clamp(-qmax, qmax) * s[:, 0]
            Q[:, c] = q
            e = (w - q) / U1[i, i]
            W1[:, i:] -= e[:, None] * U1[i, i:][None, :]
            E1[:, i] = e
        W[:, i2:] -= E1 @ U[i1:i2, i2:]
    return Q, S


def out_err(W, Q, H):
    """Mean squared output change over the calibration inputs, summed over
    rows: trace((W - Q) H (W - Q)^T)."""
    D = (W.float() - Q.float())
    return float(((D @ H) * D).sum())


def targets(model, group=GROUP):
    """The weights the download stores at 4 bits (dense_suite.round_4bit):
    2-D, rows a whole number of groups."""
    return [p for p in model.parameters()
            if p.dim() == 2 and p.shape[-1] % group == 0]


def collect(model, rows, mods, stop_at=None, ctx=None):
    """H = mean of x x^T of each module's input over `rows`, running the
    model only up to `stop_at` (its output raises), or up to the last of
    `mods` when it is the output head (its input raises); each forward
    inside ctx() if given (our model: an eval config)."""
    import contextlib
    import torch
    Hs = {m: None for m in mods}
    cnt = {m: 0 for m in mods}

    def pre(m, args):
        x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
        h = x.T @ x
        Hs[m] = h if Hs[m] is None else Hs[m] + h
        cnt[m] += x.shape[0]
        if stop_at is None and m is mods[-1]:
            raise _Stop

    def stop(*_):
        raise _Stop
    hooks = [m.register_forward_pre_hook(pre) for m in mods]
    if stop_at is not None:
        hooks.append(stop_at.register_forward_hook(stop))
    try:
        with torch.no_grad():
            for x in rows:
                try:
                    with (ctx() if ctx else contextlib.nullcontext()):
                        model(input_ids=x)
                except _Stop:
                    pass
    finally:
        for h in hooks:
            h.remove()
    return {m: Hs[m] / cnt[m] for m in mods}


def gptq_model(model, rows, method="rtn", log=print):
    """Round every target weight of a dense HF model in place: embedding
    with `method`, the decoder layers' linear weights by GPTQ (scales by
    `method`) in layer order, an untied output head by GPTQ, anything left
    with `method`. -> {"gptq_vs_plain": sum of GPTQ output error / sum of
    plain-rounding output error, per layer list, ...}."""
    import torch
    import torch.nn as nn
    todo = {id(p): p for p in targets(model)}
    emb = model.get_input_embeddings().weight
    if id(emb) in todo:
        rd.quant_(emb, method, 4, GROUP)
        del todo[id(emb)]
    ratios, tot_g, tot_p = [], 0.0, 0.0

    def do(mods, Hs):
        nonlocal tot_g, tot_p
        g = p_ = 0.0
        for m in mods:
            W = m.weight.data
            H = Hs[m]
            Q, _ = gptq(W, H, method)
            P = rd.quant(W.float(), method, 4, GROUP)
            g += out_err(W, Q, H)
            p_ += out_err(W, P, H)
            W.copy_(Q.to(W.dtype))
            del todo[id(m.weight)]
        tot_g += g
        tot_p += p_
        return g / max(p_, 1e-30)
    for i, ly in enumerate(model.model.layers):
        mods = [m for m in ly.modules() if isinstance(m, nn.Linear)
                and id(m.weight) in todo]
        if not mods:
            continue
        ratios.append(do(mods, collect(model, rows, mods, stop_at=ly)))
        if i % 4 == 0:
            log(f"  gptq layer {i}: {len(mods)} weights, output error "
                f"{ratios[-1]:.3f} of plain {method}")
    head = model.get_output_embeddings()
    head_ratio = None
    if head is not None and id(head.weight) in todo:
        head_ratio = do([head], collect(model, rows, [head]))
        log(f"  gptq output head: output error {head_ratio:.3f} of plain")
    for p in todo.values():
        rd.quant_(p, method, 4, GROUP)
    return {"gptq_vs_plain": tot_g / max(tot_p, 1e-30),
            "per_layer": ratios, "head": head_ratio,
            "left_plain": len(todo)}
