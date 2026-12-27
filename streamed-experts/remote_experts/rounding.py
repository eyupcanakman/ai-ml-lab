"""4-bit rounding methods for the download format (2026-10-21). All work on groups of `group` consecutive weights along the
last dimension, without calibration data:

  rtn        symmetric, scale = largest |w| / 7 (qwen_pieces.fake_quant)
  clip       symmetric, scale = largest |w| * c / 7, c per group from
             CLIP_RATIOS by least squared error (same bytes as rtn)
  asym       16 levels between the group's min and max: a scale and the
             min per group, both 2 bytes (+2 bytes per group)
  asym_clip  asym with the min and max both shrunk by c, c per group by
             least squared error (+2 bytes per group)

EXTRA_BYTES[method] = bytes per group on top of rtn's one 2-byte scale.
"""
CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6)
EXTRA_BYTES = {"rtn": 0, "clip": 0, "asym": 2, "asym_clip": 2}


def _groups(w, group):
    g = min(group, w.shape[-1])
    return w.float().reshape(*w.shape[:-1], -1, g)


def _sym(v, amax, bits):
    qmax = 2 ** (bits - 1) - 1
    s = amax.clamp_min(1e-12) / qmax
    return (v / s).round().clamp(-qmax, qmax) * s


def _asym(v, mn, mx, bits):
    # value = mn + level * s with a per-group scale s and minimum mn (the
    # MLX 4-bit form): mn itself is exact, so the max always lands on the
    # top level. (A zero point z = round(-mn / s) let float noise in s put
    # a group's max one level low, so re-rounding changed it.)
    top = 2 ** bits - 1
    s = ((mx - mn) / top).clamp_min(1e-12)
    return ((v - mn) / s + 0.5).floor().clamp(0, top) * s + mn


def _best(v, make):
    """Per group, the candidate with the least squared error."""
    import torch
    best, err = None, None
    for c in CLIP_RATIOS:
        q = make(c)
        e = (q - v).pow(2).sum(-1, keepdim=True)
        if best is None:
            best, err = q, e
        else:
            m = e < err
            best = torch.where(m, q, best)
            err = torch.minimum(e, err)
    return best


def quant(w, method="rtn", bits=4, group=128):
    """w rounded with `method`, same shape and dtype."""
    v = _groups(w, group)
    if method == "rtn":
        q = _sym(v, v.abs().amax(-1, keepdim=True), bits)
    elif method == "clip":
        amax = v.abs().amax(-1, keepdim=True)
        q = _best(v, lambda c: _sym(v, amax * c, bits))
    elif method == "asym":
        q = _asym(v, v.amin(-1, keepdim=True), v.amax(-1, keepdim=True),
                  bits)
    elif method == "asym_clip":
        mn, mx = v.amin(-1, keepdim=True), v.amax(-1, keepdim=True)
        q = _best(v, lambda c: _asym(v, mn * c, mx * c, bits))
    else:
        raise ValueError(method)
    return q.reshape(w.shape).to(w.dtype)


def quant_(p, method="rtn", bits=4, group=128, chunk=4096):
    """Round a 2-D (or stacked) tensor in place, `chunk` rows at a time."""
    import torch
    v = p.data.reshape(-1, p.shape[-1])
    with torch.no_grad():
        for i in range(0, v.shape[0], chunk):
            v[i:i + chunk] = quant(v[i:i + chunk], method, bits, group)
