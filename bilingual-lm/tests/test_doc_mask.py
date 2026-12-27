"""--doc-mask must cut EVERY path between documents (attention, the
recent-token slots, the canon conv) and change nothing inside one document.

1. isolation: rewriting document A leaves the outputs on document B
   bit-for-bit unchanged (up to float rounding)
2. the test has teeth: without the mask, the same rewrite DOES change B
3. shift: moving document B later in the window leaves its outputs
   unchanged (RoPE is relative, and nothing else sees absolute position)
4. no separator in the window: masked and unmasked models are identical
5. CUDA only: the FlexAttention path equals the dense-mask path
"""
import torch

from build_token_model import SEP_ID, TokenModel

V, T = 64, 96


def make(doc_mask, seed=0):
    torch.manual_seed(seed)
    # width 64 over 4 heads = 16 content numbers per head vs 8 matching:
    # unequal, like the champion (112 vs 32), which some kernels reject
    m = TokenModel(V, 64, 64, T, slots=4, blocks=2, block_heads=4, dq=8,
                   ff_mult=2, swiglu=True, nope_heads=1, canon=True, tie=True,
                   qk_norm=True, vres=True, init_scale=0.02,
                   doc_mask=doc_mask)
    return m.eval()


def tokens(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, V, (n,), generator=g)        # never the separator


def window(a, b):
    return torch.cat([a, torch.tensor([SEP_ID]), b]).unsqueeze(0)


def test_isolation():
    m = make(True)
    b = tokens(40, 2)
    x1, x2 = window(tokens(30, 0), b), window(tokens(30, 1), b)
    with torch.no_grad():
        y1, y2 = m(x1)[0, 30:], m(x2)[0, 30:]     # separator + document B
    assert torch.allclose(y1, y2, atol=1e-5), (y1 - y2).abs().max()


def test_without_mask_it_leaks():
    m = make(False)
    b = tokens(40, 2)
    x1, x2 = window(tokens(30, 0), b), window(tokens(30, 1), b)
    with torch.no_grad():
        d = (m(x1)[0, 30:] - m(x2)[0, 30:]).abs().max()
    assert d > 1e-3, d


def test_shift_invariance():
    m = make(True)
    b = tokens(40, 2)
    with torch.no_grad():
        y_early = m(window(tokens(10, 0), b))[0, 10:]
        y_late = m(window(tokens(50, 0), b))[0, 50:]
    assert torch.allclose(y_early, y_late, atol=1e-4), (y_early - y_late).abs().max()


def test_single_document_unchanged():
    masked, plain = make(True), make(False)
    plain.load_state_dict(masked.state_dict())
    x = tokens(T, 3).unsqueeze(0)
    with torch.no_grad():
        assert torch.allclose(masked(x), plain(x), atol=1e-5)


def test_flex_matches_dense():
    if not torch.cuda.is_available():
        print("  (no CUDA: flex path not tested here)")
        return
    import build_token_model as btm
    m = make(True).cuda()
    x = torch.cat([window(tokens(30, s), tokens(33, s + 9)) for s in range(4)]
                  ).cuda()
    with torch.no_grad():
        y_flex = m(x)
        saved, btm._flex = btm._flex, None        # force the dense path
        y_dense = m(x)
        btm._flex = saved
    assert torch.allclose(y_flex, y_dense, atol=2e-3), (y_flex - y_dense).abs().max()


if __name__ == "__main__":
    test_isolation()
    test_without_mask_it_leaks()
    test_shift_invariance()
    test_single_document_unchanged()
    test_flex_matches_dense()
    print("all doc-mask tests passed")
