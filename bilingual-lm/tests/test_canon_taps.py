"""--canon-taps computes exactly the depthwise causal conv it replaces."""
import torch

import build_token_model as btm


def test_taps_equal_conv():
    torch.manual_seed(0)
    b = btm.Block(64, 32, 4, 8, 2, True, 1, True, False, True, True)
    torch.nn.init.normal_(b.cv.weight, std=0.3)
    torch.nn.init.normal_(b.cv.bias, std=0.3)
    x = torch.randn(3, 32, 64)
    btm.CANON_TAPS = False
    y1, _ = b(x)
    btm.CANON_TAPS = True
    y2, _ = b(x)
    btm.CANON_TAPS = False
    assert torch.allclose(y1, y2, atol=1e-5), (y1 - y2).abs().max()




def test_stream_dtype_kept_under_autocast():
    """All three conv paths keep a bf16 residual stream bf16 (the tap paths
    promoted it to fp32 through the fp32 conv weights)."""
    torch.manual_seed(0)
    b = btm.Block(64, 32, 4, 8, 2, True, 1, True, False, True, True)
    torch.nn.init.normal_(b.cv.weight, std=0.3)
    x = torch.randn(2, 32, 64).to(torch.bfloat16)
    lags = torch.ones(2, 32, 3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        for taps, lg in ((False, None), (True, None), (False, lags)):
            btm.CANON_TAPS = taps
            y, _ = b(x, lags=lg)
            assert y.dtype == torch.bfloat16, (taps, lg is not None, y.dtype)
    btm.CANON_TAPS = False


if __name__ == "__main__":
    test_taps_equal_conv()
    test_stream_dtype_kept_under_autocast()
    print("ok")
