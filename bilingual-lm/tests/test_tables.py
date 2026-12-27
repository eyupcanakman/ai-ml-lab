"""Lookup tables, attention gate, cautious decay, equal clock (2026-10-08).

1. parse_hash_tables reads the spec; hash_rows gives the same row to the same
   n-gram anywhere in the window, a different row when one id differs, and
   spreads random n-grams evenly over the rows
2. with every table on (hash, value, qk), the model at the same seed is
   bit-identical to the plain model at step 0 (projections start at zero)
3. once a projection is nonzero, only the rows that were looked up get a
   gradient, and the C-side / A-B-side tables change the output
4. the attention gate computes x + sigmoid(x_n . G) * attn(x_n) + mlp
5. cautious_decay shrinks exactly the entries whose first moment has the
   entry's sign, by lr * wd
6. table params land in the no-decay groups; checkpoints rebuild
7. equal_clock_steps
"""
import torch

from build_token_model import (Block, TokenModel, adamw_param_groups,
                               cautious_decay, equal_clock_steps, hash_rows,
                               parse_hash_tables)

SPEC = "0,1@512x16;0,2@256x8"


def make(**kw):
    torch.manual_seed(0)
    return TokenModel(64, 32, 32, 64, slots=2, blocks=3, block_heads=4, dq=8,
                      ff_mult=2, swiglu=True, nope_heads=1, canon=True,
                      tie=True, qk_norm=True, vres=True, init_scale=0.02,
                      **kw)


def test_parse():
    assert parse_hash_tables(SPEC) == [((0, 1), 512, 16), ((0, 2), 256, 8)]
    assert parse_hash_tables("") == []


def test_hash_rows():
    x = torch.tensor([[5, 7, 9, 5, 7, 3]])
    r = hash_rows(x, (0, 1), 1 << 16)
    assert r[0, 1] == r[0, 4]                    # (5,7) twice -> same row
    assert r[0, 1] != r[0, 2]                    # (7,9) differs
    assert (r >= 0).all() and (r < 1 << 16).all()
    # offset reaching before the window start reads -1, not a real token
    assert hash_rows(x, (0, 1), 1 << 16)[0, 0] != \
        hash_rows(torch.tensor([[0, 5]]), (0, 1), 1 << 16)[0, 1]
    # skip pair (0, 2) ignores the middle token
    a = hash_rows(torch.tensor([[1, 2, 3]]), (0, 2), 999)[0, 2]
    b = hash_rows(torch.tensor([[1, 8, 3]]), (0, 2), 999)[0, 2]
    assert a == b
    # random bigrams spread evenly: 200k draws into 1024 rows
    g = torch.Generator().manual_seed(1)
    rr = hash_rows(torch.randint(0, 32000, (1, 200_001), generator=g),
                   (0, 1), 1024)
    c = torch.bincount(rr.flatten(), minlength=1024).float()
    assert c.max() < 1.3 * c.mean() and c.min() > 0.7 * c.mean()


def test_identity_at_init():
    x = torch.randint(0, 64, (2, 40))
    base = make()
    full = make(hash_tables=SPEC, value_embed=8, qk_embed=4)
    sd = full.state_dict()
    for k, v in base.state_dict().items():
        assert torch.equal(sd[k], v), k
    with torch.no_grad():
        assert torch.equal(base(x), full(x))
    n = lambda m: sum(p.numel() for p in m.parameters())
    want = (512 * 16 + 16 * 32 + 256 * 8 + 8 * 32       # hash tables + P
            + 64 * 8 + 3 * 8 * 32                       # value table + 3 VP
            + 64 * 4 + 3 * 4 * 2 * 8 * 4)               # qk table + 3 proj
    assert n(full) - n(base) == want


def test_rows_learn_and_tables_act():
    m = make(hash_tables="0,1@4096x8", value_embed=8, qk_embed=4)
    x = torch.randint(0, 64, (2, 40))
    with torch.no_grad():
        y0 = m(x)
        m.hash[0].p.weight.normal_(0, 0.1)
        y1 = m(x)
        for p in m.vproj:
            p.weight.normal_(0, 0.1)
        y2 = m(x)
        for p in m.qkproj:
            p.weight.normal_(0, 0.1)
        y3 = m(x)
    assert not torch.equal(y0, y1) and not torch.equal(y1, y2) \
        and not torch.equal(y2, y3)
    m(x).logsumexp(-1).mean().backward()
    used = torch.zeros(4096, dtype=torch.bool)
    used[hash_rows(x, (0, 1), 4096).flatten()] = True
    nz = m.hash[0].g.weight.grad.abs().sum(1) > 0
    assert torch.equal(nz, used)
    vused = torch.zeros(64, dtype=torch.bool)
    vused[x.flatten()] = True
    assert torch.equal(m.vemb.weight.grad.abs().sum(1) > 0, vused)


def test_gate_formula():
    torch.manual_seed(0)
    b = Block(32, 64, heads=4, dq=8, ff_mult=2, swiglu=True, nope_heads=1,
              qk_norm=True, init_scale=0.02, attn_gate=True).eval()
    with torch.no_grad():
        b.gate.weight.normal_(0, 0.3)
        x = torch.randn(2, 20, 32)
        out, _ = b(x)
        hn = b.n1(x)
        b_gate = b.gate
        del b.gate                       # ungated attention, same weights
        a = b.attn(hn)[0]
        b.gate = b_gate
        x1 = x + torch.sigmoid(b.gate(hn)) * a
        want = x1 + b.mlp(b.n2(x1))
    assert torch.allclose(out, want, atol=1e-5)


def test_cautious_decay():
    p = torch.nn.Parameter(torch.tensor([1.0, 1.0, -1.0, -1.0]))
    opt = torch.optim.AdamW([{"params": [p], "weight_decay": 0.0,
                              "cwd": 0.5}], lr=0.1)
    opt.state[p]["exp_avg"] = torch.tensor([2.0, -2.0, -2.0, 2.0])
    cautious_decay(opt, 0.1)
    # entries 0 and 2: step moves toward zero (same sign) -> decayed 5%
    assert torch.allclose(p.data, torch.tensor([0.95, 1.0, -0.95, -1.0]))


def test_groups_and_reload(tmp_path):
    m = make(hash_tables=SPEC, value_embed=8, qk_embed=4, attn_gate=True)
    roles = {g["name"]: {id(p) for p in g["params"]}
             for g in adamw_param_groups(m, wd=0.1)}
    named = dict(m.named_parameters())
    for k in ("hash.0.g.weight", "hash.1.g.weight", "vemb.weight",
              "qkemb.weight"):
        assert id(named[k]) in roles["embed"], k
    for k in ("hash.0.p.weight", "vproj.2.weight", "qkproj.0.weight"):
        assert id(named[k]) in roles["adapter"], k
    assert id(named["blocks.1.gate.weight"]) in roles["matrix"]

    from test_token_model import load_model
    ck = {"model": m.state_dict(), "kind": "token", "V": 64, "E": 32,
          "H": 32, "win": 64, "slots": 2, "blocks": 3, "block_heads": 4,
          "dq": 8, "ff_mult": 2, "swiglu": True, "nope_heads": 1,
          "canon": True, "tie": True, "qk_norm": True, "vres": True,
          "init_scale": 0.02, "relu2": False, "drop_attn": -1,
          "drop_mlp": -1, "embed_skip": False, "attn_gate": True,
          "hash_tables": SPEC, "value_embed": 8, "qk_embed": 4,
          "data": "x", "steps": 1, "sched": "cosine", "amp": False}
    torch.save(ck, tmp_path / "m.pt")
    r = load_model(str(tmp_path / "m.pt"), "cpu")
    r = r[0] if isinstance(r, tuple) else r
    x = torch.randint(0, 64, (1, 30))
    with torch.no_grad():
        assert torch.allclose(m.eval()(x), r(x))


def test_equal_clock_steps():
    assert equal_clock_steps(9794, 51.85, 51.85) == 9794
    assert equal_clock_steps(9794, 51.85, 59.3) == 8564
    assert equal_clock_steps(100, 1.0, 1000.0) == 401


if __name__ == "__main__":
    import pathlib, tempfile
    test_parse(); test_hash_rows(); test_identity_at_init()
    test_rows_learn_and_tables_act(); test_gate_formula()
    test_cautious_decay()
    test_groups_and_reload(pathlib.Path(tempfile.mkdtemp()))
    test_equal_clock_steps()
    print("all table tests passed")
