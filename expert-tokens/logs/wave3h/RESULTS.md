# Wave 3h results (G4, 2026-12-06)

Validation nats per byte, EMA 0.9999 weights, 4,000 steps, 2 seeds per lr.
Base: two readers (R2), SiLU gate skip (K3), core post, fractional positions,
softmax-weighted routing, no stop. "full" = expert weights sum to 1
(top-1: straight-through p / p.detach(); top-k: renormalized over the k).

| job | lr 0.005 (seeds) | lr 0.01 (seeds) | experts used >0.1% |
|---|---|---|---|
| 16 large experts h540, top-2 full, 1 pass (1.81M params, ~376K MACs active) | 0.8460 (0.8455, 0.8465) | 0.8329 (0.8332, 0.8326) | 16 all |
| 1 wide expert h1080, 1 pass (359,680 params) | 0.9109 (0.9088, 0.9129) | 0.8985 (0.8943, 0.9026) | 1 |
| loop h8 (E 73), prob weight, 3 passes | 0.9641 (0.9543, 0.9740) | 0.9563 (0.9548, 0.9578) | 73 all |
| loop h16 (E 37), prob weight | 0.9520 (0.9474, 0.9566) | 0.9397 (0.9384, 0.9411) | 37 all |
| loop h32 (E 18), prob weight | 0.9495 (0.9449, 0.9540) | 0.9397 (0.9422, 0.9372) | 18 all |
| loop h8, full (top-1 straight-through) | 1.0045 (0.9924, 1.0167) | 0.9994 (0.9865, 1.0122) | 73 all |
| loop h16, full | 1.5255 (1.3660, 1.6850) | 1.5061 (1.4439, 1.5682) | 9, 9, 9, 4 (collapse) |
| loop h32, full | 1.3865 (1.2414, 1.5316) | 1.5958 (1.6647, 1.5269) | 3, 3, 4, 6 (collapse) |
| shared bank 261 h2, full, 3 passes | 0.9984 (0.9906, 1.0061) | 0.9862 (0.9844, 0.9879) | ~260 |
| 3 unshared banks of 87, full | 1.0264 (1.0524, 1.0004) | 1.0019 (0.9871, 1.0166) | 253-261 |

References (lr 0.01, EMA, earlier waves): dense 5 layers x MLP 288 0.7787;
1 pass tiny experts top-3 0.9689; zero experts 1 pass 0.9911, 3 passes 0.9889;
shared bank 261 h2 prob weight 3 passes 0.9820; 3 unshared banks prob 0.9694.

Incident: the two 1-pass jobs first crashed at step 0 (CUDA illegal address,
logs kept as *.crash1.log). Cause: expert_out copied the chosen expert's
weights per byte, 4.5e9 numbers for 4 models at h 1080/540 (past int32
indexing). Fix: for few wide experts (K h > E) compute every expert's output
and pick the chosen ones (same math; test_expert_out_wide_path_matches).
The 8 other jobs ran the old code, where this path is unchanged.
