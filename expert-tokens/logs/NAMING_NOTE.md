# Run-name correction (2026-12-03)

A precedence bug in te_train.py model_name() attached the suffixes
", MLP 1/2 after reader 1" and ", best-of-k label routing" only to the
skeleton (no experts) name. Standard mixture-of-experts runs therefore lost
them in their logged names and RESULTS lines. The flags themselves were
applied correctly; only the printed name is wrong. The command line in each
wave's jobs.txt is the source of truth.

Affected logs (logged name lacks the suffix in brackets):
- wave3/te_moe_h2_post, wave3/te_moe_h32_post            [MLP 1/2 after reader 1]
- wave3b/te_moe_h2t2_post, wave3b/te_moe_h32t2_post      [MLP 1/2 after reader 1]
- wave3e/te_moe_h2t1_post, wave3e/te_moe_h2t1_post_a0    [MLP 1/2 after reader 1]
- wave3e/te_moe_labels_h2_post                           [MLP 1/2 after reader 1, best-of-k label routing]

Not affected: te_moe_off_post (skeleton name was built correctly).

Also note for all 4,000-step short tests: the weight average uses a warmed-up
decay min(d, (1+step)/(10+step)), which is 0.9978 at step 4000. So the
"ema0.999" and "ema0.9999" columns are the same average in these runs.
