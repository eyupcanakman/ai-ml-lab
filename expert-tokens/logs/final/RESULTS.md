# Final runs (230,511 steps, full data, bf16, epoch sampling)

Pick: best model on the selection set (EMA 0.999), report its validation score.
Nats per byte, lower is better.

| run | models | selection (EMA 0.999) | picked model | validation |
|---|---|---|---|---|
| dense baseline | 2 seeds, lr 0.01 | 0.7047, 0.6945 | seed 1 | **0.6762** |
| two readers, SiLU gate skip, label routing, 3 passes | 2 seeds, lr 0.005 | 1.1232, 1.1192 | seed 1 | **1.0731** |
| attention-expert bank of 32, SiLU gate skip, 10 passes | lr 0.005 seeds 0/1, lr 0.003 | 1.0738, 1.0626, 1.0634 | lr 0.005 seed 1 | **1.0220** |

Bank run: mean passes 2.5-3.2 of 10; 98-103 of 143 MLP experts above 0.1%;
all 32 attention experts used but 2-3 of them take 15-25% each.
Selection margin between lr 0.005 seed 1 and lr 0.003 seed 0 is 0.0008 (their val: 1.0220, 1.0238).

Caveat: the bank run lost its Colab session and resumed on a new G4 from the
step-153,000 checkpoint (the log had reached 158,500; steps 153,000-158,500 were re-run).
The checkpoint restores Adam moments, EMA weights, step, epoch and the sampling RNG; the
re-run losses track the original within ~0.01 (step 153,500: 1.018/1.095/1.043 vs
1.017/1.090/1.046; step 158,500: 1.105/1.102/1.074 vs 1.098/1.097/1.089). The resumed
code is a later te_model.py; its attention-bank and label-routing paths were not edited
(later edits: soft routing, banks, top-k, weights, expert_out for few wide experts).
Not done: a bitwise forward/backward check of old vs new code (the old file is not in git).

Selection minus validation: dense 0.018, bank 0.040, two readers 0.046 (larger for the
weaker models; same val split as the 4,000-step tests, 19,125,958 bytes).

Important: these long runs use the older design (label routing, old base). On the same
validation split, newer 4,000-step tests already beat them: zero experts 0.9911, loop
h16/h32 0.9397, 16 large experts 0.8329. The long runs do not test the newer designs.
