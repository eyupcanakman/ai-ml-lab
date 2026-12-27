"""SmallThinker expert pieces.

Each expert computes down( up(u) * relu(gate(u)) ) over 768 columns, so a
column whose gate value is <= 0 adds exactly nothing for that token. Cut an
expert into P pieces of 768/P columns: a piece is NEEDED for a token if one
of its columns has gate > 0. patch() replaces every MoE block's forward with
an equivalent one that can record the gate signs and zero chosen pieces;
Predictor guesses the needed pieces from the block input x (before
attention, as SmallThinker's router) or the MLP input u.

Runs under .venv-st (transformers 4.53.3, the version SmallThinker's code was
written for); the model code is the pinned copy in smallthinker/.
"""
import os
import sys

import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
PIECES = (8, 16, 64, 768)       # pieces per expert on the real model


def smallthinker_classes():
    """(SmallThinkerConfig, SmallThinkerForCausalLM) from the pinned code."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from smallthinker.configuration_smallthinker import SmallThinkerConfig
    from smallthinker.modeling_smallthinker import SmallThinkerForCausalLM
    return SmallThinkerConfig, SmallThinkerForCausalLM


def needed(g, P):
    """Gate values (n, F) -> bool (n, P): piece p holds a column with gate > 0."""
    n, f = g.shape
    return (g > 0).view(n, P, f // P).any(-1)


class State:
    """What the patched MoE forwards do.

    keep:   None (every column) or a callable (li, e, rows, x_rows, u_rows, g)
            -> bool (len(rows), P): the pieces of expert e kept for those
            tokens (li = block, rows = token indices, g = their gate values).
    record: keep, per block, the last forward's x (router input), u (MLP
            input), idx (chosen experts, (N, k)) and pos (gate > 0 of each
            chosen expert's columns, bool (N, k, F)) in rec[li].
    """

    def __init__(self):
        self.keep = None
        self.record = False
        self.rec = {}


def patch(model, S):
    for li, layer in enumerate(model.model.layers):
        moe = layer.block_sparse_moe
        moe.forward = _moe_forward(moe, li, S)


def _moe_forward(moe, li, S):
    """SmallThinkerMoeBlock.forward, same operations in the same order (so
    with S.keep None the logits match), plus the piece mask and recording."""
    def forward(router_input, hidden_states):
        B, T, H = hidden_states.shape
        u = hidden_states.view(-1, H)
        x = router_input.view(-1, H)
        scores = moe.primary_router(x)
        top, idx = torch.topk(scores, moe.num_active_primary_experts, dim=-1)
        if moe.moe_primary_router_apply_softmax:
            w = F.softmax(top, dim=1, dtype=torch.float)
        else:
            w = torch.sigmoid(top)
            w /= w.sum(dim=-1, keepdim=True)
        w = w.to(u.dtype)
        out = torch.zeros_like(u)
        pos = None
        if S.record:
            f = moe.experts[0].gate.out_features
            pos = torch.zeros(u.shape[0], idx.shape[1], f, dtype=torch.bool,
                              device=u.device)
        for e in idx.unique().tolist():
            # their order: rows grouped by the slot (1st, 2nd, ... choice)
            slot, rows = torch.where(idx.T == e)
            ex = moe.experts[e]
            ur = u[rows]
            g = ex.gate(ur)
            a = ex.up(ur) * F.relu(g)
            if S.keep is not None:
                k = S.keep(li, e, rows, x[rows], ur, g)
                a = a * k.repeat_interleave(a.shape[1] // k.shape[1], 1).to(a.dtype)
            if pos is not None:
                pos[rows, slot] = g > 0
            y = ex.down(a) * w[rows, slot, None]
            out.index_add_(0, rows, y.to(u.dtype))
        if S.record:
            S.rec[li] = {"x": x.detach(), "u": u.detach(), "idx": idx,
                         "pos": pos}
        return out.view(B, T, H), top
    return forward


# ---- bytes per token per block (bpw = bytes per weight: 2 bf16, 0.5 4-bit)

def bytes_whole(H, F, k, bpw):
    """The k chosen experts in full: gate, up, down."""
    return k * 3 * H * F * bpw


def bytes_pieces(H, F, P, n_pieces, bpw):
    """n_pieces pieces, each with its columns' gate rows, up rows and down
    columns (3 x H x F/P weights): the oracle and the predictor arms."""
    return n_pieces * 3 * H * (F // P) * bpw


def bytes_gate_first(H, F, P, k, n_needed, bpw):
    """Arm C: the k gate matrices in full, then up/down of the needed pieces."""
    return (k * H * F + n_needed * 2 * H * (F // P)) * bpw


# ---- piece predictors

class Predictor(nn.Module):
    """One block's guess of every expert's needed pieces from one input
    (x before attention, or u after): RMS norm -> H x r -> ReLU -> r x E*P.
    Only the chosen experts' scores are used and trained."""

    def __init__(self, H, E, P, r=256):
        super().__init__()
        self.E, self.P = E, P
        self.norm = nn.RMSNorm(H)
        self.l1 = nn.Linear(H, r)
        self.l2 = nn.Linear(r, E * P)

    def forward(self, h):
        return self.l2(F.relu(self.l1(self.norm(h)))).view(-1, self.E, self.P)

    def expert_scores(self, h, e):
        """Scores of expert e's pieces only (n, P): the rows of l2 that
        belong to expert e, so a masked forward does not compute all E*P."""
        s = slice(e * self.P, (e + 1) * self.P)
        return F.linear(F.relu(self.l1(self.norm(h))), self.l2.weight[s],
                        self.l2.bias[s])


def labels_from(pos, P):
    """pos (N, k, F) gate > 0 -> needed pieces (N, k, P)."""
    N, k, f = pos.shape
    return pos.view(N, k, P, f // P).any(-1)


def chosen_scores(pred, h, idx):
    """Scores of the chosen experts' pieces: (N, k, P)."""
    return pred(h).gather(1, idx[..., None].expand(-1, -1, pred.P))


def predictor_loss(pred, h, idx, labels):
    """Binary cross-entropy (the standard loss for yes/no labels) on the
    chosen experts' pieces."""
    return F.binary_cross_entropy_with_logits(chosen_scores(pred, h, idx),
                                              labels.float())


def recall(scores, labels, thr):
    """Share of the needed pieces that score above thr (= get fetched)."""
    return ((scores > thr) & labels).sum().item() / max(1, labels.sum().item())


def threshold_for_recall(scores, labels, target):
    """The highest threshold whose recall is at least target."""
    s = scores[labels].float().sort().values
    i = int((1 - target) * len(s))
    return torch.nextafter(s[i], torch.tensor(-float("inf"))).item()


class ScoreHist:
    """Pooled threshold without keeping the scores: a histogram of the
    NEEDED pieces' scores (all blocks, all calibration domains). At P = 768
    the calibration half has ~6e9 chosen-piece scores, too many to sort.
    Scores outside [lo, hi] land in the end bins; the threshold is a bin's
    lower edge, so its recall is at least the target (bin width 1e-3)."""

    def __init__(self, lo=-40.0, hi=40.0, bins=80_000, device="cpu"):
        self.lo, self.hi, self.bins = lo, hi, bins
        self.h = torch.zeros(bins, dtype=torch.float64, device=device)

    def add(self, scores, labels):
        s = scores[labels].float().clamp(self.lo, self.hi)
        self.h += torch.histc(s, self.bins, self.lo, self.hi).double()

    def threshold(self, target):
        """Highest bin edge t with (needed scores > t) / needed >= target."""
        above = self.h.flip(0).cumsum(0).flip(0)     # count in bins >= j
        ok = torch.nonzero(above >= target * self.h.sum()).max().item()
        width = (self.hi - self.lo) / self.bins
        # the end bin also holds clamped scores: open it fully
        if ok == 0:
            return -float("inf")
        return self.lo + ok * width - 1e-9
