"""A small two-level causal predictive-coding network.

Design intent (Rao & Ballard 1999 / Friston free-energy style, scaled down):
  - Level 0 (fast, per-frame ~10ms): predicts the next frame's acoustic
    features from its running state PLUS a top-down bias from level 1.
    Produces a bottom-up error e0(t).
  - Level 1 (slow, per-block ~150ms): consumes a precision-weighted summary
    of e0 over the block, updates its own state, and produces a top-down
    prediction fed back down to level 0 for the NEXT block only (causal —
    never uses anything from the block it's currently summarizing to bias
    that same block).
  - Precision weighting: e0 is scaled by an exponential-moving-average
    running estimate of its own inverse standard deviation before being
    passed up to level 1, so noisy/unreliable frames contribute less.

This is trained SELF-SUPERVISED (next-frame / next-block prediction, no
hold/eot labels used at all) on every frame of every turn in a given set of
turns. Because it never touches labels, and because at inference we only
ever run it forward causally up to a given pause's `pause_start`, this
respects the task's causality rule the same way `train.py`'s use of the
(future-derived) hold/eot label to fit a classifier does — the label/future
information shapes what we build offline; at prediction time for a given
pause, only audio strictly before pause_start is ever fed into the frozen
network.
"""
import numpy as np
import torch
import torch.nn as nn

BLOCK_FRAMES = 8  # ~ 8*10ms = 80ms per level-1 block
INPUT_DIM = 3      # [energy_db (normalized), f0 (normalized, 0 if unvoiced), voiced_flag]
H0 = 8
H1 = 8


class PCNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru0 = nn.GRUCell(INPUT_DIM, H0)
        self.pred0 = nn.Linear(H0, INPUT_DIM)
        self.topdown_in = nn.Linear(H1, H0)  # bias added to h0 before predicting

        self.gru1 = nn.GRUCell(INPUT_DIM, H1)  # input: precision-weighted block error summary
        self.pred1 = nn.Linear(H1, INPUT_DIM)  # predicts next block's error summary

        # running precision (inverse std) estimate for e0, EMA updated outside autograd
        self.register_buffer('e0_run_mean', torch.zeros(INPUT_DIM))
        self.register_buffer('e0_run_var', torch.ones(INPUT_DIM))

    def forward_sequence(self, x, train_mode=True, ema_decay=0.98):
        """x: (T, INPUT_DIM) tensor for ONE turn, in order.
        Returns: total self-supervised loss (if train_mode), and per-frame
        diagnostics (e0 magnitude, precision-weighted e0, h1 norm) always."""
        T = x.shape[0]
        h0 = torch.zeros(H0)
        h1 = torch.zeros(H1)
        topdown = torch.zeros(H0)

        loss0_total = torch.tensor(0.0)
        loss1_total = torch.tensor(0.0)
        n0 = n1 = 0

        block_errs = []  # precision-weighted e0 within current block
        diag_e0 = []
        diag_e0_precisionw = []
        diag_h1norm = []

        pending_block_summary = None  # z1 for current block, to compare vs level-1 prediction made at PREVIOUS block boundary
        prev_block_pred1 = None

        for t in range(T - 1):
            xt = x[t]
            # level 0: predict xt+1 using h0 (biased by topdown from previous block)
            pred0 = self.pred0(h0 + topdown)
            target0 = x[t + 1]
            e0 = target0 - pred0
            loss0_total = loss0_total + (e0 ** 2).mean()
            n0 += 1

            # precision weighting (no-grad running stats, detached)
            with torch.no_grad():
                e0_np = e0.detach()
                self.e0_run_mean.mul_(ema_decay).add_(e0_np, alpha=1 - ema_decay)
                self.e0_run_var.mul_(ema_decay).add_((e0_np - self.e0_run_mean) ** 2, alpha=1 - ema_decay)
                precision = 1.0 / (torch.sqrt(self.e0_run_var) + 1e-3)
            e0_weighted = e0.detach() * precision

            diag_e0.append(float(e0.detach().abs().mean()))
            diag_e0_precisionw.append(float(e0_weighted.abs().mean()))
            block_errs.append(e0_weighted)

            # update level-0 state AFTER observing the real xt+1
            h0 = self.gru0(target0.unsqueeze(0), h0.unsqueeze(0)).squeeze(0)

            # end of a block -> update level 1
            if (t + 1) % BLOCK_FRAMES == 0 or t == T - 2:
                z1 = torch.stack(block_errs).mean(dim=0)  # precision-weighted mean error this block
                block_errs = []

                # level-1 predicted this block's z1 BEFORE seeing it (from previous step) -> loss
                if prev_block_pred1 is not None:
                    loss1_total = loss1_total + ((z1 - prev_block_pred1) ** 2).mean()
                    n1 += 1

                h1 = self.gru1(z1.unsqueeze(0), h1.unsqueeze(0)).squeeze(0)
                diag_h1norm.append(float(h1.detach().norm()))

                # level-1 top-down prediction for NEXT block (causal: only affects future frames)
                prev_block_pred1 = self.pred1(h1)
                topdown = self.topdown_in(h1)

        diagnostics = {
            'e0_mean': float(np.mean(diag_e0)) if diag_e0 else 0.0,
            'e0_last': float(np.mean(diag_e0[-8:])) if len(diag_e0) >= 8 else (float(np.mean(diag_e0)) if diag_e0 else 0.0),
            'e0_precisionw_mean': float(np.mean(diag_e0_precisionw)) if diag_e0_precisionw else 0.0,
            'e0_precisionw_last': float(np.mean(diag_e0_precisionw[-8:])) if len(diag_e0_precisionw) >= 8 else (float(np.mean(diag_e0_precisionw)) if diag_e0_precisionw else 0.0),
            'e0_trend': (float(np.mean(diag_e0_precisionw[-8:])) - float(np.mean(diag_e0_precisionw[:8])))
                        if len(diag_e0_precisionw) >= 16 else 0.0,
            'h1_norm_last': diag_h1norm[-1] if diag_h1norm else 0.0,
        }

        total_loss = (loss0_total / max(n0, 1)) + (loss1_total / max(n1, 1))
        return total_loss, diagnostics

    def encode_causal(self, x):
        """Run forward WITHOUT training, up to and including all frames in x
        (x should already be sliced to end exactly at pause_start by the
        caller). Returns diagnostic summary features for use downstream."""
        with torch.no_grad():
            _, diag = self.forward_sequence(x, train_mode=False)
        return diag
