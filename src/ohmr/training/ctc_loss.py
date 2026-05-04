"""Thin wrapper around nn.CTCLoss that applies log-softmax internally."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CTCLossModule(nn.Module):
    def __init__(self, blank_id: int, zero_infinity: bool = True) -> None:
        super().__init__()
        self.ctc = nn.CTCLoss(blank=blank_id, reduction="mean", zero_infinity=zero_infinity)

    def forward(
        self,
        logits: torch.Tensor,
        targets_concat: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute CTC loss.

        Args:
            logits: [T, B, C] raw logits (NOT log-softmax).
            targets_concat: [sum_L] concatenated target token ids.
            input_lengths: [B] number of valid time steps per sample.
            target_lengths: [B] number of target tokens per sample.

        Returns:
            Scalar mean CTC loss.
        """
        log_probs = F.log_softmax(logits, dim=-1)
        return self.ctc(log_probs, targets_concat, input_lengths, target_lengths)
