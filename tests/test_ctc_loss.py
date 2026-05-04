"""Tests for CTCLossModule."""

import torch

from ohmr.training.ctc_loss import CTCLossModule

BLANK_ID = 3
VOCAB_SIZE = 377


def test_ctc_loss_finite_and_positive():
    T, B, C = 50, 4, VOCAB_SIZE
    logits = torch.randn(T, B, C)
    target_lengths = torch.tensor([8, 10, 6, 9])
    targets_concat = torch.randint(4, C, (target_lengths.sum().item(),))
    input_lengths = torch.full((B,), T)

    loss_fn = CTCLossModule(blank_id=BLANK_ID)
    loss = loss_fn(logits, targets_concat, input_lengths, target_lengths)

    assert torch.isfinite(loss), f"Loss is not finite: {loss.item()}"
    assert loss.item() > 0, f"Loss should be positive, got {loss.item()}"


def test_ctc_loss_scalar():
    T, B, C = 30, 2, VOCAB_SIZE
    logits = torch.randn(T, B, C)
    target_lengths = torch.tensor([5, 7])
    targets_concat = torch.randint(4, C, (target_lengths.sum().item(),))
    input_lengths = torch.full((B,), T)

    loss_fn = CTCLossModule(blank_id=BLANK_ID)
    loss = loss_fn(logits, targets_concat, input_lengths, target_lengths)

    assert loss.shape == (), f"Expected scalar loss, got shape {loss.shape}"


def test_ctc_loss_zero_infinity():
    """zero_infinity=True should handle impossible sequences without NaN."""
    T, B, C = 5, 2, VOCAB_SIZE
    logits = torch.randn(T, B, C)
    # Target longer than input — would be inf without zero_infinity
    target_lengths = torch.tensor([6, 6])
    targets_concat = torch.randint(4, C, (target_lengths.sum().item(),))
    input_lengths = torch.full((B,), T)

    loss_fn = CTCLossModule(blank_id=BLANK_ID, zero_infinity=True)
    loss = loss_fn(logits, targets_concat, input_lengths, target_lengths)

    assert torch.isfinite(loss), f"Loss should not be NaN/inf with zero_infinity=True: {loss.item()}"
