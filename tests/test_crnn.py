"""Tests for CRNN model."""

import torch

from ohmr.models.crnn import CRNN


def test_crnn_forward_shape():
    model = CRNN(vocab_size=377)
    model.eval()
    x = torch.zeros(2, 1, 128, 200)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (50, 2, 377), f"Expected (50, 2, 377), got {out.shape}"


def test_compute_input_lengths():
    model = CRNN(vocab_size=377)
    widths = torch.tensor([200, 160])
    lengths = model.compute_input_lengths(widths)
    assert lengths.tolist() == [50, 40], f"Expected [50, 40], got {lengths.tolist()}"


def test_compute_input_lengths_clamp():
    model = CRNN(vocab_size=377)
    widths = torch.tensor([3, 1, 0])
    lengths = model.compute_input_lengths(widths)
    assert all(l >= 1 for l in lengths.tolist()), f"All lengths should be >= 1, got {lengths.tolist()}"


def test_width_downsample_attribute():
    model = CRNN(vocab_size=10)
    assert model.width_downsample == 4


def test_crnn_no_log_softmax():
    """Output should be raw logits (not log-softmax)."""
    model = CRNN(vocab_size=377)
    model.eval()
    x = torch.zeros(1, 1, 128, 200)
    with torch.no_grad():
        out = model(x)
    # Raw logits can be positive; log-softmax outputs are always <= 0
    assert out.max().item() > 0, "Expected positive raw logits, not log-softmax output"
