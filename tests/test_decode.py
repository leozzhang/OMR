"""Tests for CTC greedy decoder and SER metric."""

import pytest
import torch

from ohmr.inference.decode import greedy_decode, symbol_error_rate

BLANK = 3


def _logits_from_sequence(sequence: list[int], C: int) -> torch.Tensor:
    """Build [T, 1, C] logits where argmax matches sequence exactly."""
    T = len(sequence)
    logits = torch.full((T, 1, C), -1e6)
    for t, tok in enumerate(sequence):
        logits[t, 0, tok] = 0.0
    return logits


def test_greedy_decode_basic():
    sequence = [BLANK, 5, 5, BLANK, 8, 8, 8, BLANK]
    logits = _logits_from_sequence(sequence, C=20)
    input_lengths = torch.tensor([len(sequence)])

    result = greedy_decode(logits, input_lengths, blank_id=BLANK)
    assert result == [[5, 8]], f"Expected [[5, 8]], got {result}"


def test_greedy_decode_all_blank():
    sequence = [BLANK, BLANK, BLANK]
    logits = _logits_from_sequence(sequence, C=10)
    input_lengths = torch.tensor([3])

    result = greedy_decode(logits, input_lengths, blank_id=BLANK)
    assert result == [[]]


def test_greedy_decode_no_blank():
    sequence = [5, 6, 7]
    logits = _logits_from_sequence(sequence, C=20)
    input_lengths = torch.tensor([3])

    result = greedy_decode(logits, input_lengths, blank_id=BLANK)
    assert result == [[5, 6, 7]]


def test_greedy_decode_respects_input_lengths():
    # Sequence has 8 tokens but we only use 5
    sequence = [5, 5, BLANK, 8, 9, 10, 10, 11]
    logits = _logits_from_sequence(sequence, C=20)
    input_lengths = torch.tensor([5])  # Only first 5: [5, 5, blank, 8, 9]

    result = greedy_decode(logits, input_lengths, blank_id=BLANK)
    assert result == [[5, 8, 9]]


def test_greedy_decode_batch():
    seq_a = [BLANK, 5, 5, BLANK, 8, 8, 8, BLANK]
    seq_b = [4, 4, BLANK, 7]
    C = 20
    T = max(len(seq_a), len(seq_b))

    logits_a = _logits_from_sequence(seq_a, C)
    logits_b = _logits_from_sequence(seq_b, C)

    # Pad logits_b to same T with blanks
    pad = torch.full((T - len(seq_b), 1, C), -1e6)
    pad[:, :, BLANK] = 0.0
    logits_b_padded = torch.cat([logits_b, pad], dim=0)

    logits = torch.cat([logits_a, logits_b_padded], dim=1)
    input_lengths = torch.tensor([len(seq_a), len(seq_b)])

    result = greedy_decode(logits, input_lengths, blank_id=BLANK)
    assert result[0] == [5, 8]
    assert result[1] == [4, 7]


def test_ser_perfect():
    preds = [[1, 2, 3], [4, 5, 6]]
    targets = [[1, 2, 3], [4, 5, 6]]
    m = symbol_error_rate(preds, targets)
    assert m["ser"] == pytest.approx(0.0)
    assert m["exact_match"] == pytest.approx(1.0)
    assert m["n"] == 2


def test_ser_partial():
    preds = [[1, 2, 3], [4, 5, 7]]   # Second has 1 substitution
    targets = [[1, 2, 3], [4, 5, 6]]
    m = symbol_error_rate(preds, targets)
    # 1 edit over 6 total target tokens
    assert m["ser"] == pytest.approx(1.0 / 6.0)
    assert m["exact_match"] == pytest.approx(0.5)
    assert m["n"] == 2


def test_ser_empty_prediction():
    preds = [[]]
    targets = [[1, 2, 3]]
    m = symbol_error_rate(preds, targets)
    assert m["ser"] == pytest.approx(1.0)  # 3 deletions / 3 tokens
    assert m["exact_match"] == pytest.approx(0.0)
