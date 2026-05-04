"""CTC greedy decoder and symbol error rate metric."""

from __future__ import annotations

import editdistance
import torch


def greedy_decode(
    logits: torch.Tensor,
    input_lengths: torch.Tensor,
    blank_id: int,
) -> list[list[int]]:
    """Greedy CTC decode: argmax → collapse duplicates → remove blanks.

    Args:
        logits: [T, B, C] raw logits or log-probs (argmax is identical).
        input_lengths: [B] valid time steps per sample.
        blank_id: token id to discard after collapsing.

    Returns:
        List of B decoded int-id sequences.
    """
    argmax = logits.argmax(dim=-1)  # [T, B]
    B = logits.shape[1]
    results: list[list[int]] = []

    for b in range(B):
        T_b = int(input_lengths[b].item())
        seq = argmax[:T_b, b].tolist()

        # Collapse consecutive duplicates
        collapsed: list[int] = []
        prev: int | None = None
        for tok in seq:
            if tok != prev:
                collapsed.append(tok)
            prev = tok

        results.append([tok for tok in collapsed if tok != blank_id])

    return results


def symbol_error_rate(
    predictions: list[list[int]],
    targets: list[list[int]],
) -> dict:
    """Compute symbol error rate and exact-match fraction.

    Returns:
        {"ser": float, "exact_match": float, "n": int}
    """
    total_edits = 0
    total_len = 0
    exact = 0

    for pred, tgt in zip(predictions, targets):
        dist = editdistance.eval(pred, tgt)
        total_edits += dist
        total_len += len(tgt)
        if dist == 0:
            exact += 1

    n = len(predictions)
    return {
        "ser": total_edits / total_len if total_len > 0 else 0.0,
        "exact_match": exact / n if n > 0 else 0.0,
        "n": n,
    }
