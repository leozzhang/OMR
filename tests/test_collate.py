import torch

from ohmr.data.collate import ctc_collate_fn
from ohmr.data.vocab import Vocabulary

_SOS = Vocabulary.SOS_ID
_EOS = Vocabulary.EOS_ID


def _make_item(
    height: int,
    width: int,
    content_ids: list[int],
) -> dict:
    """Build a fake dataset item with the given image size and token content."""
    image = torch.ones(1, height, width, dtype=torch.float32)
    token_ids = [_SOS] + content_ids + [_EOS]
    target = torch.tensor(token_ids, dtype=torch.long)
    return {
        "image": image,
        "target": target,
        "target_length": len(token_ids),
        "image_width": width,
    }


def test_ctc_collate_basic():
    batch = [
        _make_item(128, 300, [10, 11, 12, 13]),        # 4 content tokens
        _make_item(128, 450, [20, 21, 22]),             # 3 content tokens
        _make_item(128, 200, [30, 31, 32, 33, 34]),     # 5 content tokens
        _make_item(128, 380, [40, 41]),                 # 2 content tokens
    ]

    out = ctc_collate_fn(batch)

    B = 4
    W_max = 450

    # images: [B, 1, H, W_max]
    assert out["images"].shape == (B, 1, 128, W_max)
    assert out["images"].dtype == torch.float32

    # padding is white (1.0)
    # item 2 has width 200, padded to 450 → last 250 cols should be 1.0
    assert (out["images"][2, 0, :, 200:] == 1.0).all()

    # image_widths
    assert out["image_widths"].tolist() == [300, 450, 200, 380]
    assert out["image_widths"].dtype == torch.long

    # target_lengths (SOS/EOS stripped)
    assert out["target_lengths"].tolist() == [4, 3, 5, 2]
    assert out["target_lengths"].dtype == torch.long

    # targets_concat
    total_len = 4 + 3 + 5 + 2
    assert out["targets_concat"].shape == (total_len,)
    assert out["targets_concat"].dtype == torch.long

    # sanity check
    assert out["targets_concat"].shape[0] == out["target_lengths"].sum().item()

    # SOS and EOS must not appear in targets_concat
    assert _SOS not in out["targets_concat"].tolist()
    assert _EOS not in out["targets_concat"].tolist()


def test_ctc_collate_concat_order():
    """Verify concatenation order matches items in the batch."""
    ids_a = [5, 6, 7]
    ids_b = [8, 9]
    batch = [_make_item(128, 300, ids_a), _make_item(128, 200, ids_b)]
    out = ctc_collate_fn(batch)
    assert out["targets_concat"].tolist() == ids_a + ids_b
