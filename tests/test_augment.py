import numpy as np
import pytest

from ohmr.data.augment import build_augmenter


def _sample_image(h: int = 128, w: int = 400) -> np.ndarray:
    img = np.ones((h, w), dtype=np.uint8) * 255
    img[60:65, :] = 0   # simulated staff lines
    img[70:75, :] = 0
    img[80:85, :] = 0
    return img


def test_unknown_preset_raises():
    with pytest.raises(ValueError, match="Unknown"):
        build_augmenter(preset="nonexistent")


def test_none_preset_is_identity():
    aug = build_augmenter(preset="none")
    img = _sample_image()
    result = aug(img)
    assert np.array_equal(result, img)


def test_synthetic_pretrain_shape_and_dtype():
    aug = build_augmenter(preset="synthetic_pretrain", seed=0)
    img = _sample_image()
    for _ in range(10):
        result = aug(img)
        assert result.shape == img.shape, f"Shape changed: {result.shape} != {img.shape}"
        assert result.dtype == np.uint8, f"dtype changed: {result.dtype}"


def test_handwritten_finetune_shape_and_dtype():
    aug = build_augmenter(preset="handwritten_finetune", seed=1)
    img = _sample_image()
    result = aug(img)
    assert result.shape == img.shape
    assert result.dtype == np.uint8


def test_augmented_dataset_unchanged_shape():
    """Dataset with augmenter returns same tensor shapes as without."""
    import json
    import torch
    from pathlib import Path

    ds_dir = Path("data/synthetic_v1_test")
    if not ds_dir.exists():
        pytest.skip("data/synthetic_v1_test not found — run generate_dataset.py first")

    from ohmr.data.dataset import SyntheticOMRDataset

    aug = build_augmenter(preset="synthetic_pretrain", seed=42)
    ds_plain = SyntheticOMRDataset(ds_dir)
    ds_aug = SyntheticOMRDataset(ds_dir, augmenter=aug)

    item_plain = ds_plain[0]
    item_aug = ds_aug[0]

    assert item_plain["image"].shape == item_aug["image"].shape
    assert item_aug["image"].dtype == torch.float32
    assert float(item_aug["image"].min()) >= 0.0
    assert float(item_aug["image"].max()) <= 1.0
