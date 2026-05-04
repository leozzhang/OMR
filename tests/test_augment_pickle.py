"""Test that Augmenter is picklable (required for Windows DataLoader workers)."""

import pickle

import numpy as np

from ohmr.data.augment import Augmenter, build_augmenter


def _round_trip(preset: str) -> Augmenter:
    aug = Augmenter(preset=preset, seed=42)
    data = pickle.dumps(aug)
    return pickle.loads(data)


def test_augmenter_pickle_synthetic_pretrain():
    aug = _round_trip("synthetic_pretrain")
    img = np.full((64, 256), 200, dtype=np.uint8)
    out = aug(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8


def test_augmenter_pickle_handwritten_finetune():
    aug = _round_trip("handwritten_finetune")
    img = np.full((64, 256), 200, dtype=np.uint8)
    out = aug(img)
    assert out.shape == img.shape


def test_augmenter_pickle_none():
    aug = _round_trip("none")
    img = np.full((64, 256), 200, dtype=np.uint8)
    out = aug(img)
    assert np.array_equal(out, img)


def test_build_augmenter_returns_augmenter():
    aug = build_augmenter("synthetic_pretrain")
    assert isinstance(aug, Augmenter)
    # Must be picklable
    pickle.dumps(aug)


def test_augmenter_getstate_is_small():
    aug = Augmenter("synthetic_pretrain", seed=7)
    state = aug.__getstate__()
    assert state == {"preset": "synthetic_pretrain", "seed": 7}
