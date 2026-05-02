import json

import numpy as np
import pytest
import torch
from PIL import Image


@pytest.fixture(scope="session")
def small_dataset(tmp_path_factory):
    """Build a 10-sample dataset in a temp directory."""
    from ohmr.data.generator import generate_random_sample
    from ohmr.data.kern_tokens import tokens_to_kern
    from ohmr.data.render import render_kern_to_image
    from ohmr.data.vocab import Vocabulary

    out_dir = tmp_path_factory.mktemp("synth_ds")
    img_dir = out_dir / "images"
    img_dir.mkdir()

    rng = np.random.default_rng(99)
    vocab = Vocabulary()
    labels = []

    for i in range(10):
        tokens = generate_random_sample(rng)
        kern = tokens_to_kern(tokens)
        arr = render_kern_to_image(kern)
        token_ids = vocab.encode(tokens)

        img_path = img_dir / f"{i:06d}.png"
        Image.fromarray(arr).save(img_path)
        labels.append({
            "idx": i,
            "image": f"images/{i:06d}.png",
            "kern": kern,
            "tokens": tokens,
            "token_ids": token_ids,
        })

    with open(out_dir / "labels.jsonl", "w") as f:
        for entry in labels:
            f.write(json.dumps(entry) + "\n")

    return out_dir


def test_dataset_len(small_dataset):
    from ohmr.data.dataset import SyntheticOMRDataset
    ds = SyntheticOMRDataset(small_dataset)
    assert len(ds) == 10


def test_dataset_item_types_and_shapes(small_dataset):
    from ohmr.data.dataset import SyntheticOMRDataset
    ds = SyntheticOMRDataset(small_dataset)

    for i in range(len(ds)):
        item = ds[i]

        img = item["image"]
        assert isinstance(img, torch.Tensor), f"item {i}: image not a Tensor"
        assert img.ndim == 3 and img.shape[0] == 1, f"item {i}: expected [1,H,W], got {img.shape}"
        assert img.dtype == torch.float32
        assert float(img.min()) >= 0.0 and float(img.max()) <= 1.0

        target = item["target"]
        assert isinstance(target, torch.Tensor)
        assert target.dtype == torch.long
        assert len(target) == item["target_length"]
        assert item["image_width"] == img.shape[2]
