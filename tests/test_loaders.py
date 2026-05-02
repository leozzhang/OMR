from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module")
def loader_dataset(tmp_path_factory):
    """Create a tiny 20-sample dataset for loader tests."""
    import json
    import numpy as np
    from PIL import Image

    from ohmr.data.generator import generate_random_sample
    from ohmr.data.kern_tokens import tokens_to_kern
    from ohmr.data.render import render_kern_to_image
    from ohmr.data.vocab import Vocabulary

    out_dir = tmp_path_factory.mktemp("loader_ds")
    img_dir = out_dir / "images"
    img_dir.mkdir()

    rng = np.random.default_rng(77)
    vocab = Vocabulary()
    labels = []
    for i in range(20):
        tokens = generate_random_sample(rng)
        kern = tokens_to_kern(tokens)
        arr = render_kern_to_image(kern)
        Image.fromarray(arr).save(img_dir / f"{i:06d}.png")
        labels.append({
            "idx": i,
            "image": f"images/{i:06d}.png",
            "kern": kern,
            "tokens": tokens,
            "token_ids": vocab.encode(tokens),
        })

    with open(out_dir / "labels.jsonl", "w") as f:
        for entry in labels:
            f.write(json.dumps(entry) + "\n")

    return out_dir


@pytest.fixture(scope="module")
def loaders(loader_dataset):
    from ohmr.data.loaders import build_dataloaders
    from ohmr.data.vocab import Vocabulary

    config = {
        "data": {
            "synthetic_dir": str(loader_dataset),
            "augmentation": {"preset": "synthetic_pretrain"},
            "train_val_split": 0.80,
            "num_workers": 0,
        },
        "training": {"batch_size": 4},
    }
    vocab = Vocabulary()
    return build_dataloaders(config, vocab)


def test_loaders_return_two(loaders):
    train_loader, val_loader = loaders
    assert train_loader is not None
    assert val_loader is not None


def test_train_batch_keys_and_shapes(loaders):
    train_loader, _ = loaders
    batch = next(iter(train_loader))

    assert "images" in batch
    assert "image_widths" in batch
    assert "targets_concat" in batch
    assert "target_lengths" in batch

    B = batch["images"].shape[0]
    assert batch["images"].ndim == 4  # [B, 1, H, W]
    assert batch["images"].shape[1] == 1
    assert batch["images"].dtype == torch.float32

    assert batch["image_widths"].shape == (B,)
    assert batch["image_widths"].dtype == torch.long

    assert batch["targets_concat"].ndim == 1
    assert batch["target_lengths"].shape == (B,)
    assert batch["target_lengths"].dtype == torch.long

    assert batch["targets_concat"].shape[0] == batch["target_lengths"].sum().item()


def test_val_batch_keys_and_shapes(loaders):
    _, val_loader = loaders
    batch = next(iter(val_loader))

    assert "images" in batch
    assert batch["images"].ndim == 4
    assert batch["targets_concat"].shape[0] == batch["target_lengths"].sum().item()
