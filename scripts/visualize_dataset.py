#!/usr/bin/env python3
"""Visualize 16 random samples from a dataset directory."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", help="Path to the dataset directory")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    with open(dataset_dir / "labels.jsonl") as f:
        all_labels = [json.loads(line) for line in f]

    n = min(16, len(all_labels))
    samples = random.sample(all_labels, n)

    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3 * rows))
    axes = np.array(axes).flatten()

    for ax, entry in zip(axes, samples):
        img = Image.open(dataset_dir / entry["image"])
        ax.imshow(np.array(img), cmap="gray", aspect="auto")
        display = [t for t in entry["tokens"] if t not in ("<sos>", "<eos>", "<pad>")]
        label = " ".join(display[:18])
        if len(display) > 18:
            label += " ..."
        ax.set_title(label, fontsize=6)
        ax.axis("off")

    for ax in axes[n:]:
        ax.axis("off")

    plt.tight_layout()
    out_path = ROOT / "outputs" / "dataset_preview.png"
    out_path.parent.mkdir(exist_ok=True)
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    print(f"Saved preview to {out_path}")


if __name__ == "__main__":
    main()
