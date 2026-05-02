#!/usr/bin/env python3
"""Visualize augmentation effects: 4 samples × 7 columns (original + 6 augmented)."""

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

from ohmr.data.augment import build_augmenter

N_SAMPLES = 4
N_AUG_COLS = 6  # augmented versions per sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_dir", help="Path to the synthetic dataset directory")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    with open(dataset_dir / "labels.jsonl") as f:
        all_labels = [json.loads(line) for line in f]

    samples = random.sample(all_labels, min(N_SAMPLES, len(all_labels)))
    augment = build_augmenter(preset="synthetic_pretrain")

    n_rows = len(samples)
    n_cols = 1 + N_AUG_COLS

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 2 * n_rows))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    for row_idx, entry in enumerate(samples):
        img_arr = np.array(Image.open(dataset_dir / entry["image"]).convert("L"))

        # Column 0: original
        ax = axes[row_idx, 0]
        ax.imshow(img_arr, cmap="gray", aspect="auto", vmin=0, vmax=255)
        ax.set_ylabel(f"idx {entry['idx']}", fontsize=7, rotation=0, labelpad=40, va="center")
        ax.set_title("original" if row_idx == 0 else "", fontsize=7)
        ax.axis("off")

        # Columns 1–6: augmented
        for col_idx in range(1, n_cols):
            aug_arr = augment(img_arr)
            ax = axes[row_idx, col_idx]
            ax.imshow(aug_arr, cmap="gray", aspect="auto", vmin=0, vmax=255)
            if row_idx == 0:
                ax.set_title(f"aug {col_idx}", fontsize=7)
            ax.axis("off")

    plt.suptitle("synthetic_pretrain augmentations", fontsize=9, y=1.01)
    plt.tight_layout()

    out_path = ROOT / "outputs" / "aug_preview.png"
    out_path.parent.mkdir(exist_ok=True)
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"Saved augmentation preview to {out_path}")


if __name__ == "__main__":
    main()
