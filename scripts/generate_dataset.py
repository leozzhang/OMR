#!/usr/bin/env python3
"""Generate a synthetic OMR dataset of image + label pairs."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import Image
from tqdm import tqdm

from ohmr.data.generator import generate_random_sample
from ohmr.data.kern_tokens import tokens_to_kern
from ohmr.data.render import render_kern_to_image
from ohmr.data.vocab import Vocabulary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic OMR dataset")
    parser.add_argument("--n_samples", type=int, default=5000)
    parser.add_argument("--out_dir", type=str, default="data/synthetic_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    vocab = Vocabulary()

    skipped = 0
    labels: list[dict] = []

    for i in tqdm(range(args.n_samples), desc="Generating"):
        try:
            tokens = generate_random_sample(rng)
            kern = tokens_to_kern(tokens)
            img_arr = render_kern_to_image(kern)
            token_ids = vocab.encode(tokens)

            img_path = img_dir / f"{i:06d}.png"
            Image.fromarray(img_arr).save(img_path)

            labels.append({
                "idx": i,
                "image": f"images/{i:06d}.png",
                "kern": kern,
                "tokens": tokens,
                "token_ids": token_ids,
            })
        except Exception as e:
            print(f"\n[skip] sample {i}: {e}", file=sys.stderr)
            skipped += 1

    with open(out_dir / "labels.jsonl", "w") as f:
        for entry in labels:
            f.write(json.dumps(entry) + "\n")

    with open(out_dir / "vocab.json", "w") as f:
        json.dump(vocab.token_to_id, f, indent=2)

    meta = {
        "n_samples": args.n_samples,
        "seed": args.seed,
        "vocab_size": len(vocab),
        "skipped": skipped,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nDone. Generated {len(labels)}, skipped {skipped}/{args.n_samples}.")


if __name__ == "__main__":
    main()
