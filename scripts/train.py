"""Training entry point.

Usage:
    python scripts/train.py --config configs/train_baseline.yaml
    python scripts/train.py --config configs/train_baseline.yaml --smoke
"""

import argparse

from ohmr.training.trainer import Trainer
from ohmr.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CRNN+CTC OMR model")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke test: 2 epochs, 200 samples per split",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to checkpoint to resume from (e.g. outputs/checkpoints/baseline_v1/last.pt)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    trainer = Trainer(config, smoke=args.smoke, resume_from=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
