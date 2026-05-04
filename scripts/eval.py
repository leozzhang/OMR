"""Evaluate a trained checkpoint on the synthetic dataset.

Usage:
    python scripts/eval.py --ckpt outputs/checkpoints/baseline_v1/best.pt --dataset data/synthetic_v1
    python scripts/eval.py --ckpt outputs/checkpoints/baseline_v1/best.pt --dataset data/synthetic_v1 --n 500
"""

import argparse
import json
import random
from pathlib import Path

import editdistance
import torch
from torch.utils.data import DataLoader, Subset

from ohmr.data.collate import ctc_collate_fn
from ohmr.data.dataset import SyntheticOMRDataset
from ohmr.data.vocab import Vocabulary
from ohmr.inference.decode import greedy_decode, symbol_error_rate
from ohmr.models.crnn import CRNN


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CRNN+CTC OMR checkpoint")
    parser.add_argument("--ckpt", required=True, help="Path to checkpoint .pt file")
    parser.add_argument("--dataset", required=True, help="Dataset directory")
    parser.add_argument("--n", type=int, default=None, help="Evaluate first N samples")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    model_cfg = config["model"]

    vocab = Vocabulary()
    vocab_size = len(vocab)

    model = CRNN(
        vocab_size=vocab_size,
        lstm_hidden=int(model_cfg.get("lstm_hidden", 256)),
        lstm_layers=int(model_cfg.get("lstm_layers", 2)),
        dropout=float(model_cfg.get("dropout", 0.1)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    print(f"Loaded checkpoint from epoch {ckpt.get('epoch', '?')} | val_ser={ckpt.get('val_ser', '?'):.4f}")
    print(f"Device: {device}")

    dataset: torch.utils.data.Dataset = SyntheticOMRDataset(args.dataset, augmenter=None)
    if args.n is not None:
        dataset = Subset(dataset, list(range(min(args.n, len(dataset)))))

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=ctc_collate_fn,
        num_workers=0,
    )

    all_preds: list[list[int]] = []
    all_targets: list[list[int]] = []

    with torch.no_grad():
        for batch in loader:
            images = batch["images"].to(device)
            image_widths = batch["image_widths"].to(device)
            tc_cpu = batch["targets_concat"]
            tl_cpu = batch["target_lengths"]

            input_lengths = model.compute_input_lengths(image_widths)
            logits = model(images)

            preds = greedy_decode(logits.float(), input_lengths, blank_id=Vocabulary.BLANK_ID)
            all_preds.extend(preds)

            offset = 0
            for length in tl_cpu.tolist():
                all_targets.append(tc_cpu[offset : offset + length].tolist())
                offset += length

    metrics = symbol_error_rate(all_preds, all_targets)
    print(f"\nSER:         {metrics['ser']:.4f}")
    print(f"Exact Match: {metrics['exact_match']:.4f}")
    print(f"N samples:   {metrics['n']}")

    # Print 10 random examples
    n = len(all_preds)
    indices = random.sample(range(n), min(10, n))
    print("\n--- 10 random examples (PRED | TARGET) ---")
    for i in indices:
        pred_toks = vocab.decode(all_preds[i]) if all_preds[i] else ["<empty>"]
        tgt_toks = vocab.decode(all_targets[i]) if all_targets[i] else ["<empty>"]
        dist = editdistance.eval(all_preds[i], all_targets[i])
        print(f"  [{i}] edit={dist}")
        print(f"        PRED: {pred_toks}")
        print(f"        TGT:  {tgt_toks}")

    # Save per-sample results
    run_name = config.get("output", {}).get("run_name", "run")
    out_path = Path("outputs") / f"eval_{run_name}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for i, (pred, tgt) in enumerate(zip(all_preds, all_targets)):
            dist = editdistance.eval(pred, tgt)
            f.write(
                json.dumps(
                    {
                        "idx": i,
                        "pred": pred,
                        "target": tgt,
                        "edit_distance": dist,
                        "target_length": len(tgt),
                    }
                )
                + "\n"
            )
    print(f"\nSaved per-sample results to {out_path}")


if __name__ == "__main__":
    main()
