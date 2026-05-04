"""CRNN+CTC training loop."""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from ohmr.data.augment import build_augmenter
from ohmr.data.collate import ctc_collate_fn
from ohmr.data.dataset import SyntheticOMRDataset
from ohmr.data.vocab import Vocabulary
from ohmr.inference.decode import greedy_decode, symbol_error_rate
from ohmr.models.crnn import CRNN
from ohmr.training.ctc_loss import CTCLossModule

_SPLIT_SEED = 12345


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _log(msg: str) -> None:
    print(msg, flush=True)


def _make_dataloaders(config: dict, smoke: bool = False) -> tuple[DataLoader, DataLoader]:
    data_cfg = config["data"]
    dataset_dir = data_cfg["synthetic_dir"]
    aug_preset = data_cfg.get("augmentation", {}).get("preset", "synthetic_pretrain")
    train_frac = float(data_cfg.get("train_val_split", 0.95))
    num_workers = int(data_cfg.get("num_workers", 0))
    batch_size = int(data_cfg.get("batch_size", 32))

    augmenter = build_augmenter(preset=aug_preset)
    full_train_ds = SyntheticOMRDataset(dataset_dir, augmenter=augmenter)
    full_val_ds = SyntheticOMRDataset(dataset_dir, augmenter=None)

    n_total = len(full_train_ds)
    n_train = int(n_total * train_frac)
    n_val = n_total - n_train

    gen = torch.Generator().manual_seed(_SPLIT_SEED)
    train_split, val_split = torch.utils.data.random_split(
        range(n_total), [n_train, n_val], generator=gen
    )
    train_idx = list(train_split)
    val_idx = list(val_split)

    if smoke:
        train_idx = train_idx[:200]
        val_idx = val_idx[:200]
        num_workers = 0

    train_ds = Subset(full_train_ds, train_idx)
    val_ds = Subset(full_val_ds, val_idx)

    persistent = num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=ctc_collate_fn,
        num_workers=num_workers,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=ctc_collate_fn,
        num_workers=num_workers,
        persistent_workers=persistent,
    )
    return train_loader, val_loader


class Trainer:
    def __init__(
        self,
        config: dict,
        smoke: bool = False,
        resume_from: str | None = None,
    ) -> None:
        self.config = config
        tr_cfg = config["training"]
        out_cfg = config["output"]
        data_cfg = config["data"]

        if smoke:
            tr_cfg["epochs"] = 2

        _set_seed(int(tr_cfg.get("seed", 42)))
        torch.backends.cudnn.benchmark = True

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _log(f"Device: {self.device}")

        self.vocab = Vocabulary()
        vocab_size = len(self.vocab)

        self.train_loader, self.val_loader = _make_dataloaders(config, smoke=smoke)
        steps_per_epoch = len(self.train_loader)
        epochs = int(tr_cfg["epochs"])
        total_steps = epochs * steps_per_epoch

        self.model = CRNN(
            vocab_size=vocab_size,
            lstm_hidden=int(config["model"].get("lstm_hidden", 256)),
            lstm_layers=int(config["model"].get("lstm_layers", 2)),
            dropout=float(config["model"].get("dropout", 0.1)),
        ).to(self.device)

        self.criterion = CTCLossModule(blank_id=Vocabulary.BLANK_ID)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(tr_cfg["lr"]),
            weight_decay=float(tr_cfg.get("weight_decay", 1e-4)),
        )

        warmup_steps = int(tr_cfg.get("warmup_steps", 500))

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

        use_amp = bool(tr_cfg.get("use_amp", True)) and self.device.type == "cuda"
        self.use_amp = use_amp
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        run_name = out_cfg["run_name"]
        tb_dir = Path(out_cfg["tb_dir"]) / run_name
        tb_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(tb_dir))

        self.ckpt_dir = Path(out_cfg["ckpt_dir"]) / run_name
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.epochs = epochs
        self.steps_per_epoch = steps_per_epoch
        self.grad_clip = float(tr_cfg.get("grad_clip", 1.0))
        self.log_every = int(tr_cfg.get("log_every_steps", 50))
        self.val_every = int(tr_cfg.get("val_every_epochs", 1))
        self.global_step = 0
        self.start_epoch = 1
        self.best_val_ser = float("inf")
        self.vocab_path = str(Path(data_cfg["synthetic_dir"]) / "vocab.json")
        self.run_name = run_name

        if resume_from is not None:
            self._load_checkpoint(resume_from)

        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        _log(
            f"Model params: {n_params:,} | "
            f"train batches: {steps_per_epoch} | "
            f"total steps: {total_steps} | "
            f"warmup: {warmup_steps} | "
            f"start_epoch: {self.start_epoch}"
        )

    def _load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        resumed_epoch = int(ckpt["epoch"])
        self.start_epoch = resumed_epoch + 1
        self.global_step = resumed_epoch * self.steps_per_epoch
        self.best_val_ser = float(ckpt.get("val_ser", float("inf")))

        # Load best_val_ser from best.pt if it exists alongside last.pt
        best_pt = Path(path).parent / "best.pt"
        if best_pt.exists() and path != str(best_pt):
            best_ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
            self.best_val_ser = float(best_ckpt.get("val_ser", self.best_val_ser))

        _log(f"Resumed from {path} | epoch {resumed_epoch} | best_val_ser={self.best_val_ser:.4f}")

    def train(self) -> None:
        for epoch in range(self.start_epoch, self.epochs + 1):
            train_loss = self._train_epoch(epoch)

            if epoch % self.val_every == 0:
                val_loss, val_ser, val_em = self._val_epoch(epoch)
                is_best = val_ser < self.best_val_ser
                if is_best:
                    self.best_val_ser = val_ser
                self._save_checkpoint(epoch, val_ser, val_loss, is_best)

                lr = self.scheduler.get_last_lr()[0]
                _log(
                    f"Epoch {epoch:03d} | "
                    f"train_loss={train_loss:.4f} | "
                    f"val_loss={val_loss:.4f} | "
                    f"val_ser={val_ser:.4f} | "
                    f"val_em={val_em:.4f} | "
                    f"best_ser={self.best_val_ser:.4f} | "
                    f"lr={lr:.2e}"
                )

        self.writer.close()

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in self.train_loader:
            images = batch["images"].to(self.device)
            image_widths = batch["image_widths"].to(self.device)
            targets_concat = batch["targets_concat"].to(self.device)
            target_lengths = batch["target_lengths"].to(self.device)
            input_lengths = self.model.compute_input_lengths(image_widths)

            self.optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda", enabled=self.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, targets_concat, input_lengths, target_lengths)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            loss_val = loss.item()
            total_loss += loss_val
            n_batches += 1
            self.global_step += 1

            if self.global_step % self.log_every == 0:
                lr = self.scheduler.get_last_lr()[0]
                self.writer.add_scalar("train/loss", loss_val, self.global_step)
                self.writer.add_scalar("train/lr", lr, self.global_step)
                _log(f"  [epoch {epoch}] step={self.global_step} loss={loss_val:.4f} lr={lr:.2e}")

        return total_loss / max(n_batches, 1)

    def _val_epoch(self, epoch: int) -> tuple[float, float, float]:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        all_preds: list[list[int]] = []
        all_targets: list[list[int]] = []

        with torch.no_grad():
            for batch in self.val_loader:
                images = batch["images"].to(self.device)
                image_widths = batch["image_widths"].to(self.device)
                targets_concat_dev = batch["targets_concat"].to(self.device)
                target_lengths_dev = batch["target_lengths"].to(self.device)
                tc_cpu = batch["targets_concat"]
                tl_cpu = batch["target_lengths"]

                input_lengths = self.model.compute_input_lengths(image_widths)

                with torch.amp.autocast(device_type="cuda", enabled=self.use_amp):
                    logits = self.model(images)
                    loss = self.criterion(
                        logits, targets_concat_dev, input_lengths, target_lengths_dev
                    )

                total_loss += loss.item()
                n_batches += 1

                preds = greedy_decode(logits.float(), input_lengths, blank_id=Vocabulary.BLANK_ID)
                all_preds.extend(preds)

                offset = 0
                for length in tl_cpu.tolist():
                    all_targets.append(tc_cpu[offset : offset + length].tolist())
                    offset += length

        val_loss = total_loss / max(n_batches, 1)
        metrics = symbol_error_rate(all_preds, all_targets)

        self.writer.add_scalar("val/loss", val_loss, epoch)
        self.writer.add_scalar("val/ser", metrics["ser"], epoch)
        self.writer.add_scalar("val/exact_match", metrics["exact_match"], epoch)

        return val_loss, metrics["ser"], metrics["exact_match"]

    def _save_checkpoint(
        self, epoch: int, val_ser: float, val_loss: float, is_best: bool
    ) -> None:
        ckpt = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "epoch": epoch,
            "val_ser": val_ser,
            "val_loss": val_loss,
            "config": self.config,
            "vocab_path": self.vocab_path,
        }
        torch.save(ckpt, self.ckpt_dir / "last.pt")
        if is_best:
            torch.save(ckpt, self.ckpt_dir / "best.pt")
