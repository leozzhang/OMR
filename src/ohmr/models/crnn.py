"""CRNN model for CTC-based OMR."""

from __future__ import annotations

import torch
import torch.nn as nn


class CRNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.width_downsample = 4

        self.cnn = nn.Sequential(
            # Block 1: [B, 1, 128, W] -> [B, 64, 64, W/2]
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 2: [B, 64, 64, W/2] -> [B, 128, 32, W/4]
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # Block 3: [B, 128, 32, W/4] -> [B, 256, 16, W/4]
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            # Block 4: [B, 256, 16, W/4] -> [B, 512, 8, W/4]
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
        )
        # Collapse height to 1, preserve width
        self.pool = nn.AdaptiveAvgPool2d((1, None))

        lstm_dropout = dropout if lstm_layers > 1 else 0.0
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            dropout=lstm_dropout,
            batch_first=False,
        )
        self.fc = nn.Linear(lstm_hidden * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: [B, 1, H, W] images.

        Returns:
            Raw logits [T, B, vocab_size] where T = W // width_downsample.
        """
        x = self.cnn(x)          # [B, 512, 8, W']
        x = self.pool(x)          # [B, 512, 1, W']
        x = x.squeeze(2)          # [B, 512, W']
        x = x.permute(2, 0, 1)   # [W', B, 512]
        x, _ = self.rnn(x)        # [W', B, 2*hidden]
        x = self.fc(x)             # [W', B, vocab_size]
        return x

    def compute_input_lengths(self, image_widths: torch.Tensor) -> torch.Tensor:
        """Convert pixel widths to CTC time-step lengths."""
        return (image_widths // self.width_downsample).clamp(min=1)
