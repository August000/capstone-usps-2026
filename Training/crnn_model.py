"""SpectrogramCRNN model definition.

Kept separate from ``train_bearing_crnn.py`` so the Pi inference path can load
the same architecture without dragging the training script's pandas / sklearn
dependencies. Mirror of ``RPi5/Inference/crnn_model.py``: the two files must
stay byte-identical so a checkpoint trained here loads on the Pi.
"""

from __future__ import annotations

import torch
import torch.nn as nn

NUM_AXES = 2
NUM_CLASSES = 4


class SpectrogramCRNN(nn.Module):
    """2D conv front-end on (T, F) spectrograms -> BiLSTM along time -> classifier.

    The conv stack downsamples only the frequency axis (MaxPool kernel (1, 2))
    so the LSTM sees a faithful time sequence. After conv we mean-pool over
    frequency to produce one feature vector per time step.
    """

    def __init__(
        self,
        in_channels: int = NUM_AXES,
        num_classes: int = NUM_CLASSES,
        conv_channels: tuple[int, ...] = (32, 64, 128),
        lstm_hidden: int = 64,
        lstm_layers: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()

        layers: list[nn.Module] = []
        prev = in_channels
        for ch in conv_channels:
            layers += [
                nn.Conv2d(prev, ch, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=(1, 2)),
            ]
            prev = ch
        self.conv = nn.Sequential(*layers)

        self.lstm = nn.LSTM(
            input_size=prev,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x)
        z = z.mean(dim=-1)
        z = z.transpose(1, 2)
        out, _ = self.lstm(z)
        pooled = out.mean(dim=1)
        return self.head(pooled)
