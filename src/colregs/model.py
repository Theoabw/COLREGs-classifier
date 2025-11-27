"""Model definitions shared by training and inference."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio
from torchvision.models import ResNet18_Weights, resnet18

from .config import TARGET_SAMPLE_RATE


class AudioResNet(nn.Module):
    """
    ResNet-18 based model for audio classification.
    Includes on-device MelSpectrogram computation for GPU acceleration.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()

        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=TARGET_SAMPLE_RATE,
            n_mels=64,
            n_fft=1024,
            hop_length=512,
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

        self.aug = nn.Sequential(
            torchaudio.transforms.FrequencyMasking(freq_mask_param=15),
            torchaudio.transforms.TimeMasking(time_mask_param=35),
        )

        self.resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        original_conv1 = self.resnet.conv1
        self.resnet.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        with torch.no_grad():
            self.resnet.conv1.weight.data = original_conv1.weight.data.sum(dim=1, keepdim=True)

        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input waveform tensor of shape (batch, samples) or (batch, 1, samples)
        """
        if x.dim() == 3:
            x = x.squeeze(1)

        x = self.mel_spectrogram(x)
        x = self.amplitude_to_db(x)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        x = x.unsqueeze(1)

        if self.training:
            x = self.aug(x)

        x = self.resnet(x)
        return x

