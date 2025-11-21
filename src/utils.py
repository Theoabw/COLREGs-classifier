"""Shared audio utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import soundfile as sf
import torch
import torchaudio

TARGET_SAMPLE_RATE = 22_050
MAX_DURATION_SEC = 20
MAX_SAMPLES = TARGET_SAMPLE_RATE * MAX_DURATION_SEC


def repo_root() -> Path:
    """Return repository root (one level above src)."""
    return Path(__file__).resolve().parent.parent


def safe_load_audio(path: Path) -> Tuple[torch.Tensor, int]:
    """Load audio without torchcodec; returns mono tensor in float32."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T)  # (channels, samples)
    return waveform, sr


def ensure_mono_and_length(waveform: torch.Tensor, sr: int) -> torch.Tensor:
    """Convert waveform to mono, resample, and pad/trim to fixed length."""
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    if sr != TARGET_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, TARGET_SAMPLE_RATE)
        waveform = resampler(waveform)

    if waveform.shape[1] > MAX_SAMPLES:
        waveform = waveform[:, :MAX_SAMPLES]
    else:
        padding = MAX_SAMPLES - waveform.shape[1]
        waveform = torch.nn.functional.pad(waveform, (0, padding))

    return waveform


def build_mel_transform():
    """Create mel + AmplitudeToDB transforms."""
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=TARGET_SAMPLE_RATE,
        n_mels=64,
        n_fft=1024,
        hop_length=512,
    )
    db_transform = torchaudio.transforms.AmplitudeToDB()
    return mel_transform, db_transform


def waveform_to_mel(waveform: torch.Tensor) -> torch.Tensor:
    """Convert waveform to mel spectrogram tensor with batch dimension."""
    mel_transform, db_transform = build_mel_transform()
    spec = mel_transform(waveform)
    spec = db_transform(spec)
    return spec.unsqueeze(0)
