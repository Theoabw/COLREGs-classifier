"""Shared audio utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import soundfile as sf
import torch
import torchaudio

TARGET_SAMPLE_RATE = 22_050
MAX_DURATION_SEC = 20
MAX_SAMPLES = TARGET_SAMPLE_RATE * MAX_DURATION_SEC
CLASS_NAMES: List[str] = [
    "0_background",
    "1_alter_starboard",
    "2_alter_port",
    "3_astern",
    "4_turn_starboard",
    "5_turn_port",
    "6_doubt_danger",
    "7_underway",
    "8_nuc_maneuver",
    "9_overtake_stbd",
    "10_overtake_port",
    "11_agree_overtake",
]
VERBAL_LABELS: Dict[str, str] = {
    "0_background": "No whistle detected (background / ambient)",
    "1_alter_starboard": "I am altering my course to STARBOARD",
    "2_alter_port": "I am altering my course to PORT",
    "3_astern": "Engines operating ASTERN propulsion",
    "4_turn_starboard": "I intend to OVERTAKE on your STARBOARD side",
    "5_turn_port": "I intend to OVERTAKE on your PORT side",
    "6_doubt_danger": "I doubt your intentions — DANGER signal",
    "7_underway": "I am underway and making way",
    "8_nuc_maneuver": "I am a NUC vessel — MANEUVER WITH CAUTION",
    "9_overtake_stbd": "Requesting to overtake on your STARBOARD side",
    "10_overtake_port": "Requesting to overtake on your PORT side",
    "11_agree_overtake": "Agreement: you may overtake as requested",
}


def repo_root() -> Path:
    """Return repository root (one level above src)."""
    return Path(__file__).resolve().parent.parent


def normalize_class_label(label: str) -> str:
    """
    Normalize class labels from file/folder names.
    Accepts raw digits (e.g., "3") or canonical strings ("3_astern").
    """
    cleaned = label.strip()
    if cleaned in CLASS_NAMES:
        return cleaned

    if cleaned.isdigit():
        idx = int(cleaned)
        if 0 <= idx < len(CLASS_NAMES):
            return CLASS_NAMES[idx]

    for canonical in CLASS_NAMES:
        if canonical.split("_", 1)[-1] == cleaned:
            return canonical

    return cleaned or CLASS_NAMES[0]


def humanize_label(raw_label: str) -> str:
    """Return a human-readable COLREG meaning for a class label."""
    canonical = normalize_class_label(raw_label)
    if canonical in VERBAL_LABELS:
        return VERBAL_LABELS[canonical]
    tail = canonical.partition("_")[2]
    friendly = tail.replace("_", " ").strip()
    return friendly.title() if friendly else canonical


def load_class_mapping(mapping_path: Path) -> Dict[int, str]:
    """Load idx->class mapping and coerce into canonical class strings."""
    with mapping_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    mapping: Dict[int, str] = {
        int(k): normalize_class_label(v) for k, v in raw.items()
    }
    for idx, name in enumerate(CLASS_NAMES):
        mapping.setdefault(idx, name)
    return mapping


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
