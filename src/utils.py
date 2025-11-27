"""Compatibility shims that re-export helpers from the new colregs package."""

from colregs.audio import build_mel_transform, ensure_mono_and_length, safe_load_audio, waveform_to_mel
from colregs.config import CLASS_NAMES, MAX_DURATION_SEC, MAX_SAMPLES, TARGET_SAMPLE_RATE, repo_root
from colregs.labels import humanize_label, load_class_mapping, normalize_class_label, pattern_label

__all__ = [
    "build_mel_transform",
    "ensure_mono_and_length",
    "safe_load_audio",
    "waveform_to_mel",
    "CLASS_NAMES",
    "MAX_DURATION_SEC",
    "MAX_SAMPLES",
    "TARGET_SAMPLE_RATE",
    "repo_root",
    "humanize_label",
    "load_class_mapping",
    "normalize_class_label",
    "pattern_label",
]

