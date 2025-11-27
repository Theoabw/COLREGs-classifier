"""Label normalization and mapping helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .config import CLASS_NAMES, PATTERN_LABELS, VERBAL_LABELS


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


def pattern_label(raw_label: str) -> str:
    """Return the whistle blast pattern for the given class label."""
    canonical = normalize_class_label(raw_label)
    return PATTERN_LABELS.get(canonical, "Unknown pattern")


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

