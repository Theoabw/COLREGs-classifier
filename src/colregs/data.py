"""Datasets and augmentation for COLREGs audio."""

from __future__ import annotations

import random
from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import ConcatDataset, Dataset

from . import audio, labels
from .config import CLASS_NAMES, TARGET_SAMPLE_RATE

TIME_SHIFT_MAX = int(TARGET_SAMPLE_RATE * 0.5)  # up to +/-0.5s shift


class ColregsDataset(Dataset):
    """Dataset that infers labels from folder names or filename tokens."""

    def __init__(self, root_dir: Path, cache_to_ram: bool = False):
        self.root_dir = Path(root_dir)
        if not self.root_dir.exists():
            raise RuntimeError(f"Dataset folder not found: {self.root_dir}")

        self.class_names = CLASS_NAMES
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.idx_to_class = {idx: name for idx, name in enumerate(self.class_names)}
        self.num_classes = len(self.class_names)
        self.samples: List[Tuple[Path, List[int]]] = []

        for audio_path in sorted(self.root_dir.rglob("*.wav")):
            sample_labels = self._extract_labels(audio_path)
            if not sample_labels:
                sample_labels = [0]  # Default to background when label cannot be inferred
            self.samples.append((audio_path, sample_labels))

        if not self.samples:
            raise RuntimeError(f"No .wav files found in {self.root_dir}")

        self.cache_to_ram = cache_to_ram
        self.cached_waveforms: dict[int, torch.Tensor] = {}

        if self.cache_to_ram:
            print(f"Loading {len(self.samples)} samples from {self.root_dir} into RAM...")
            for idx in range(len(self.samples)):
                audio_path, _ = self.samples[idx]
                waveform, sr = audio.safe_load_audio(audio_path)
                waveform = audio.ensure_mono_and_length(waveform, sr)
                self.cached_waveforms[idx] = waveform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        audio_path, indices = self.samples[idx]

        target = torch.zeros(self.num_classes, dtype=torch.float32)
        for class_idx in indices:
            if 0 <= class_idx < self.num_classes:
                target[class_idx] = 1.0

        if self.cache_to_ram and idx in self.cached_waveforms:
            waveform = self.cached_waveforms[idx]
        else:
            waveform, sr = audio.safe_load_audio(audio_path)
            waveform = audio.ensure_mono_and_length(waveform, sr)

        return waveform, target

    def _extract_labels(self, audio_path: Path) -> List[int]:
        """
        Infer labels from either:
        1) Parent folders (dataset_output/CLASS_NAME/*.wav)
        2) Filename tokens like sample_0001_labels_1_9.wav
        """
        sample_labels: List[int] = []

        if audio_path.parent != self.root_dir:
            parent_label = labels.normalize_class_label(audio_path.parent.name)
            if parent_label in self.class_to_idx:
                sample_labels.append(self.class_to_idx[parent_label])

        filename = audio_path.name
        if "labels_" in filename:
            label_part = filename.split("labels_", maxsplit=1)[1].split(".")[0]
            tokens = [token for token in label_part.split("_") if token]
            for token in tokens:
                canonical = labels.normalize_class_label(token)
                if canonical in self.class_to_idx:
                    sample_labels.append(self.class_to_idx[canonical])
                elif token.isdigit():
                    idx = int(token)
                    if 0 <= idx < self.num_classes:
                        sample_labels.append(idx)

        deduped: List[int] = []
        for idx in sample_labels:
            if idx not in deduped:
                deduped.append(idx)
        return deduped


def augment_waveform(waveform: torch.Tensor) -> torch.Tensor:
    """Apply waveform-level augmentation to improve robustness."""
    augmented = waveform.clone()

    if random.random() < 0.8:
        gain = random.uniform(0.7, 1.3)
        augmented = augmented * gain

    if random.random() < 0.8:
        noise_std = random.uniform(0.001, 0.015)
        augmented = augmented + torch.randn_like(augmented) * noise_std

    if random.random() < 0.5:
        shift = random.randint(-TIME_SHIFT_MAX, TIME_SHIFT_MAX)
        augmented = torch.roll(augmented, shifts=shift, dims=1)

    return torch.clamp(augmented, -1.0, 1.0)


class AugmentedDataset(Dataset):
    """Wraps a dataset to apply waveform augmentations on the fly."""

    def __init__(self, base_dataset: Dataset):
        self.base = base_dataset

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        waveform, target = self.base[idx]
        waveform = augment_waveform(waveform)
        return waveform, target


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Ensure python's RNG is seeded per worker for deterministic aug."""
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)


class CachedSamplesDataset(Dataset):
    """Dataset backed by preloaded tensors (CPU or GPU)."""

    def __init__(self, samples: list[tuple[torch.Tensor, torch.Tensor]], class_names: list[str], idx_to_class: dict[int, str]):
        self.samples = samples
        self.class_names = class_names
        self.idx_to_class = idx_to_class
        self.num_classes = len(class_names)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


def _log(logger, message: str, *args) -> None:
    if logger:
        logger.info(message, *args)
    else:
        print(message % args)


def build_combined_dataset(
    data_dirs: List[Path],
    cache_mode: str = "disk",
    cache_device: torch.device | None = None,
    logger=None,
) -> Dataset:
    """
    Load one or more datasets and merge them, keeping class mappings intact.
    cache_mode: "disk" (stream from disk), "ram" (preload to CPU), "gpu" (preload to GPU).
    """
    if not data_dirs:
        raise RuntimeError("No dataset directories provided.")

    datasets: List[ColregsDataset] = []
    missing: List[Path] = []
    for path in data_dirs:
        if not path.exists():
            missing.append(path)
            continue
        ds = ColregsDataset(path, cache_to_ram=(cache_mode == "ram"))
        datasets.append(ds)

    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise RuntimeError(f"Dataset folder(s) not found: {missing_str}")
    if not datasets:
        raise RuntimeError("No datasets loaded; check your --data_dirs/--data_dir paths.")

    base_classes = datasets[0].class_names
    for ds in datasets[1:]:
        if ds.class_names != base_classes:
            raise RuntimeError("Datasets have mismatched class sets; please align CLASS_NAMES.")

    if len(datasets) == 1:
        dataset: Dataset = datasets[0]
    else:
        merged = ConcatDataset(datasets)
        merged.class_names = base_classes  # type: ignore[attr-defined]
        merged.num_classes = len(base_classes)  # type: ignore[attr-defined]
        merged.idx_to_class = datasets[0].idx_to_class  # type: ignore[attr-defined]
        dataset = merged

    if cache_mode != "gpu":
        return dataset

    if cache_device is None or cache_device.type != "cuda":
        raise RuntimeError("GPU cache requested but no CUDA device available.")

    _log(logger, "Preloading %d samples into GPU memory...", len(dataset))
    samples: list[tuple[torch.Tensor, torch.Tensor]] = []
    try:
        for idx in range(len(dataset)):
            waveform, target = dataset[idx]
            samples.append(
                (
                    waveform.to(cache_device, non_blocking=True),
                    target.to(cache_device, non_blocking=True),
                )
            )
        _log(logger, "GPU preload complete.")
        idx_to_class = getattr(dataset, "idx_to_class", {i: name for i, name in enumerate(base_classes)})
        cached = CachedSamplesDataset(samples, base_classes, idx_to_class)
        return cached
    except RuntimeError as exc:
        raise RuntimeError(f"Failed to cache dataset on GPU: {exc}") from exc
