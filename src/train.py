from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch import amp
from torch.utils.data import ConcatDataset, DataLoader, Dataset, random_split

from model import AudioResNet
from utils import (
    CLASS_NAMES,
    TARGET_SAMPLE_RATE,
    ensure_mono_and_length,
    normalize_class_label,
    repo_root,
    safe_load_audio,
)

BATCH_SIZE = 128
LEARNING_RATE = 0.001
# Default to a moderate worker count for better GPU utilization; drop to 0 on constrained hosts
DEFAULT_NUM_WORKERS = min(8, max(0, (os.cpu_count() or 4) // 2))
TIME_SHIFT_MAX = int(TARGET_SAMPLE_RATE * 0.5)  # up to +/-0.5s shift
DEFAULT_SEED = 42


# -----------------------------
# Dataset
# -----------------------------
class ColregsDataset(Dataset):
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
            labels = self._extract_labels(audio_path)
            if not labels:
                labels = [0]  # Default to background when label cannot be inferred
            self.samples.append((audio_path, labels))

        if not self.samples:
            raise RuntimeError(f"No .wav files found in {self.root_dir}")

        self.cache_to_ram = cache_to_ram
        self.cached_waveforms: dict[int, torch.Tensor] = {}

        if self.cache_to_ram:
            print(f"Loading {len(self.samples)} samples from {self.root_dir} into RAM...")
            for idx in range(len(self.samples)):
                audio_path, _ = self.samples[idx]
                waveform, sr = safe_load_audio(audio_path)
                waveform = ensure_mono_and_length(waveform, sr)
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
            waveform, sr = safe_load_audio(audio_path)
            waveform = ensure_mono_and_length(waveform, sr)

        return waveform, target

    def _extract_labels(self, audio_path: Path) -> List[int]:
        """
        Infer labels from either:
        1) Parent folders (dataset_output/CLASS_NAME/*.wav)
        2) Filename tokens like sample_0001_labels_1_9.wav
        """
        labels: List[int] = []

        if audio_path.parent != self.root_dir:
            parent_label = normalize_class_label(audio_path.parent.name)
            if parent_label in self.class_to_idx:
                labels.append(self.class_to_idx[parent_label])

        filename = audio_path.name
        if "labels_" in filename:
            label_part = filename.split("labels_", maxsplit=1)[1].split(".")[0]
            tokens = [token for token in label_part.split("_") if token]
            for token in tokens:
                canonical = normalize_class_label(token)
                if canonical in self.class_to_idx:
                    labels.append(self.class_to_idx[canonical])
                elif token.isdigit():
                    idx = int(token)
                    if 0 <= idx < self.num_classes:
                        labels.append(idx)

        deduped: List[int] = []
        for idx in labels:
            if idx not in deduped:
                deduped.append(idx)
        return deduped


def augment_waveform(waveform: torch.Tensor) -> torch.Tensor:
    """Apply waveform-level augmentation to improve robustness."""
    augmented = waveform.clone()

    # Random gain (volume) scaling
    if random.random() < 0.8:
        gain = random.uniform(0.7, 1.3)
        augmented = augmented * gain

    # Add Gaussian noise
    if random.random() < 0.8:
        noise_std = random.uniform(0.001, 0.015)
        augmented = augmented + torch.randn_like(augmented) * noise_std

    # Time shift (circular roll)
    if random.random() < 0.5:
        shift = random.randint(-TIME_SHIFT_MAX, TIME_SHIFT_MAX)
        augmented = torch.roll(augmented, shifts=shift, dims=1)

    # Prevent clipping if gain pushes values out of range
    augmented = torch.clamp(augmented, -1.0, 1.0)
    return augmented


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


def build_combined_dataset(data_dirs: List[Path], cache_to_ram: bool = False) -> Dataset:
    """Load one or more datasets and merge them, keeping class mappings intact."""
    if not data_dirs:
        raise RuntimeError("No dataset directories provided.")

    datasets: List[ColregsDataset] = []
    missing: List[Path] = []
    for path in data_dirs:
        if not path.exists():
            missing.append(path)
            continue
        ds = ColregsDataset(path, cache_to_ram=cache_to_ram)
        datasets.append(ds)

    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise RuntimeError(f"Dataset folder(s) not found: {missing_str}")
    if not datasets:
        raise RuntimeError("No datasets loaded; check your --data_dirs/--data_dir paths.")

    # Ensure consistent class mappings across datasets
    base_classes = datasets[0].class_names
    for ds in datasets[1:]:
        if ds.class_names != base_classes:
            raise RuntimeError("Datasets have mismatched class sets; please align CLASS_NAMES.")

    if len(datasets) == 1:
        print(f"Loaded {len(datasets[0])} samples from {data_dirs[0]}")
        return datasets[0]

    combined = ConcatDataset(datasets)
    combined.num_classes = datasets[0].num_classes  # type: ignore[attr-defined]
    combined.idx_to_class = datasets[0].idx_to_class  # type: ignore[attr-defined]
    combined.class_names = datasets[0].class_names  # type: ignore[attr-defined]

    print("Loaded datasets:")
    for ds, path in zip(datasets, data_dirs):
        print(f" - {path}: {len(ds)} samples")
    print(f"Total combined samples: {len(combined)}")
    return combined


# -----------------------------
# Training
# -----------------------------
def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    if args.benchmark and device.type == "cuda":
        # Non-deterministic but faster kernels on NVIDIA GPUs
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

    amp_enabled = args.amp and device.type == "cuda"
    amp_dtype = torch.float16 if args.amp_dtype == "fp16" else torch.bfloat16
    use_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = amp.GradScaler(enabled=use_scaler)

    data_dirs: List[Path] = []
    if args.data_dir is not None:
        data_dirs = [args.data_dir]
    else:
        data_dirs = args.data_dirs

    # Optional: Cache data to a local directory (e.g. /tmp) to speed up I/O on Docker mounts
    if args.cache_dir:
        import shutil
        print(f"Caching datasets to {args.cache_dir} for faster I/O...")
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        cached_dirs = []
        for d in data_dirs:
            if not d.exists():
                continue
            # Create a unique subfolder for each dataset
            dest = args.cache_dir / d.name
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(d, dest)
            cached_dirs.append(dest)
        data_dirs = cached_dirs
        print("Caching complete.")

    cache_to_ram = getattr(args, "in_memory", False)
    full_dataset = build_combined_dataset(data_dirs, cache_to_ram=cache_to_ram)
    print(f"Found {len(full_dataset)} samples across {len(data_dirs)} dataset(s). Starting training...")
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Apply waveform-level augmentation only to training set
    train_dataset = AugmentedDataset(train_dataset)
    loader_generator = torch.Generator().manual_seed(args.seed)

    num_workers = max(0, args.num_workers)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )

    num_classes = full_dataset.num_classes
    model = AudioResNet(num_classes=num_classes).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += loss.item()
            
            # Multi-label accuracy (threshold 0.5)
            probs = torch.sigmoid(outputs)
            predicted = (probs > 0.5).float()
            total += labels.size(0) * labels.size(1) # Total number of labels
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / max(1, len(train_loader))
        train_acc = 100 * correct / max(1, total)

        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                probs = torch.sigmoid(outputs)
                predicted = (probs > 0.5).float()
                val_total += labels.size(0) * labels.size(1)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_loss / max(1, len(val_loader))
        val_acc = 100 * val_correct / max(1, val_total)

        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Loss: {train_loss:.4f} | Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
        )

        scheduler.step(val_loss)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "colregs_model.pth"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    mapping_path = args.output_dir / "class_mapping.json"
    with mapping_path.open("w", encoding="utf-8") as fh:
        json.dump(full_dataset.idx_to_class, fh)
    print(f"Class mapping saved to {mapping_path}")


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(description="Train COLREGs horn classifier")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=None,
        help="Single dataset folder (per-class subfolders or filenames containing labels). Overrides --data_dirs if set.",
    )
    parser.add_argument(
        "--data_dirs",
        nargs="+",
        type=Path,
        default=[root / "dataset_multilabel", root / "dataset_output"],
        help="One or more dataset folders to merge for training (default: multilabel + single-label).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=root / "model_artifacts",
        help="Where to write colregs_model.pth and class_mapping.json",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument(
        "--batch-size",
        dest="batch_size",
        type=int,
        default=BATCH_SIZE,
        help="Batch size used by DataLoader",
    )
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--num-workers",
        dest="num_workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="DataLoader worker count (use 0 on low shared-memory setups)",
    )
    parser.add_argument(
        "--no-amp",
        dest="amp",
        action="store_false",
        help="Disable mixed precision training (enabled by default on CUDA).",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=["fp16", "bf16"],
        default="bf16",
        help="Autocast dtype to use on CUDA (default bf16; fp16 uses GradScaler, bf16 skips it).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Enable cuDNN benchmark (faster, but non-deterministic kernels on GPU).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Copy dataset to this local directory before training (speeds up Docker I/O).",
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Load entire dataset into RAM to minimize disk I/O.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
