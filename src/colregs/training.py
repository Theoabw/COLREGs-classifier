"""Training loop helpers for the COLREGs classifier."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch import amp
from torch.utils.data import DataLoader, Dataset, random_split

from . import data
from .config import TARGET_SAMPLE_RATE
from .logging_utils import get_logger, snapshot_resources, summarize_snapshots
from .model import AudioResNet

BATCH_SIZE = 128
LEARNING_RATE = 0.001
DEFAULT_NUM_WORKERS = min(8, max(0, (os.cpu_count() or 4) // 2))
DEFAULT_SEED = 42


@dataclass
class TrainingArtifacts:
    model_path: Path
    mapping_path: Path


def _cache_datasets(data_dirs: Iterable[Path], cache_dir: Path) -> List[Path]:
    """Copy datasets to a faster local directory (e.g., inside Docker)."""
    logger = get_logger(__name__)
    logger.info("Caching datasets to %s for faster I/O...", cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_dirs: List[Path] = []
    for dataset_dir in data_dirs:
        if not dataset_dir.exists():
            continue
        dest = cache_dir / dataset_dir.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(dataset_dir, dest)
        cached_dirs.append(dest)
        logger.info("Cached dataset %s -> %s", dataset_dir, dest)
    logger.info("Caching complete.")
    return cached_dirs


def _resolve_loader_settings(num_workers: int, throughput_mode: bool, force_workers: int | None = None) -> tuple[int, int]:
    """
    Decide worker count and prefetch_factor.
    Throughput mode biases toward keeping the GPU fed (more workers/prefetch).
    """
    if force_workers is not None:
        return max(0, force_workers), 2
    workers = max(0, num_workers)
    prefetch = 2
    if throughput_mode:
        cpu_total = max(1, os.cpu_count() or 1)
        # Leave one core for the main thread; cap to avoid thrashing.
        workers = max(workers, min(16, cpu_total - 1))
        prefetch = 4
    return workers, prefetch


def _build_loaders(
    full_dataset: Dataset,
    batch_size: int,
    num_workers: int,
    seed: int,
    throughput_mode: bool,
    pin_memory: bool,
    force_workers: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Split dataset and create train/val loaders with deterministic seeding."""
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_dataset = data.AugmentedDataset(train_dataset)
    loader_generator = torch.Generator().manual_seed(seed)

    num_workers, prefetch_factor = _resolve_loader_settings(num_workers, throughput_mode, force_workers)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        worker_init_fn=data.seed_worker,
        generator=loader_generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        worker_init_fn=data.seed_worker,
        generator=loader_generator,
    )
    return train_loader, val_loader


def _train_epoch(
    model: AudioResNet,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: amp.GradScaler | None,
    amp_dtype: torch.dtype,
    amp_enabled: bool,
) -> tuple[float, float]:
    """Run one training epoch and return loss + accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(next(model.parameters()).device, non_blocking=True)
        labels = labels.to(next(model.parameters()).device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item()
        probs = torch.sigmoid(outputs)
        predicted = (probs > 0.5).float()
        total += labels.size(0) * labels.size(1)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / max(1, len(loader))
    train_acc = 100 * correct / max(1, total)
    return train_loss, train_acc


def _validate_epoch(
    model: AudioResNet,
    loader: DataLoader,
    criterion: nn.Module,
    amp_dtype: torch.dtype,
    amp_enabled: bool,
) -> tuple[float, float]:
    model.eval()
    val_correct = 0
    val_total = 0
    val_loss = 0.0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(next(model.parameters()).device, non_blocking=True)
            labels = labels.to(next(model.parameters()).device, non_blocking=True)
            with amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            val_loss += loss.item()

            probs = torch.sigmoid(outputs)
            predicted = (probs > 0.5).float()
            val_total += labels.size(0) * labels.size(1)
            val_correct += (predicted == labels).sum().item()

    val_loss = val_loss / max(1, len(loader))
    val_acc = 100 * val_correct / max(1, val_total)
    return val_loss, val_acc


def train(
    data_dirs: List[Path],
    output_dir: Path,
    epochs: int,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    seed: int = DEFAULT_SEED,
    benchmark: bool = True,
    amp_enabled: bool = True,
    amp_dtype: str = "bf16",
    num_workers: int = DEFAULT_NUM_WORKERS,
    cache_dir: Path | None = None,
    in_memory: bool = False,
    throughput_mode: bool = False,
    dataset_cache: str = "auto",
    system_benchmark: bool = False,
) -> TrainingArtifacts:
    """High-level training entrypoint shared by CLI and pipeline."""
    logger = get_logger(__name__)
    data.set_seed(seed)

    benchmarks: list[dict[str, object]] = []
    if system_benchmark:
        benchmarks.append(snapshot_resources("pre_training"))
        logger.info("System snapshot (pre): %s", benchmarks[-1])

    # Throughput mode encourages kernels that favor speed over determinism.
    torch.backends.cudnn.benchmark = benchmark or throughput_mode
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    amp_type = torch.float16 if amp_dtype == "fp16" else torch.bfloat16
    use_scaler = amp_enabled and amp_type == torch.float16
    scaler = amp.GradScaler(enabled=use_scaler)

    dataset_dirs: List[Path] = list(data_dirs)
    if cache_dir and dataset_cache == "disk":
        dataset_dirs = _cache_datasets(dataset_dirs, cache_dir)
    elif cache_dir:
        logger.info(
            "Skipping cache copy (cache_dir set but dataset_cache=%s). Using original paths.",
            dataset_cache,
        )

    logger.info("Loading datasets: %s", ", ".join(str(p) for p in dataset_dirs))
    if not dataset_dirs:
        raise RuntimeError("No dataset directories provided.")

    cache_plan: list[str]
    if dataset_cache == "auto":
        if torch.cuda.is_available():
            cache_plan = ["gpu", "ram", "disk"]
        else:
            cache_plan = ["ram", "disk"]
    else:
        cache_plan = [dataset_cache]

    cache_mode_used = "disk"
    last_error: Exception | None = None
    full_dataset: Dataset | None = None
    for mode in cache_plan:
        try:
            full_dataset = data.build_combined_dataset(
                dataset_dirs,
                cache_mode=mode,
                cache_device=torch.device("cuda") if torch.cuda.is_available() else None,
                logger=logger,
            )
            cache_mode_used = mode
            break
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("Failed to cache dataset in mode '%s': %s", mode, exc)
            continue

    if full_dataset is None:
        raise RuntimeError(f"Unable to load dataset with modes {cache_plan}") from last_error

    logger.info(
        "Loaded %d samples across %d dataset(s) using cache mode: %s",
        len(full_dataset),
        len(dataset_dirs),
        cache_mode_used,
    )

    train_loader, val_loader = _build_loaders(
        full_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        throughput_mode=throughput_mode,
        pin_memory=(cache_mode_used != "gpu"),
        force_workers=0 if cache_mode_used == "gpu" else None,
    )

    num_classes = full_dataset.num_classes
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "Training on device: %s | workers=%d | prefetch=%s | throughput_mode=%s",
        device,
        train_loader.num_workers,
        getattr(train_loader, "prefetch_factor", None),
        throughput_mode,
    )
    model = AudioResNet(num_classes=num_classes).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    for epoch in range(epochs):
        train_loss, train_acc = _train_epoch(
            model, train_loader, criterion, optimizer, scaler if use_scaler else None, amp_type, amp_enabled
        )
        val_loss, val_acc = _validate_epoch(model, val_loader, criterion, amp_type, amp_enabled)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {train_loss:.4f} | Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
        )

        scheduler.step(val_loss)

        if system_benchmark and epoch == max(0, epochs // 2):
            benchmarks.append(snapshot_resources("mid_training"))
            logger.info("System snapshot (mid): %s", benchmarks[-1])

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "colregs_model.pth"
    torch.save(model.state_dict(), model_path)
    logger.info("Model saved to %s", model_path)

    mapping_path = output_dir / "class_mapping.json"
    with mapping_path.open("w", encoding="utf-8") as fh:
        json.dump(full_dataset.idx_to_class, fh)
    logger.info("Class mapping saved to %s", mapping_path)

    if system_benchmark:
        benchmarks.append(snapshot_resources("post_training"))
        logger.info("System snapshot (post): %s", benchmarks[-1])
        logger.info("System benchmark report:\n%s", summarize_snapshots(benchmarks))

    return TrainingArtifacts(model_path=model_path, mapping_path=mapping_path)
