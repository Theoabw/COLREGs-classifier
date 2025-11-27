"""CLI wrapper for training."""

from __future__ import annotations

import argparse
from pathlib import Path

from colregs import training
from colregs.config import repo_root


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
        default=training.BATCH_SIZE,
        help="Batch size used by DataLoader",
    )
    parser.add_argument("--lr", type=float, default=training.LEARNING_RATE, help="Learning rate")
    parser.add_argument(
        "--seed",
        type=int,
        default=training.DEFAULT_SEED,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--num-workers",
        dest="num_workers",
        type=int,
        default=training.DEFAULT_NUM_WORKERS,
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
        help="Copy dataset to this local directory before training (useful only with --dataset-cache disk).",
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Load entire dataset into RAM to minimize disk I/O.",
    )
    parser.add_argument(
        "--throughput",
        action="store_true",
        help="Maximize GPU utilization (more loader workers/prefetch, TF32 enabled).",
    )
    parser.add_argument(
        "--dataset-cache",
        choices=["auto", "disk", "ram", "gpu"],
        default="auto",
        help="Where to cache dataset: auto (prefer GPU then RAM), disk-only, RAM, or GPU.",
    )
    parser.add_argument(
        "-b",
        "--system-benchmark",
        action="store_true",
        help="Log system snapshots before, mid, and after training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dirs = [args.data_dir] if args.data_dir is not None else args.data_dirs
    training.train(
        data_dirs=data_dirs,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        benchmark=args.benchmark,
        amp_enabled=args.amp,
        amp_dtype=args.amp_dtype,
        num_workers=args.num_workers,
        cache_dir=args.cache_dir,
        in_memory=args.in_memory,
        throughput_mode=args.throughput,
        dataset_cache=args.dataset_cache,
        system_benchmark=args.system_benchmark,
    )


if __name__ == "__main__":
    main()
