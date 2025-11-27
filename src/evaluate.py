"""CLI wrapper for model evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from colregs import evaluation
from colregs.config import repo_root


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(description="Evaluate trained COLREGs model")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=root / "dataset_multilabel",
        help="Labeled dataset folder (class subdirectories or filenames with labels_ tokens)",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=root / "model_artifacts/colregs_model.pth",
        help="Path to trained weights",
    )
    parser.add_argument(
        "--mapping-path",
        type=Path,
        default=root / "model_artifacts/class_mapping.json",
        help="Path to class mapping JSON",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for positive prediction",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluation.evaluate(
        data_dir=args.data_dir,
        model_path=args.model_path,
        mapping_path=args.mapping_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()

