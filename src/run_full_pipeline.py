from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import sys

from colregs import evaluation, training
from colregs.config import repo_root
from colregs.logging_utils import get_logger

# Ensure local data_generation modules are importable when executed via Docker entrypoint
ROOT = repo_root()
DATA_GEN = ROOT / "data_generation"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(DATA_GEN) not in sys.path:
    sys.path.insert(0, str(DATA_GEN))

from data_generation import create_clean_sources, generator, generator_multilabel


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline: generate data -> train -> evaluate."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=root / "dataset_multilabel",
        help="Where to write synthetic training data (and read it back for training).",
    )
    parser.add_argument(
        "--eval-data-dir",
        type=Path,
        default=None,
        help="Optional dataset for evaluation; defaults to --data-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "model_artifacts",
        help="Where to save the trained model + class mapping.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=training.BATCH_SIZE,
        help="Training batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=training.LEARNING_RATE,
        help="Learning rate.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=generator_multilabel.TOTAL_SAMPLES,
        help="How many synthetic multi-label samples to generate.",
    )
    parser.add_argument(
        "-c",
        "--clean",
        action="store_true",
        help="Wipe the target data directory before generation.",
    )
    parser.add_argument(
        "-g",
        "--skip-generation",
        action="store_true",
        help="Skip dataset generation (use existing WAVs).",
    )
    parser.add_argument(
        "-t",
        "--skip-training",
        action="store_true",
        help="Skip training (use existing model artifacts).",
    )
    parser.add_argument(
        "-e",
        "--skip-eval",
        action="store_true",
        help="Skip evaluation.",
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Load entire dataset into RAM during training.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(4, training.DEFAULT_NUM_WORKERS),
        help="Number of data loader workers.",
    )
    parser.add_argument(
        "-b",
        "--system-benchmark",
        action="store_true",
        help="Log system snapshots before, mid, and after training.",
    )
    return parser.parse_args()


def safe_clear_dir(path: Path) -> None:
    """Delete a directory only if it's inside the repository root."""
    path = path.resolve()
    if not path.exists():
        return
    if repo_root() in path.parents:
        shutil.rmtree(path)
    else:
        raise RuntimeError(f"Refusing to remove directory outside repo: {path}")


def run_generation(data_dir: Path, num_samples: int, clean: bool) -> None:
    logger = get_logger(__name__)
    if clean:
        safe_clear_dir(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Step 1/3: Generating clean source horns/backgrounds...")
    create_clean_sources.main()

    logger.info("Step 2/3: Generating multi-label dataset into %s ...", data_dir)
    generator_multilabel.OUTPUT_DIR = data_dir
    generator_multilabel.TOTAL_SAMPLES = num_samples
    generator_multilabel.main()

    logger.info("Step 2b/3: Generating single-label dataset (generator.py)...")
    generator.main()


def run_training(args: argparse.Namespace) -> None:
    logger = get_logger(__name__)
    logger.info("Step 3/3: Training model...")

    root = repo_root()
    single_label_dir = root / "dataset_output"
    data_dirs = [args.data_dir]
    if single_label_dir.exists():
        logger.info("Including single-label dataset: %s", single_label_dir)
        data_dirs.append(single_label_dir)

    training.train(
        data_dirs=data_dirs,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=training.DEFAULT_SEED,
        benchmark=True,
        amp_enabled=True,
        amp_dtype="bf16",
        num_workers=args.num_workers,
        cache_dir=None,
        in_memory=args.in_memory,
        throughput_mode=True,
        dataset_cache="auto",
        system_benchmark=args.system_benchmark,
    )


def run_evaluation(args: argparse.Namespace) -> None:
    data_dir = args.eval_data_dir or args.data_dir
    logger = get_logger(__name__)
    logger.info("Evaluating on %s ...", data_dir)
    evaluation.evaluate(
        data_dir=data_dir,
        model_path=args.output_dir / "colregs_model.pth",
        mapping_path=args.output_dir / "class_mapping.json",
        batch_size=16,
        num_workers=0,
        threshold=0.5,
    )


def main() -> None:
    args = parse_args()
    if not args.skip_generation:
        run_generation(args.data_dir, args.num_samples, args.clean)
    if not args.skip_training:
        run_training(args)
    if not args.skip_eval:
        run_evaluation(args)


if __name__ == "__main__":
    main()
