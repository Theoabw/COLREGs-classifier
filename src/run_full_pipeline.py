from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Make local modules importable when executed from repo root or src/
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "data_generation") not in sys.path:
    sys.path.insert(0, str(ROOT / "data_generation"))

from data_generation import create_clean_sources, generator_multilabel, generator  # type: ignore
from src import evaluate, train  # type: ignore
from utils import repo_root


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
        default=train.BATCH_SIZE,
        help="Training batch size.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=train.LEARNING_RATE,
        help="Learning rate.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=generator_multilabel.TOTAL_SAMPLES,
        help="How many synthetic multi-label samples to generate.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Wipe the target data directory before generation.",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Skip dataset generation (use existing WAVs).",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip training (use existing model artifacts).",
    )
    parser.add_argument(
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
        default=min(4, train.DEFAULT_NUM_WORKERS),
        help="Number of data loader workers.",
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
    if clean:
        safe_clear_dir(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    print("Step 1/3: Generating clean source horns/backgrounds...")
    create_clean_sources.main()

    print(f"Step 2/3: Generating multi-label dataset into {data_dir} ...")
    # Override generator settings without modifying the source file.
    generator_multilabel.OUTPUT_DIR = data_dir
    generator_multilabel.TOTAL_SAMPLES = num_samples
    generator_multilabel.main()
    
    print("Step 2b/3: Generating single-label dataset (generator.py)...")
    # generator.py writes to dataset_output by default, which is fine.
    # We can optionally clean it too if needed, but let's just run it.
    generator.main()


def run_training(args: argparse.Namespace) -> None:
    print("Step 3/3: Training model...")
    
    # Include single-label dataset if available
    root = repo_root()
    single_label_dir = root / "dataset_output"
    data_dirs = [args.data_dir]
    if single_label_dir.exists():
        print(f"Including single-label dataset: {single_label_dir}")
        data_dirs.append(single_label_dir)
    
    train_args = argparse.Namespace(
        data_dir=None,
        data_dirs=data_dirs,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=train.DEFAULT_SEED,
        benchmark=True,
        amp=True,
        amp_dtype="bf16",
        num_workers=args.num_workers,
        cache_dir=Path("/tmp/training_cache"),
        in_memory=args.in_memory,
    )
    train.train(train_args)


def run_evaluation(args: argparse.Namespace) -> None:
    data_dir = args.eval_data_dir or args.data_dir
    print(f"Evaluating on {data_dir} ...")
    eval_args = argparse.Namespace(
        data_dir=data_dir,
        model_path=args.output_dir / "colregs_model.pth",
        mapping_path=args.output_dir / "class_mapping.json",
        batch_size=16,
        num_workers=0,
        threshold=0.5,
    )
    evaluate.evaluate(eval_args)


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
