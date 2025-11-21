"""Evaluate the COLREGs classifier against a labeled folder of WAV files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from model import AudioResNet
from train import ColregsDataset
from utils import repo_root


def load_mapping(mapping_path: Path) -> Dict[int, str]:
    """Load idx->class mapping saved during training."""
    with mapping_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {int(k): v for k, v in raw.items()}


    # No remapping needed for multi-label with fixed indices 0-11
    # But if we wanted to be safe, we could check existence.
    # For now, we assume the model and dataset use the same 0-11 mapping.
    return labels


def evaluate(args: argparse.Namespace) -> None:
    dataset = ColregsDataset(args.data_dir)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    idx_to_class = load_mapping(args.mapping_path)
    name_to_idx = {v: k for k, v in idx_to_class.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudioResNet(num_classes=len(idx_to_class))
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()

    total = 0
    correct = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()

            total += labels.size(0)
            # Exact match ratio: all labels must match for a sample to be correct
            # This is a harsh metric but good for verification
            matches = (preds == labels).all(dim=1)
            correct += matches.sum().item()

    accuracy = 100 * correct / max(1, total)
    print(f"Evaluated {total} samples")
    print(f"Exact Match Accuracy: {accuracy:.2f}%")


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(description="Evaluate trained COLREGs model")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=root / "dataset_multilabel",
        help="Labeled dataset folder (class subdirectories of WAV files)",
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
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
