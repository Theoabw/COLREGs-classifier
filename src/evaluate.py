"""Evaluate the COLREGs classifier against a labeled folder of WAV files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import torch
from sklearn.metrics import classification_report, multilabel_confusion_matrix
from torch.utils.data import DataLoader

from model import AudioResNet
from train import ColregsDataset
from utils import repo_root


def load_mapping(mapping_path: Path) -> Dict[int, str]:
    """Load idx->class mapping saved during training."""
    with mapping_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return {int(k): v for k, v in raw.items()}


def evaluate(args: argparse.Namespace) -> None:
    dataset = ColregsDataset(args.data_dir)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    idx_to_class = load_mapping(args.mapping_path)
    target_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudioResNet(num_classes=len(idx_to_class))
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()

    all_labels = []
    all_preds = []
    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            probs = torch.sigmoid(outputs)
            preds = (probs > args.threshold).float()

            all_labels.append(labels.cpu())
            all_preds.append(preds.cpu())

    y_true = torch.cat(all_labels).numpy()
    y_pred = torch.cat(all_preds).numpy()

    print(f"Evaluated {len(y_true)} samples")
    print("\nClassification Report (per class):")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=target_names,
            zero_division=0,
            digits=3,
        )
    )

    print("Confusion Matrices (TP, FP, FN per class):")
    matrices = multilabel_confusion_matrix(y_true, y_pred)
    for idx, matrix in enumerate(matrices):
        tn, fp, fn, tp = matrix.ravel()
        print(
            f"Class {target_names[idx]} -> "
            f"TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}"
        )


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
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for positive prediction",
    )
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
