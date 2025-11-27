"""Evaluation helper for the COLREGs classifier."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from sklearn.metrics import classification_report, multilabel_confusion_matrix
from torch.utils.data import DataLoader

from . import data, labels, model
from .logging_utils import get_logger


def evaluate(
    data_dir: Path,
    model_path: Path,
    mapping_path: Path,
    batch_size: int,
    num_workers: int,
    threshold: float,
) -> None:
    logger = get_logger(__name__)
    logger.info("Starting evaluation on %s", data_dir)
    dataset = data.ColregsDataset(data_dir)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    idx_to_class = labels.load_class_mapping(mapping_path)
    target_names = [labels.humanize_label(idx_to_class[i]) for i in range(len(idx_to_class))]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = model.AudioResNet(num_classes=len(idx_to_class))
    net.load_state_dict(torch.load(model_path, map_location=device))
    net.to(device)
    net.eval()
    logger.info("Model loaded from %s (device: %s)", model_path, device)

    all_labels = []
    all_preds = []
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = net(inputs)
            probs = torch.sigmoid(outputs)
            preds = (probs > threshold).float()

            all_labels.append(targets.cpu())
            all_preds.append(preds.cpu())

    y_true = torch.cat(all_labels).numpy()
    y_pred = torch.cat(all_preds).numpy()

    logger.info("Evaluated %d samples", len(y_true))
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
