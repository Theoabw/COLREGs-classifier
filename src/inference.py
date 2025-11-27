from __future__ import annotations

import argparse
from pathlib import Path

from colregs import inference as core_inference
from colregs.config import repo_root


def parse_args() -> argparse.Namespace:
    root = repo_root()
    parser = argparse.ArgumentParser(description="COLREGs horn signal classifier")
    parser.add_argument("input_file", help="Path to the .wav file to classify")
    parser.add_argument(
        "--model-path",
        default=root / "model_artifacts/colregs_model.pth",
        type=Path,
        help="Path to trained .pth weights",
    )
    parser.add_argument(
        "--mapping-path",
        default=root / "model_artifacts/class_mapping.json",
        type=Path,
        help="Path to class_mapping.json",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Confidence threshold for detection (default: 0.3)",
    )
    parser.add_argument(
        "--save-cam-dir",
        type=Path,
        default=None,
        help="Optional folder to save Grad-CAM overlays for predicted classes",
    )
    parser.add_argument(
        "--window-stride",
        type=float,
        default=10.0,
        help="Sliding window stride in seconds when audio exceeds 20s (default: 10s)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    core_inference.predict(
        Path(args.input_file),
        args.model_path,
        args.mapping_path,
        args.threshold,
        args.save_cam_dir,
        args.window_stride,
    )


if __name__ == "__main__":
    main()
