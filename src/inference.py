from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from model import AudioResNet
from utils import (
    repo_root,
    safe_load_audio,
    ensure_mono_and_length,
    ensure_mono_and_length,
)


VERBAL_LABELS = {
    "0_background": "No whistle detected (background / ambient)",
    "1_alter_starboard": "I am altering my course to STARBOARD",
    "2_alter_port": "I am altering my course to PORT",
    "3_astern": "Engines operating ASTERN propulsion",
    "4_turn_starboard": "I intend to OVERTAKE on your STARBOARD side",
    "5_turn_port": "I intend to OVERTAKE on your PORT side",
    "6_doubt_danger": "I doubt your intentions — DANGER signal",
    "7_underway": "I am underway and making way",
    "8_nuc_maneuver": "I am a NUC vessel — MANEUVER WITH CAUTION",
    "9_overtake_stbd": "Requesting to overtake on your STARBOARD side",
    "10_overtake_port": "Requesting to overtake on your PORT side",
    "11_agree_overtake": "Agreement: you may overtake as requested",
}


def humanize_label(raw_label: str) -> str:
    """Convert stored class string into a message the judge can read."""
    if raw_label in VERBAL_LABELS:
        return VERBAL_LABELS[raw_label]
    _, _, tail = raw_label.partition("_")
    friendly = tail.replace("_", " ").strip()
    return friendly.title() if friendly else raw_label


def predict(audio_path: Path, model_path: Path, mapping_path: Path, threshold: float = 0.3) -> None:
    if not audio_path.exists():
        print(f"Error: {audio_path} does not exist.")
        sys.exit(2)
    if not (model_path.exists() and mapping_path.exists()):
        print("Error: model_artifacts are missing. Run training first.")
        sys.exit(2)

    with mapping_path.open("r", encoding="utf-8") as fh:
        idx_to_class = json.load(fh)

    device = torch.device("cpu")
    model = AudioResNet(num_classes=len(idx_to_class))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    waveform, sr = safe_load_audio(audio_path)
    waveform = ensure_mono_and_length(waveform, sr)
    input_tensor = waveform.unsqueeze(0)  # Add batch dimension

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.sigmoid(output).squeeze() # (num_classes,)

    print(f"Processing: {audio_path}")
    print("---------------------------------------")
    
    detected = []
    for idx, prob in enumerate(probabilities):
        if prob > threshold:
            class_str = str(idx)
            label = idx_to_class.get(class_str, "Unknown")
            detected.append((label, prob.item()))
            
    if not detected:
        print("NO SIGNAL DETECTED (Background)")
    else:
        for label, conf in detected:
            print(f"DETECTED: {humanize_label(label)} ({conf*100:.1f}%)")
            
    print("---------------------------------------")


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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predict(Path(args.input_file), args.model_path, args.mapping_path, args.threshold)


if __name__ == "__main__":
    main()
