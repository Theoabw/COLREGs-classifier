from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import AudioResNet
from utils import (
    repo_root,
    safe_load_audio,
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


class GradCAM:
    """Minimal Grad-CAM helper for the last conv layer of ResNet."""

    def __init__(self, model: AudioResNet) -> None:
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer = self.model.resnet.layer4[-1].conv2
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def compute_cam(self, class_score: torch.Tensor) -> torch.Tensor:
        """Backpropagate a single logit and return normalized CAM."""
        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")
        self.model.zero_grad()
        class_score.backward(retain_graph=True)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = cam.squeeze(0).squeeze(0)
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def overlay_and_save_cam(
    mel_db: torch.Tensor, cam: torch.Tensor, outfile: Path, title: str
) -> None:
    """
    Overlay CAM heatmap on top of the mel spectrogram and save to disk.
    mel_db: tensor shape (n_mels, time)
    cam: tensor shape (H, W) before resizing
    """
    outfile.parent.mkdir(parents=True, exist_ok=True)
    cam_resized = F.interpolate(
        cam.unsqueeze(0).unsqueeze(0),
        size=mel_db.shape,
        mode="bilinear",
        align_corners=False,
    ).squeeze()

    plt.figure(figsize=(10, 4))
    plt.imshow(mel_db.numpy(), origin="lower", aspect="auto", cmap="magma")
    plt.imshow(cam_resized.numpy(), origin="lower", aspect="auto", cmap="jet", alpha=0.35)
    plt.title(title)
    plt.xlabel("Time frames")
    plt.ylabel("Mel bins")
    plt.tight_layout()
    plt.savefig(outfile, dpi=150)
    plt.close()


def predict(
    audio_path: Path,
    model_path: Path,
    mapping_path: Path,
    threshold: float = 0.3,
    save_cam_dir: Path | None = None,
) -> None:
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

    cam_helper = GradCAM(model) if save_cam_dir else None

    output = model(input_tensor)
    probabilities = torch.sigmoid(output).squeeze()  # (num_classes,)

    print(f"Processing: {audio_path}")
    print("---------------------------------------")
    
    detected = []
    for idx, prob in enumerate(probabilities):
        if prob > threshold:
            class_str = str(idx)
            label = idx_to_class.get(class_str, "Unknown")
            detected.append((idx, label, prob.item()))
            
    if not detected:
        print("NO SIGNAL DETECTED (Background)")
    else:
        for _, label, conf in detected:
            print(f"DETECTED: {humanize_label(label)} ({conf*100:.1f}%)")

    if save_cam_dir:
        cam_targets = detected
        if not cam_targets:
            # Fall back to top logit so we always produce a visualization
            top_idx = int(torch.argmax(probabilities).item())
            cam_targets = [(top_idx, idx_to_class.get(str(top_idx), "Unknown"), probabilities[top_idx].item())]
            print("No labels above threshold; saving Grad-CAM for top class instead.")

        mel_spec = model.mel_spectrogram(waveform)
        mel_db = model.amplitude_to_db(mel_spec).squeeze(0).cpu()

        for class_idx, label, conf in cam_targets:
            class_score = output[0, class_idx]
            cam = cam_helper.compute_cam(class_score)
            outfile = save_cam_dir / f"{audio_path.stem}_class-{label}.png"
            overlay_and_save_cam(
                mel_db,
                cam.cpu(),
                outfile,
                title=f"{humanize_label(label)} ({conf*100:.1f}%)",
            )
            print(f"Grad-CAM saved to: {outfile}")
            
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
    parser.add_argument(
        "--save-cam-dir",
        type=Path,
        default=None,
        help="Optional folder to save Grad-CAM overlays for predicted classes",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predict(
        Path(args.input_file),
        args.model_path,
        args.mapping_path,
        args.threshold,
        args.save_cam_dir,
    )


if __name__ == "__main__":
    main()
