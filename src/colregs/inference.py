from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torchaudio  # noqa: E402

from . import audio, labels
from .config import MAX_SAMPLES, TARGET_SAMPLE_RATE
from .logging_utils import get_logger
from .model import AudioResNet


@dataclass
class Detection:
    class_idx: int
    label: str
    confidence: float
    span: tuple[int, int]
    window_idx: int


class GradCAM:
    """Minimal Grad-CAM helper for the last conv layer of ResNet."""

    def __init__(self, model: AudioResNet) -> None:
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer = self.model.resnet.layer4[-1].conv2
        target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()
        output.register_hook(self._save_gradient_tensor)

    def _save_gradient_tensor(self, grad) -> None:
        self.gradients = grad.detach()

    def compute_cam(self, class_score: torch.Tensor) -> torch.Tensor:
        """Backpropagate a single logit and return normalized CAM."""
        if self.activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations")

        self.model.zero_grad()
        class_score.backward(retain_graph=True)

        if self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture gradients")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))

        if cam.shape[0] > 1:
            idx = self.gradients.view(self.gradients.shape[0], -1).sum(dim=1).abs().argmax()
            cam = cam[idx]
        else:
            cam = cam[0]

        cam = cam.squeeze(0)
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


def load_model(model_path: Path, idx_to_class: dict[int, str]) -> AudioResNet:
    """Load the trained model on CPU for inference."""
    device = torch.device("cpu")
    model = AudioResNet(num_classes=len(idx_to_class))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def prepare_windows_from_file(audio_path: Path, window_stride_sec: float) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """Load audio and cut into sliding windows ready for the model."""
    waveform, sr = audio.safe_load_audio(audio_path)
    try:
        return prepare_windows(waveform, sr, window_stride_sec)
    except ValueError as exc:
        print(str(exc))
        sys.exit(2)


def prepare_windows(
    waveform: torch.Tensor, sr: int, window_stride_sec: float
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    """
    Convert a waveform into sliding windows sized for the model.
    Returns stacked input tensor (num_windows, 1, samples) and their spans.
    """
    waveform = audio.to_mono_and_resample(waveform, sr)

    stride_samples = int(window_stride_sec * TARGET_SAMPLE_RATE)
    if stride_samples <= 0:
        raise ValueError("Error: window stride must be positive.")

    window_waveforms, spans = audio.create_windows(waveform, stride_samples)
    input_tensor = torch.stack(window_waveforms, dim=0)
    return input_tensor, spans


def collect_detections(
    max_probs: torch.Tensor,
    best_windows: torch.Tensor,
    idx_to_class: dict[int, str],
    spans: list[tuple[int, int]],
    threshold: float,
) -> list[Detection]:
    detections: list[Detection] = []
    for idx, prob in enumerate(max_probs):
        if prob < threshold:
            continue

        window_idx = int(best_windows[idx].item())
        span = spans[window_idx]
        label = idx_to_class.get(idx, labels.normalize_class_label(str(idx)))
        detections.append(
            Detection(
                class_idx=idx,
                label=label,
                confidence=prob.item(),
                span=span,
                window_idx=window_idx,
            )
        )
    return detections


def determine_cam_targets(
    detections: list[Detection],
    probabilities: torch.Tensor,
    spans: list[tuple[int, int]],
    idx_to_class: dict[int, str],
) -> list[Detection]:
    """Pick detections to visualize; fallback to top class if none over threshold."""
    if detections:
        return detections

    overall_probs = probabilities.max(dim=0).values
    top_idx = int(torch.argmax(overall_probs).item())
    top_window = int(torch.argmax(probabilities[:, top_idx]).item())
    span = spans[top_window]
    fallback_label = idx_to_class.get(top_idx, labels.normalize_class_label(str(top_idx)))
    print("No labels above threshold; saving Grad-CAM for top class instead.")
    return [
        Detection(
            class_idx=top_idx,
            label=fallback_label,
            confidence=overall_probs[top_idx].item(),
            span=span,
            window_idx=top_window,
        )
    ]


def print_detections(detections: list[Detection]) -> None:
    if not detections:
        print("NO SIGNAL DETECTED [Class 0] (Background)")
        return

    for detection in detections:
        start_sec = detection.span[0] / TARGET_SAMPLE_RATE
        end_sec = detection.span[1] / TARGET_SAMPLE_RATE
        print(
            f"DETECTED [Class {detection.class_idx}]: {labels.humanize_label(detection.label)} ({detection.confidence*100:.1f}%) "
            f"[{start_sec:.1f}s-{end_sec:.1f}s]"
        )


def predict(
    audio_path: Path,
    model_path: Path,
    mapping_path: Path,
    threshold: float = 0.3,
    save_cam_dir: Path | None = None,
    window_stride_sec: float = 10.0,
) -> None:
    logger = get_logger(__name__)
    if not audio_path.exists():
        print(f"Error: {audio_path} does not exist.")
        sys.exit(2)
    if not (model_path.exists() and mapping_path.exists()):
        print("Error: model_artifacts are missing. Run training first.")
        sys.exit(2)

    idx_to_class = labels.load_class_mapping(mapping_path)
    logger.info("Loaded class mapping with %d classes", len(idx_to_class))
    model = load_model(model_path, idx_to_class)
    logger.info("Model loaded from %s", model_path)
    input_tensor, spans = prepare_windows_from_file(audio_path, window_stride_sec)
    logger.info("Prepared %d window(s) from %s (stride %.1fs)", input_tensor.shape[0], audio_path, window_stride_sec)

    cam_helper = GradCAM(model) if save_cam_dir else None

    output = model(input_tensor)
    probabilities = torch.sigmoid(output)
    max_probs, best_windows = torch.max(probabilities, dim=0)

    print(f"Processing: {audio_path}")
    print("---------------------------------------")

    detections = collect_detections(max_probs, best_windows, idx_to_class, spans, threshold)
    print_detections(detections)

    if save_cam_dir and cam_helper:
        cam_targets = determine_cam_targets(detections, probabilities, spans, idx_to_class)

        for detection in cam_targets:
            window_waveform = input_tensor[detection.window_idx]
            mel_spec = model.mel_spectrogram(window_waveform)
            mel_db = model.amplitude_to_db(mel_spec).squeeze(0).cpu()

            class_score = output[detection.window_idx, detection.class_idx]
            cam = cam_helper.compute_cam(class_score)
            outfile = save_cam_dir / f"{audio_path.stem}_class-{detection.label}_window{detection.window_idx}.png"
            overlay_and_save_cam(
                mel_db,
                cam.cpu(),
                outfile,
                title=f"[{detection.class_idx}] {labels.humanize_label(detection.label)} ({detection.confidence*100:.1f}%)",
            )
            print(f"Grad-CAM saved to: {outfile}")

    print("---------------------------------------")
