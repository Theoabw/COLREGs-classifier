import argparse
import json
import os
import sys

import torch
import torch.nn as nn
import torchaudio
import soundfile as sf

# -----------------------------
# Configuration
# -----------------------------
MODEL_PATH = "colregs_model.pth"
MAPPING_PATH = "class_mapping.json"
TARGET_SAMPLE_RATE = 22_050
MAX_DURATION_SEC = 20  # must match train.py
MAX_SAMPLES = TARGET_SAMPLE_RATE * MAX_DURATION_SEC


# -----------------------------
# Model Architecture
# (must match train.py exactly)
# -----------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 8))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.adaptive_pool(x)
        x = self.classifier(x)
        return x


# -----------------------------
# Preprocessing
# -----------------------------
def safe_load_audio(path: str):
    """Load audio without torchcodec (uses soundfile)."""
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    waveform = torch.from_numpy(data.T)  # (channels, samples)
    return waveform, sr


def preprocess_audio(audio_path: str) -> torch.Tensor:
    """Load audio and return mel spectrogram tensor ready for the model."""
    try:
        waveform, sr = safe_load_audio(audio_path)
    except Exception as exc:
        print(f"Error: Could not load file {audio_path}. {exc}")
        sys.exit(1)

    if waveform.shape[0] > 1:  # mix stereo to mono
        waveform = torch.mean(waveform, dim=0, keepdim=True)

    if sr != TARGET_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, TARGET_SAMPLE_RATE)
        waveform = resampler(waveform)

    if waveform.shape[1] > MAX_SAMPLES:
        waveform = waveform[:, :MAX_SAMPLES]
    else:
        padding = MAX_SAMPLES - waveform.shape[1]
        waveform = torch.nn.functional.pad(waveform, (0, padding))

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=TARGET_SAMPLE_RATE,
        n_mels=64,
        n_fft=1024,
        hop_length=512,
    )
    db_transform = torchaudio.transforms.AmplitudeToDB()

    spec = mel_transform(waveform)
    spec = db_transform(spec)
    return spec.unsqueeze(0)  # add batch dim


# -----------------------------
# Inference
# -----------------------------
def predict(audio_path: str) -> None:
    if not (os.path.exists(MODEL_PATH) and os.path.exists(MAPPING_PATH)):
        print("Error: Model files not found. Did you run train.py?")
        sys.exit(1)

    with open(MAPPING_PATH, "r") as f:
        idx_to_class = json.load(f)

    device = torch.device("cpu")
    num_classes = len(idx_to_class)
    model = SimpleCNN(num_classes=num_classes)

    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
    except Exception as exc:
        print(f"Error loading model weights: {exc}")
        sys.exit(1)

    input_tensor = preprocess_audio(audio_path)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        confidence, predicted_idx = torch.max(probabilities, 1)
        class_idx_str = str(predicted_idx.item())
        predicted_label = idx_to_class.get(class_idx_str, "Unknown")
        top3_prob, top3_idx = torch.topk(probabilities, 3)

    print(f"File: {audio_path}")
    print(f"Detected Signal: {predicted_label}")
    print(f"Confidence: {confidence.item() * 100:.1f}%")
    # Uncomment for debugging top-3
    # print("Top 3 candidates:")
    # for i in range(3):
    #     idx = str(top3_idx[0][i].item())
    #     prob = top3_prob[0][i].item()
    #     print(f"  {idx_to_class.get(idx, 'Unknown')}: {prob * 100:.1f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="Maritime Signal Classifier")
    parser.add_argument("input_file", help="Path to the .wav file to classify")
    args = parser.parse_args()
    predict(args.input_file)


if __name__ == "__main__":
    main()
