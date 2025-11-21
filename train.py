import glob
import json
import os
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torch.utils.data import DataLoader, Dataset, random_split
import soundfile as sf

# -----------------------------
# Configuration
# -----------------------------
DATASET_PATH = "dataset_output"
MODEL_SAVE_PATH = "colregs_model.pth"
BATCH_SIZE = 16
LEARNING_RATE = 0.001
EPOCHS = 5
TARGET_SAMPLE_RATE = 22_050
# Max duration in seconds (approx 20s covers the longest complex signals)
MAX_DURATION_SEC = 20
MAX_SAMPLES = TARGET_SAMPLE_RATE * MAX_DURATION_SEC
NUM_WORKERS = 0  # Increase if your environment supports it


def safe_load_audio(path: str) -> Tuple[torch.Tensor, int]:
    """
    Load audio while avoiding torchcodec (Python 3.13). Uses soundfile directly.
    """
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    # soundfile returns shape (num_samples, num_channels); transpose to (channels, samples)
    waveform = torch.from_numpy(data.T)
    return waveform, sr


# -----------------------------
# Dataset
# -----------------------------
class ColregsDataset(Dataset):
    def __init__(self, root_dir: str):
        self.files = []
        self.labels = []
        self.class_to_idx = {}

        classes = sorted(
            c for c in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, c))
        )
        if not classes:
            raise RuntimeError(f"No class folders found in {root_dir}")

        for idx, class_name in enumerate(classes):
            self.class_to_idx[class_name] = idx
            class_path = os.path.join(root_dir, class_name)
            wav_files = glob.glob(os.path.join(class_path, "*.wav"))
            self.files.extend(wav_files)
            self.labels.extend([idx] * len(wav_files))

        if not self.files:
            raise RuntimeError(f"No .wav files found under {root_dir}")

        print(f"Found {len(self.files)} files across {len(classes)} classes.")
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=TARGET_SAMPLE_RATE,
            n_mels=64,
            n_fft=1024,
            hop_length=512,
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        audio_path = self.files[idx]
        label = self.labels[idx]

        waveform, sr = safe_load_audio(audio_path)

        if sr != TARGET_SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(sr, TARGET_SAMPLE_RATE)
            waveform = resampler(waveform)

        if waveform.shape[1] > MAX_SAMPLES:
            waveform = waveform[:, :MAX_SAMPLES]
        else:
            padding = MAX_SAMPLES - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, padding))

        spec = self.mel_spectrogram(waveform)
        spec = self.amplitude_to_db(spec)

        return spec, label


# -----------------------------
# Model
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
# Training
# -----------------------------
def train() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    full_dataset = ColregsDataset(DATASET_PATH)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
    )

    num_classes = len(full_dataset.class_to_idx)
    model = SimpleCNN(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / max(1, len(train_loader))
        train_acc = 100 * correct / max(1, total)

        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_loss / max(1, len(val_loader))
        val_acc = 100 * val_correct / max(1, val_total)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.2f}% | "
            f"val_loss={val_loss:.4f} acc={val_acc:.2f}%"
        )

    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

    with open("class_mapping.json", "w") as f:
        json.dump(full_dataset.idx_to_class, f)
    print("Class mapping saved to class_mapping.json")


if __name__ == "__main__":
    train()
