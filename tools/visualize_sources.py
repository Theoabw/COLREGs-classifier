"""
Quick waveform + spectrogram visualizer for source horns/backgrounds.

Usage:
  python tools/visualize_sources.py [--root data_generation/source_audio] horn_synthetic_1_low_v1.wav [...]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "data_generation" / "source_audio"
DEFAULT_FILES = [
    "horn_synthetic_1_low_v1.wav",
    "horn_synthetic_1_low_v2.wav",
    "horn_synthetic_1_low_v3.wav",
    "horn_synthetic_2_mid_v1.wav",
    "horn_synthetic_2_mid_v2.wav",
    "horn_synthetic_2_mid_v3.wav",
    "horn_synthetic_3_high_v1.wav",
    "horn_synthetic_3_high_v2.wav",
    "horn_synthetic_3_high_v3.wav",
    "sea_wind.wav",
]
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "visualizations" / "sources"


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, always_2d=False)
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    return data.astype(np.float32), sr


def plot_wave_and_spec(audio: np.ndarray, sr: int, title: str, outfile: Path) -> None:
    outfile.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_w, ax_s) = plt.subplots(2, 1, figsize=(10, 6), constrained_layout=True)

    t = np.arange(len(audio)) / sr
    ax_w.plot(t, audio, linewidth=0.8)
    ax_w.set_title(f"{title} - Waveform")
    ax_w.set_xlabel("Time (s)")
    ax_w.set_ylabel("Amplitude")

    n_fft = 1024
    hop = 256
    spec = np.abs(np.fft.rfft(audio, n=n_fft))
    ax_s.specgram(audio, NFFT=n_fft, Fs=sr, noverlap=n_fft - hop, cmap="magma")
    ax_s.set_title(f"{title} - Spectrogram")
    ax_s.set_xlabel("Time (s)")
    ax_s.set_ylabel("Frequency (Hz)")

    fig.suptitle(title, fontsize=12)
    fig.savefig(outfile, dpi=150)
    plt.close(fig)


def visualize_files(root: Path, files: Iterable[Path]) -> List[Path]:
    saved: List[Path] = []
    for f in files:
        path = f if f.is_absolute() else root / f
        audio, sr = load_audio(path)
        title = f"{path.name} @ {sr}Hz"
        outfile = OUTPUT_DIR / f"{path.stem}.png"
        plot_wave_and_spec(audio, sr, title, outfile)
        saved.append(outfile)
    return saved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize horn/background sources as waveform + spectrogram.")
    parser.add_argument(
        "files",
        nargs="*",
        default=None,
        help="WAV filenames (relative to --root or absolute paths). Defaults to core synthetic sources.",
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Root directory for relative file paths.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = [Path(f) for f in (args.files if args.files else DEFAULT_FILES)]
    saved = visualize_files(args.root, files)
    for out in saved:
        print(f"Saved: {out}")


if __name__ == "__main__":
    main()
