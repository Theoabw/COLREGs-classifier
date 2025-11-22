from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Dict, List, Sequence

from pydub import AudioSegment

BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "source_audio"
OUTPUT_DIR = BASE_DIR.parent / "dataset_output"

# Per-class sample counts to balance data (background dominates real world).
SAMPLES_PER_CLASS: Dict[str, int] = {
    "0_background": 600,
}  # Other classes default to DEFAULT_SAMPLES_PER_CLASS.
DEFAULT_SAMPLES_PER_CLASS = 200
SAMPLE_RATE = 22_050

# If you add more horn files, use the "horn_*.wav" naming convention.
DEFAULT_HORN_FILES: Sequence[str] = [
    "horn_1.wav",
    "horn_2.wav",
]

# S = Short (about 1s), L = Long (about 5-6s), G = Gap (about 1s).
PATTERNS: Dict[str, List[str]] = {
    "0_background": [],
    "1_alter_starboard": ["S"],
    "2_alter_port": ["S", "G", "S"],
    "3_astern": ["S", "G", "S", "G", "S"],
    "4_turn_starboard": ["S", "G", "S", "G", "S", "G", "S", "G2", "S"],
    "5_turn_port": ["S", "G", "S", "G", "S", "G", "S", "G2", "S", "G", "S"],
    "6_doubt_danger": ["S", "G", "S", "G", "S", "G", "S", "G", "S"],
    "7_underway": ["L"],
    "8_nuc_maneuver": ["L", "G", "S", "G", "S"],
    "9_overtake_stbd": ["L", "G", "L", "G", "S"],
    "10_overtake_port": ["L", "G", "L", "G", "S", "G", "S"],
    "11_agree_overtake": ["L", "G", "S", "G", "L", "G", "S"],
}


# -----------------------------
# Utilities
# -----------------------------
def load_audio_files(filenames: Sequence[str]) -> List[AudioSegment]:
    """Load audio files from SOURCE_DIR, raising a helpful error if missing."""
    tracks: List[AudioSegment] = []
    for name in filenames:
        path = SOURCE_DIR / name
        if not path.exists():
            raise FileNotFoundError(
                f"Missing source audio: {path}. Place the WAV file in {SOURCE_DIR}."
            )
        try:
            tracks.append(AudioSegment.from_file(path))
        except Exception as exc:  # pragma: no cover - defensive diagnostics
            raise RuntimeError(f"Failed to load audio file: {path}") from exc
    return tracks


def discover_horn_files() -> List[str]:
    """
    Return all WAV files in source_audio that start with 'horn'.
    Falls back to DEFAULT_HORN_FILES if discovery finds nothing.
    """
    candidates = sorted(SOURCE_DIR.glob("horn*.wav"))
    horns = [p.name for p in candidates]
    if horns:
        return horns
    # Fallback to defaults for compatibility
    return list(DEFAULT_HORN_FILES)


def discover_background_files() -> List[str]:
    """
    Return all WAV files in source_audio that do NOT start with 'horn'.
    This allows dropping any ambient/noise WAVs in the folder without editing code.
    """
    candidates = sorted(SOURCE_DIR.glob("*.wav"))
    backgrounds = [p.name for p in candidates if not p.name.lower().startswith("horn")]
    if not backgrounds:
        raise RuntimeError(
            f"No background WAV files found in {SOURCE_DIR} (files not starting with 'horn')."
        )
    return backgrounds


def get_random_slice(audio: AudioSegment, duration_ms: int) -> AudioSegment:
    """Return a random slice to avoid repetition. Falls back to whole clip if too short."""
    if len(audio) <= duration_ms:
        return audio
    start = random.randint(0, len(audio) - duration_ms)
    return audio[start : start + duration_ms]


def choose_random_clip(clips: Sequence[AudioSegment]) -> AudioSegment:
    """Pick one clip from a list; raises if list is empty."""
    if not clips:
        raise ValueError("No audio clips available to choose from.")
    return random.choice(clips)


# -----------------------------
# Sample generation
# -----------------------------


def get_random_slice(audio: AudioSegment, duration_ms: int) -> AudioSegment:
    """Return a random slice to avoid repetition. Falls back to whole clip if too short."""
    if len(audio) <= duration_ms:
        return audio
    start = random.randint(0, len(audio) - duration_ms)
    return audio[start : start + duration_ms]


def choose_random_clip(clips: Sequence[AudioSegment]) -> AudioSegment:
    """Pick one clip from a list; raises if list is empty."""
    if not clips:
        raise ValueError("No audio clips available to choose from.")
    return random.choice(clips)


# -----------------------------
# Sample generation
# -----------------------------
def generate_sample(
    horns: Sequence[AudioSegment],
    backgrounds: Sequence[AudioSegment],
    class_name: str,
    pattern: Sequence[str],
) -> AudioSegment:
    """Create a single synthetic sample following the timing pattern."""
    # Rule 8: Padding Requirement (at least 1.0s)
    combined_signal = AudioSegment.silent(duration=random.randint(1000, 1500))

    # Select a single horn for this entire clip
    selected_horn = choose_random_clip(horns)

    for code in pattern:
        if code == "S":  # Short blast ~1s with jitter
            dur = random.randint(800, 1200)
            combined_signal += get_random_slice(selected_horn, dur)
        elif code == "L":  # Long blast ~5-6s with jitter
            dur = random.randint(4000, 6000)
            combined_signal += get_random_slice(selected_horn, dur)
        elif code == "G":  # Gap between blasts ~1s with jitter
            dur = random.randint(800, 1200)
            combined_signal += AudioSegment.silent(duration=dur)
        elif code == "G2":  # Distinct longer gap for compound inland signals
            dur = random.randint(2500, 3500)
            combined_signal += AudioSegment.silent(duration=dur)
        else:
            raise ValueError(f"Unknown pattern code: {code}")

    combined_signal += AudioSegment.silent(duration=random.randint(1000, 2000))

    # Background must match signal length. Loop if the slice is too short.
    bg_noise = get_random_slice(choose_random_clip(backgrounds), len(combined_signal))
    while len(bg_noise) < len(combined_signal):
        bg_noise += bg_noise
    bg_noise = bg_noise[: len(combined_signal)]

    horn_gain = random.uniform(-15, -2)  # Randomize SNR
    
    if class_name == "0_background":
        final_audio = bg_noise
    else:
        signal_with_gain = combined_signal + horn_gain
        
        # Rule 6: Signal-to-Noise Ratio (SNR) Clamp
        # SNR > 1.2 => Noise < Signal / 1.2
        signal_rms = signal_with_gain.rms
        max_noise_rms = signal_rms / 1.2
        
        current_noise_rms = bg_noise.rms
        if current_noise_rms > max_noise_rms and current_noise_rms > 0:
            target_ratio = max_noise_rms / current_noise_rms
            # Let's add numpy import or use math.log10
            import math
            gain_change_db = 20 * math.log10(target_ratio)
            bg_noise = bg_noise.apply_gain(gain_change_db)
            
        final_audio = bg_noise.overlay(signal_with_gain)

    return final_audio


# -----------------------------
# Main script
# -----------------------------
def main() -> None:
    horns = load_audio_files(discover_horn_files())
    backgrounds = load_audio_files(discover_background_files())

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    print(f"Starting data generation into {OUTPUT_DIR} (old data cleared) ...")

    for class_name, pattern in PATTERNS.items():
        class_dir = OUTPUT_DIR / class_name
        class_dir.mkdir(exist_ok=True)
        num_samples = SAMPLES_PER_CLASS.get(class_name, DEFAULT_SAMPLES_PER_CLASS)
        print(f"- {class_name}: generating {num_samples} samples")

        for i in range(num_samples):
            sample = generate_sample(horns, backgrounds, class_name, pattern)
            outfile = class_dir / f"{class_name}_{i}.wav"
            sample.set_channels(1).set_frame_rate(SAMPLE_RATE).export(
                outfile, format="wav"
            )

    print("Generation complete.")


if __name__ == "__main__":
    main()
