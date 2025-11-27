from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Dict, Sequence

from pydub import AudioSegment

from audio_utils import (
    BACKGROUND_SEGMENT_MS,
    HORN_PITCH_JITTER_SEMITONES,
    SAMPLE_RATE,
    augment_horn,
    build_background_pool,
    choose_random_clip,
    discover_background_files,
    discover_horn_files,
    get_random_slice,
    load_audio_files_list,
    select_background_segment,
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR.parent / "dataset_output"

# Per-class sample counts to balance data (background dominates real world).
SAMPLES_PER_CLASS: Dict[str, int] = {
    "0_background": 600,
}  # Other classes default to DEFAULT_SAMPLES_PER_CLASS.
DEFAULT_SAMPLES_PER_CLASS = 200

# If you add more horn files, use the "horn_*.wav" naming convention.
DEFAULT_HORN_FILES: Sequence[str] = [
    "horn_1.wav",
    "horn_2.wav",
]

# S = Short (about 1s), L = Long (about 5-6s), G = Gap (about 1s).
PATTERNS: Dict[str, Sequence[str]] = {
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
# Sample generation
# -----------------------------
def generate_sample(
    horns: Sequence[AudioSegment],
    background_pool: Sequence[AudioSegment],
    class_name: str,
    pattern: Sequence[str],
) -> AudioSegment:
    """Create a single synthetic sample following the timing pattern."""
    # Rule 8: Padding Requirement (at least 1.0s)
    combined_signal = AudioSegment.silent(duration=random.randint(1000, 1500))

    # Select and augment a single horn for this entire clip
    selected_horn = augment_horn(
        choose_random_clip(horns), semitone_range=HORN_PITCH_JITTER_SEMITONES
    )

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

    bg_noise = select_background_segment(background_pool, len(combined_signal))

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
            import math
            gain_change_db = 20 * math.log10(target_ratio)
            bg_noise = bg_noise.apply_gain(gain_change_db)
            
        final_audio = bg_noise.overlay(signal_with_gain)

    return final_audio


# -----------------------------
# Main script
# -----------------------------
def main() -> None:
    horns = load_audio_files_list(discover_horn_files(DEFAULT_HORN_FILES))
    backgrounds = load_audio_files_list(discover_background_files())
    background_pool = build_background_pool(backgrounds, segment_ms=BACKGROUND_SEGMENT_MS)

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
            sample = generate_sample(horns, background_pool, class_name, pattern)
            outfile = class_dir / f"{class_name}_{i}.wav"
            sample.set_channels(1).set_frame_rate(SAMPLE_RATE).export(
                outfile, format="wav"
            )

    print("Generation complete.")


if __name__ == "__main__":
    main()
