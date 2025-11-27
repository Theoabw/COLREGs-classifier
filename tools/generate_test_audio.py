"""
Generate test audio files for manual verification of the COLREGs classifier.
Generates one sample per class into test_files/generated.
"""
import random
from pathlib import Path
from typing import Dict, List, Sequence

from pydub import AudioSegment

# Paths
BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "data_generation" / "source_audio"
OUTPUT_DIR = BASE_DIR / "test_files" / "generated"

SAMPLE_RATE = 22_050

# Source files
HORN_FILES = ["horn_1.wav", "horn_2.wav"]
BACKGROUND_FILES = ["sea_wind.wav"]

# Patterns (S=Short, L=Long, G=Gap)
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

def load_audio_files(filenames: Sequence[str]) -> List[AudioSegment]:
    tracks = []
    for name in filenames:
        path = SOURCE_DIR / name
        if not path.exists():
            raise FileNotFoundError(f"Missing source audio: {path}")
        tracks.append(AudioSegment.from_file(path))
    return tracks

def get_random_slice(audio: AudioSegment, duration_ms: int) -> AudioSegment:
    if len(audio) <= duration_ms:
        return audio
    start = random.randint(0, len(audio) - duration_ms)
    return audio[start : start + duration_ms]

def choose_random_clip(clips: Sequence[AudioSegment]) -> AudioSegment:
    return random.choice(clips)

def generate_sample(
    horns: Sequence[AudioSegment],
    backgrounds: Sequence[AudioSegment],
    class_name: str,
    pattern: Sequence[str],
) -> AudioSegment:
    combined_signal = AudioSegment.silent(duration=1000) # 1s silence start

    for code in pattern:
        if code == "S":
            dur = 1000 # Fixed 1s for test
            combined_signal += get_random_slice(choose_random_clip(horns), dur)
        elif code == "L":
            dur = 5000 # Fixed 5s for test
            combined_signal += get_random_slice(choose_random_clip(horns), dur)
        elif code == "G":
            dur = 1000 # Fixed 1s gap
            combined_signal += AudioSegment.silent(duration=dur)
        elif code == "G2":
            dur = 3000 # Fixed 3s gap
            combined_signal += AudioSegment.silent(duration=dur)

    combined_signal += AudioSegment.silent(duration=1000) # 1s silence end

    # Background
    bg_noise = get_random_slice(choose_random_clip(backgrounds), len(combined_signal))
    while len(bg_noise) < len(combined_signal):
        bg_noise += bg_noise
    bg_noise = bg_noise[: len(combined_signal)]

    # Mix
    horn_gain = -5 # Clear signal for testing
    if class_name == "0_background":
        final_audio = bg_noise
    else:
        final_audio = bg_noise.overlay(combined_signal + horn_gain)

    return final_audio

def main():
    random.seed(42) # Reproducible
    horns = load_audio_files(HORN_FILES)
    backgrounds = load_audio_files(BACKGROUND_FILES)

    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    print(f"Generating test files in {OUTPUT_DIR}...")

    for class_name, pattern in PATTERNS.items():
        print(f"Generating {class_name}...")
        sample = generate_sample(horns, backgrounds, class_name, pattern)
        outfile = OUTPUT_DIR / f"test_{class_name}.wav"
        sample.set_channels(1).set_frame_rate(SAMPLE_RATE).export(outfile, format="wav")

    print("Done!")

if __name__ == "__main__":
    main()
