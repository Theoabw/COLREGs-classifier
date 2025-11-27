"""
Generate multi-label test audio files for manual verification.
Specifically forces overlapping signals (2-3 ships) to test the "Cocktail Party" capabilities.
"""
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from pydub import AudioSegment

# Reuse logic from generator_multilabel if possible, or duplicate for standalone simplicity
# duplicating key parts to ensure this script is standalone and easy to run

# Paths
BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "data_generation" / "source_audio"
OUTPUT_DIR = BASE_DIR / "test_files" / "generated_multilabel"

SAMPLE_RATE = 22_050
NUM_TEST_SAMPLES = 20

# Source files
# Avoid horn_1/horn_2 for test data to prevent overlap with training horns
HORN_FILES = ["horn_3.wav", "horn_4.wav", "horn_5.wav"]
BACKGROUND_FILES = ["sea_wind.wav"]

# Patterns
PATTERNS: Dict[int, List[str]] = {
    0: [],
    1: ["S"],
    2: ["S", "G", "S"],
    3: ["S", "G", "S", "G", "S"],
    4: ["S", "G", "S", "G", "S", "G", "S", "G2", "S"],
    5: ["S", "G", "S", "G", "S", "G", "S", "G2", "S", "G", "S"],
    6: ["S", "G", "S", "G", "S", "G", "S", "G", "S"],
    7: ["L"],
    8: ["L", "G", "S", "G", "S"],
    9: ["L", "G", "L", "G", "S"],
    10: ["L", "G", "L", "G", "S", "G", "S"],
    11: ["L", "G", "S", "G", "L", "G", "S"],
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

def create_ship_instance(base_horn: AudioSegment) -> AudioSegment:
    # Pitch Shift
    speed = random.uniform(0.95, 1.05)
    new_rate = int(base_horn.frame_rate * speed)
    instance = base_horn._spawn(base_horn.raw_data, overrides={"frame_rate": new_rate})
    instance = instance.set_frame_rate(base_horn.frame_rate)

    # Volume Shift
    gain = random.uniform(-15, -2)
    instance = instance.apply_gain(gain)
    return instance

def generate_pattern_audio(instance: AudioSegment, pattern: List[str]) -> AudioSegment:
    signal = AudioSegment.empty()
    for code in pattern:
        if code == "S":
            dur = random.randint(800, 1200)
            signal += get_random_slice(instance, dur)
        elif code == "L":
            dur = random.randint(4000, 6000)
            signal += get_random_slice(instance, dur)
        elif code == "G":
            dur = random.randint(800, 1200)
            signal += AudioSegment.silent(duration=dur)
        elif code == "G2":
            dur = random.randint(2500, 3500)
            signal += AudioSegment.silent(duration=dur)
    return signal

def generate_multilabel_sample(
    horns: List[AudioSegment],
    backgrounds: List[AudioSegment],
    sample_id: int
) -> Tuple[AudioSegment, str]:
    
    bg_duration = 20000
    bg_noise = get_random_slice(choose_random_clip(backgrounds), bg_duration)
    while len(bg_noise) < bg_duration:
        bg_noise += bg_noise
    bg_noise = bg_noise[:bg_duration]
    
    final_mix = bg_noise
    active_labels = set()
    
    # Force 2 or 3 ships for this test script
    num_ships = random.randint(2, 3)
    
    for _ in range(num_ships):
        class_id = random.randint(1, 11)
        active_labels.add(class_id)
        
        base_horn = choose_random_clip(horns)
        ship_instance = create_ship_instance(base_horn)
        pattern_audio = generate_pattern_audio(ship_instance, PATTERNS[class_id])
        
        # Random offset within first 10s to ensure overlap potential
        offset = random.randint(0, 5000)
        final_mix = final_mix.overlay(pattern_audio, position=offset)
        
    sorted_labels = sorted(list(active_labels))
    label_str = "_".join(map(str, sorted_labels))
    filename = f"test_multi_{sample_id:02d}_labels_{label_str}.wav"
    
    return final_mix, filename

def main():
    random.seed(123) # Different seed
    horns = load_audio_files(HORN_FILES)
    backgrounds = load_audio_files(BACKGROUND_FILES)
    
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    print(f"Generating {NUM_TEST_SAMPLES} multi-label test samples into {OUTPUT_DIR}...")
    
    for i in range(NUM_TEST_SAMPLES):
        audio, filename = generate_multilabel_sample(horns, backgrounds, i)
        outfile = OUTPUT_DIR / filename
        audio.set_channels(1).set_frame_rate(SAMPLE_RATE).export(outfile, format="wav")
        print(f"Generated {filename}")
            
    print("Done!")

if __name__ == "__main__":
    main()
