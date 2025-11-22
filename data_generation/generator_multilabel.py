"""
Multi-Vessel Synthetic Data Generator for COLREGs.
Generates audio scenes with 1-3 overlapping vessel signals using physics-based perturbations.
"""
import random
import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from pydub import AudioSegment

# Paths
SEED = 42
BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "source_audio"
OUTPUT_DIR = BASE_DIR.parent / "dataset_multilabel"

SAMPLE_RATE = 22_050
TOTAL_SAMPLES = 5000

# Source files
DEFAULT_HORN_FILES = ["horn_synthetic_1_low.wav", "horn_synthetic_2_high.wav"]

# Patterns (S=Short, L=Long, G=Gap, G2=Long Gap)
PATTERNS: Dict[int, List[str]] = {
    0: [], # Background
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


def discover_background_files() -> List[str]:
    """
    Use all WAV files that do NOT start with 'horn' as potential background/noise.
    This picks up any ambient files dropped into source_audio without code edits.
    """
    candidates = sorted(SOURCE_DIR.glob("*.wav"))
    backgrounds = [p.name for p in candidates if not p.name.lower().startswith("horn")]
    if not backgrounds:
        raise RuntimeError(
            f"No background WAV files found in {SOURCE_DIR} (files not starting with 'horn')."
        )
    return backgrounds


def discover_horn_files() -> List[str]:
    """
    Use all WAV files starting with 'horn' as ship sources.
    Falls back to DEFAULT_HORN_FILES if discovery is empty.
    """
    candidates = sorted(SOURCE_DIR.glob("horn*.wav"))
    horns = [p.name for p in candidates]
    if horns:
        return horns
    return list(DEFAULT_HORN_FILES)

def get_random_slice(audio: AudioSegment, duration_ms: int) -> AudioSegment:
    if len(audio) <= duration_ms:
        return audio
    start = random.randint(0, len(audio) - duration_ms)
    return audio[start : start + duration_ms]

def choose_random_clip(clips: Sequence[AudioSegment]) -> AudioSegment:
    return random.choice(clips)

def create_ship_instance(base_horn: AudioSegment) -> AudioSegment:
    """Apply physics-based perturbations to create a unique ship instance."""
    # 1. Pitch Shift (Speed change affects pitch)
    # 0.95x to 1.05x speed
    speed = random.uniform(0.95, 1.05)
    # pydub doesn't have a direct speedup that preserves pitch, but speedup changes both.
    # speedup method in pydub might drop chunks. 
    # For simple pitch/speed variation, we can use frame_rate override trick or speedup.
    # Let's use the frame_rate trick for smooth pitch shift without artifacts.
    new_rate = int(base_horn.frame_rate * speed)
    instance = base_horn._spawn(base_horn.raw_data, overrides={"frame_rate": new_rate})
    instance = instance.set_frame_rate(base_horn.frame_rate)

    # 2. Volume Shift (Distance)
    # -2dB (close) to -15dB (far)
    gain = random.uniform(-15, -2)
    instance = instance.apply_gain(gain)
    
    return instance

def generate_pattern_audio(
    instance: AudioSegment,
    pattern: List[str]
) -> AudioSegment:
    """Generate the audio sequence for a specific pattern using a ship instance."""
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

def generate_scene(
    horns: List[AudioSegment],
    backgrounds: List[AudioSegment],
    sample_id: int
) -> Tuple[AudioSegment, str]:
    
    # 20 second background
    bg_duration = 20000
    bg_noise = get_random_slice(choose_random_clip(backgrounds), bg_duration)
    while len(bg_noise) < bg_duration:
        bg_noise += bg_noise
    bg_noise = bg_noise[:bg_duration]
    
    final_mix = bg_noise
    active_labels = set()
    
    # Determine number of ships
    # 30% Background only (0 ships) - actually user said weights: 50% Single, 30% Background, 20% Multi
    # Let's map:
    # 0-30: Background (0 ships)
    # 31-80: Single (1 ship)
    # 81-100: Multi (2-3 ships)
    
    roll = random.randint(1, 100)
    if roll <= 30:
        num_ships = 0
        active_labels.add(0)
    elif roll <= 80:
        num_ships = 1
    else:
        num_ships = random.randint(2, 3)
        
    # Generate ships
    for _ in range(num_ships):
        # Pick class (1-11)
        class_id = random.randint(1, 11)
        active_labels.add(class_id)
        
        # Pick horn source and create instance
        base_horn = choose_random_clip(horns)
        ship_instance = create_ship_instance(base_horn)
        
        # Generate pattern
        pattern_audio = generate_pattern_audio(ship_instance, PATTERNS[class_id])
        
        # Overlay at random offset
        # Ensure it fits within the 20s clip if possible, or at least starts within first 5s
        max_offset = 5000 # 5 seconds
        offset = random.randint(0, max_offset)
        
        final_mix = final_mix.overlay(pattern_audio, position=offset)
        
    # Construct filename
    # sample_{id}_labels_{c1}_{c2}.wav
    sorted_labels = sorted(list(active_labels))
    label_str = "_".join(map(str, sorted_labels))
    filename = f"sample_{sample_id:04d}_labels_{label_str}.wav"
    
    return final_mix, filename

def main():
    random.seed(SEED)
    horns = load_audio_files(discover_horn_files())
    backgrounds = load_audio_files(discover_background_files())
    
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    print(f"Generating {TOTAL_SAMPLES} samples into {OUTPUT_DIR} (old data cleared)...")
    
    for i in range(TOTAL_SAMPLES):
        audio, filename = generate_scene(horns, backgrounds, i)
        outfile = OUTPUT_DIR / filename
        audio.set_channels(1).set_frame_rate(SAMPLE_RATE).export(outfile, format="wav")
        
        if (i + 1) % 100 == 0:
            print(f"Generated {i + 1} samples...")
            
    print("Generation complete.")

if __name__ == "__main__":
    main()
