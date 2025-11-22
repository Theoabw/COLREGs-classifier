"""
Multi-Vessel Synthetic Data Generator for COLREGs.
Generates audio scenes with 1-3 overlapping vessel signals using physics-based perturbations.
"""
import random
import shutil
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import librosa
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

def measure_pitch(filepath: Path) -> float:
    """
    Measure the fundamental frequency (f0) of an audio file using librosa.pyin.
    Returns the median pitch in Hz.
    """
    y, sr = librosa.load(filepath, sr=None)
    # Trim silence to focus on the horn
    y, _ = librosa.effects.trim(y)
    
    # Estimate pitch
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y, 
        fmin=librosa.note_to_hz('C2'), 
        fmax=librosa.note_to_hz('C6')
    )
    
    # Filter out unvoiced parts
    valid_f0 = f0[voiced_flag]
    if len(valid_f0) == 0:
        return 440.0 # Fallback if no pitch detected
        
    return float(np.median(valid_f0))

def load_audio_files(filenames: Sequence[str]) -> Dict[str, AudioSegment]:
    """Load audio files and return a dict mapped by filename."""
    tracks = {}
    for name in filenames:
        path = SOURCE_DIR / name
        if not path.exists():
            raise FileNotFoundError(f"Missing source audio: {path}")
        tracks[name] = AudioSegment.from_file(path)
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

def choose_random_clip(clips_dict: Dict[str, AudioSegment]) -> Tuple[str, AudioSegment]:
    name = random.choice(list(clips_dict.keys()))
    return name, clips_dict[name]

def create_ship_instance(
    base_horn: AudioSegment, 
    pitch_shift_semitones: float = 0.0,
    volume_gain_db: float = -5.0
) -> AudioSegment:
    """
    Apply physics-based perturbations to create a unique ship instance.
    
    Args:
        base_horn: The source audio segment.
        pitch_shift_semitones: Amount to shift pitch (Rule 1 & 2).
        volume_gain_db: Target volume gain (Rule 5).
    """
    # 1. Pitch Shift
    # Calculate speed factor from semitones: 2^(semitones/12)
    # We also add a small random jitter for realism if shift is 0, 
    # but if shift is specified, we stick close to it.
    
    semitone_jitter = random.uniform(-0.5, 0.5)
    total_semitones = pitch_shift_semitones + semitone_jitter
    speed = 2 ** (total_semitones / 12.0)
    
    # Apply speed/pitch change via frame rate trick
    new_rate = int(base_horn.frame_rate * speed)
    instance = base_horn._spawn(base_horn.raw_data, overrides={"frame_rate": new_rate})
    instance = instance.set_frame_rate(base_horn.frame_rate)

    # 2. Volume Shift (Distance)
    # Apply the requested gain
    instance = instance.apply_gain(volume_gain_db)
    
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
    horns: Dict[str, AudioSegment],
    horn_pitches: Dict[str, float],
    backgrounds: Dict[str, AudioSegment],
    sample_id: int
) -> Tuple[AudioSegment, str]:
    
    # 20 second background
    bg_duration = 20000
    _, bg_clip = choose_random_clip(backgrounds)
    bg_noise = get_random_slice(bg_clip, bg_duration)
    while len(bg_noise) < bg_duration:
        bg_noise += bg_noise
    bg_noise = bg_noise[:bg_duration]
    
    final_mix = bg_noise
    active_labels = set()
    
    # Determine number of ships
    # 30% Background only (0 ships)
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
    active_pitches = [] # List of (pitch_hz, start_time_ms)
    ship_rms_values = [] # List of RMS values of generated ships
    
    # Rule 5: Volume Hierarchy
    roles = []
    if num_ships == 1:
        roles = [random.uniform(-1.0, 0.0)] # Single ship is primary
    elif num_ships > 1:
        # One primary
        primary_gain = random.uniform(-1.0, 0.0)
        roles.append(primary_gain)
        # Others secondary, must be at least 3dB quieter
        for _ in range(num_ships - 1):
            max_secondary = primary_gain - 3.0
            sec_gain = random.uniform(max_secondary - 5.0, max_secondary)
            roles.append(sec_gain)
            
    random.shuffle(roles)
    
    used_sources = {} # filename -> count
    ships_mixed = 0
    
    # Temporary storage for ships to mix later (for SNR calculation)
    generated_ships = [] # List of (audio_segment, start_time)
    
    for i in range(num_ships):
        # Pick class (1-11)
        class_id = random.randint(1, 11)
        
        # Pick horn source
        source_name, base_horn = choose_random_clip(horns)
        base_pitch = horn_pitches.get(source_name, 440.0)
        
        # Rule 2: Distinct Timbre Mandate
        force_shift = 0.0
        if source_name in used_sources:
            force_shift = random.choice([-4.0, 4.0])
        used_sources[source_name] = used_sources.get(source_name, 0) + 1
        
        # Rule 1: Dynamic Spectral Collision Avoidance
        candidate_pitch = base_pitch * (2 ** (force_shift / 12.0))
        
        # Check collision
        collision = True
        attempts = 0
        final_shift = force_shift
        
        while collision and attempts < 10:
            collision = False
            for existing_pitch, _ in active_pitches:
                if existing_pitch == 0: continue
                semitone_diff = 12 * np.log2(candidate_pitch / existing_pitch)
                
                if abs(semitone_diff) < 2.5:
                    collision = True
                    shift_dir = 1 if semitone_diff >= 0 else -1
                    extra_shift = shift_dir * 3.0
                    final_shift += extra_shift
                    candidate_pitch = base_pitch * (2 ** (final_shift / 12.0))
                    break
            attempts += 1
            
        # Create instance
        ship_instance = create_ship_instance(base_horn, pitch_shift_semitones=final_shift, volume_gain_db=roles[i])
        
        # Generate pattern
        pattern_audio = generate_pattern_audio(ship_instance, PATTERNS[class_id])
        pattern_dur = len(pattern_audio)
        
        # Rule 4 & 8: Pattern Integrity & Padding
        min_start = 1000
        max_start = 19000 - pattern_dur
        
        if max_start < min_start:
            continue
            
        # Rule 3: No-Phasing
        valid_start = False
        start_attempts = 0
        start_time = 0
        
        while not valid_start and start_attempts < 20:
            start_time = random.randint(min_start, max_start)
            valid_start = True
            for _, existing_start in active_pitches:
                 if abs(start_time - existing_start) < 500:
                     valid_start = False
                     break
            start_attempts += 1
            
        if not valid_start:
             continue
             
        # Success - add ship
        active_labels.add(class_id)
        active_pitches.append((candidate_pitch, start_time))
        generated_ships.append((pattern_audio, start_time))
        ship_rms_values.append(pattern_audio.rms)
        ships_mixed += 1

    # Rule 6: Signal-to-Noise Ratio (SNR) Clamp
    if ships_mixed > 0:
        min_ship_rms = min(ship_rms_values)
        # SNR > 1.2 => Signal / Noise > 1.2 => Noise < Signal / 1.2
        max_noise_rms = min_ship_rms / 1.2
        
        current_noise_rms = bg_noise.rms
        if current_noise_rms > max_noise_rms and current_noise_rms > 0:
            target_ratio = max_noise_rms / current_noise_rms
            gain_change_db = 20 * np.log10(target_ratio)
            bg_noise = bg_noise.apply_gain(gain_change_db)
            
    # Final Mix
    final_mix = bg_noise
    for ship_audio, start_time in generated_ships:
        final_mix = final_mix.overlay(ship_audio, position=start_time)
        
    # Construct filename
    sorted_labels = sorted(list(active_labels))
    label_str = "_".join(map(str, sorted_labels))
    filename = f"sample_{sample_id:04d}_labels_{label_str}.wav"
    
    return final_mix, filename

def main():
    random.seed(SEED)
    horns = load_audio_files(discover_horn_files())
    backgrounds = load_audio_files(discover_background_files())
    
    # Pre-calculate pitches for Rule 1
    print("Pre-calculating horn pitches...")
    horn_pitches = {}
    for name in horns:
        path = SOURCE_DIR / name
        horn_pitches[name] = measure_pitch(path)
        print(f"  {name}: {horn_pitches[name]:.1f} Hz")
    
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    print(f"Generating {TOTAL_SAMPLES} samples into {OUTPUT_DIR} (old data cleared)...")
    
    for i in range(TOTAL_SAMPLES):
        audio, filename = generate_scene(horns, horn_pitches, backgrounds, i)
        outfile = OUTPUT_DIR / filename
        audio.set_channels(1).set_frame_rate(SAMPLE_RATE).export(outfile, format="wav")
        
        if (i + 1) % 100 == 0:
            print(f"Generated {i + 1} samples...")
            
    print("Generation complete.")

if __name__ == "__main__":
    main()
