from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from pydub import AudioSegment

BASE_DIR = Path(__file__).resolve().parent
SOURCE_DIR = BASE_DIR / "source_audio"
BACKGROUND_SEGMENT_MS = 20_000
HORN_PITCH_JITTER_SEMITONES = 1.5
SAMPLE_RATE = 22_050


# -----------------------------
# File discovery / loading
# -----------------------------
def discover_horn_files(defaults: Sequence[str], prefix: str = "horn") -> List[str]:
    """
    Return all WAV files in source_audio that start with prefix.
    Falls back to defaults if discovery finds nothing.
    """
    candidates = sorted(SOURCE_DIR.glob(f"{prefix}*.wav"))
    horns = [p.name for p in candidates]
    if horns:
        return horns
    return list(defaults)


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


def load_audio_files_list(filenames: Sequence[str]) -> List[AudioSegment]:
    """Load audio files from SOURCE_DIR into a list."""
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


def load_audio_files_dict(filenames: Sequence[str]) -> Dict[str, AudioSegment]:
    """Load audio files from SOURCE_DIR into a dict keyed by filename."""
    tracks: Dict[str, AudioSegment] = {}
    for name in filenames:
        path = SOURCE_DIR / name
        if not path.exists():
            raise FileNotFoundError(f"Missing source audio: {path}")
        tracks[name] = AudioSegment.from_file(path)
    return tracks


# -----------------------------
# Slicing helpers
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


def choose_random_clip_with_name(
    clips_dict: Dict[str, AudioSegment],
) -> Tuple[str, AudioSegment]:
    """Pick one clip from a dict and return (name, clip)."""
    name = random.choice(list(clips_dict.keys()))
    return name, clips_dict[name]


# -----------------------------
# Horn augmentation
# -----------------------------
def apply_pitch_jitter(audio: AudioSegment, semitone_range: float) -> AudioSegment:
    """Light pitch/speed jitter without altering target frame rate."""
    shift = random.uniform(-semitone_range, semitone_range)
    factor = 2 ** (shift / 12.0)
    new_rate = int(audio.frame_rate * factor)
    pitched = audio._spawn(audio.raw_data, overrides={"frame_rate": new_rate})
    return pitched.set_frame_rate(audio.frame_rate)


def apply_random_eq(audio: AudioSegment) -> AudioSegment:
    """Random high/low-pass tilts to change timbre."""
    out = audio
    if random.random() < 0.6:
        cutoff = random.randint(1400, 3800)
        out = out.low_pass_filter(cutoff)
    if random.random() < 0.6:
        cutoff = random.randint(40, 250)
        out = out.high_pass_filter(cutoff)
    return out


def apply_random_fades(audio: AudioSegment) -> AudioSegment:
    """Vary attack/decay so blasts are not identical."""
    fade_in = random.randint(0, 120)
    fade_out = random.randint(40, 200)
    return audio.fade_in(fade_in).fade_out(fade_out)


def augment_horn(
    audio: AudioSegment, semitone_range: float = HORN_PITCH_JITTER_SEMITONES
) -> AudioSegment:
    """Aggregate horn perturbations while keeping signal recognizable."""
    augmented = apply_pitch_jitter(audio, semitone_range)
    augmented = apply_random_eq(augmented)
    augmented = apply_random_fades(augmented)
    return augmented


# -----------------------------
# Background handling
# -----------------------------
def loop_audio_to_duration(audio: AudioSegment, duration_ms: int) -> AudioSegment:
    """Tile an audio clip until it reaches the requested duration."""
    looped = AudioSegment.empty()
    while len(looped) < duration_ms:
        looped += audio
    return looped[:duration_ms]


def build_background_pool(
    backgrounds: Sequence[AudioSegment], segment_ms: int = BACKGROUND_SEGMENT_MS
) -> List[AudioSegment]:
    """
    Create a pool of background segments.
    - Short clips (< segment_ms) are looped up to segment_ms.
    - Long clips are split into segment_ms chunks so different portions get reused.
    """
    pool: List[AudioSegment] = []
    for clip in backgrounds:
        if len(clip) < segment_ms:
            pool.append(loop_audio_to_duration(clip, segment_ms))
            continue

        start_positions = list(range(0, len(clip) - segment_ms + 1, segment_ms))
        if not start_positions:
            start_positions = [0]

        last_start = len(clip) - segment_ms
        if start_positions[-1] != last_start:
            start_positions.append(last_start)

        for start in start_positions:
            pool.append(clip[start : start + segment_ms])

    if not pool:
        raise ValueError("No background audio segments available.")
    return pool


def select_background_segment(
    background_pool: Sequence[AudioSegment], desired_ms: int
) -> AudioSegment:
    """
    Pick a background segment from the pool and adapt it to the desired length.
    """
    base = choose_random_clip(background_pool)
    if len(base) >= desired_ms:
        return get_random_slice(base, desired_ms)
    return loop_audio_to_duration(base, desired_ms)
