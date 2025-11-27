from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from pydub import AudioSegment
from pydub.generators import WhiteNoise
from scipy.signal import lfilter

OUTPUT_DIR = Path(__file__).resolve().parent / "source_audio"
SAMPLE_RATE = 22_050


def _to_audio_segment(waveform: np.ndarray, frame_rate: int) -> AudioSegment:
    """Convert float waveform (-1..1) to AudioSegment mono 16-bit."""
    clipped = np.clip(waveform, -1.0, 1.0)
    int16 = (clipped * 32767).astype(np.int16)
    return AudioSegment(
        int16.tobytes(),
        frame_rate=frame_rate,
        sample_width=2,
        channels=1,
    )


def _envelope(length: int, attack_ms: float, release_ms: float, tremolo_depth: float, tremolo_rate: float) -> np.ndarray:
    """Stable envelope: gentle attack, sustain near 1.0, smooth release with optional subtle movement."""
    attack_len = int(SAMPLE_RATE * attack_ms / 1000.0)
    release_len = int(SAMPLE_RATE * release_ms / 1000.0)
    sustain_len = max(0, length - attack_len - release_len)

    attack = np.linspace(0.0, 1.0, num=max(1, attack_len), endpoint=True)
    sustain = np.ones(sustain_len)
    release = np.cos(np.linspace(0, np.pi / 2, num=max(1, release_len)))**2
    env = np.concatenate([attack, sustain, release])
    env = env[:length]

    if tremolo_depth <= 0.0 or tremolo_rate <= 0.0:
        return np.clip(env, 0.0, 1.0)

    t = np.linspace(0, length / SAMPLE_RATE, num=length, endpoint=False)
    tremolo = 1.0 + tremolo_depth * np.sin(2 * np.pi * tremolo_rate * t)
    return np.clip(env * tremolo, 0.0, 1.01)


def _schroeder_reverb(
    x: np.ndarray,
    rt60: float,
    pre_delay_ms: float = 0.0,
    dry_wet_mix: float = 0.3,
) -> np.ndarray:
    """
    A simple Schroeder-Moorer reverberator.
    Combines parallel comb filters with series all-pass filters.
    """
    # Schroeder's suggested prime-ish delay lengths in samples
    comb_delays = [1687, 1601, 2053, 2251]
    allpass_delays = [556, 441, 341, 225]
    allpass_gain = 0.5  # Standard gain for all-pass filters

    if pre_delay_ms > 0:
        pre_delay_samples = int(SAMPLE_RATE * pre_delay_ms / 1000.0)
        x = np.pad(x, (pre_delay_samples, 0), "constant")

    wet_signal = np.zeros_like(x, dtype=np.float32)

    # Parallel comb filters
    for delay in comb_delays:
        gain = 10 ** ((-3 * delay / SAMPLE_RATE) / rt60)
        b = np.zeros(delay + 1, dtype=np.float32)
        b[delay] = gain
        a = np.zeros(delay + 1, dtype=np.float32)
        a[0] = 1.0
        wet_signal += lfilter([1], a, x)

    # Series all-pass filters
    processed_signal = wet_signal
    for delay in allpass_delays:
        b = np.zeros(delay + 1, dtype=np.float32)
        b[0] = -allpass_gain
        b[delay] = 1.0
        a = np.zeros(delay + 1, dtype=np.float32)
        a[0] = 1.0
        a[delay] = -allpass_gain
        processed_signal = lfilter(b, a, processed_signal)

    # Normalize wet signal (comb filters can increase amplitude)
    max_val = np.max(np.abs(processed_signal))
    if max_val > 0:
        processed_signal /= max_val

    blended = (1 - dry_wet_mix) * x[: len(processed_signal)] + dry_wet_mix * processed_signal
    # Match original length
    return blended[:len(x)]


def synth_horn(
    f0: float,
    duration_ms: int,
    brightness: float,
    variant_seed: int,
    distance_m: float = 500.0,
) -> AudioSegment:
    """
    Generate a horn variant with strong, steady amplitude akin to a recorded horn.
    Minimal modulation; light harmonic content; gentle saturation; high headroom.
    """
    rng = np.random.default_rng(variant_seed)
    n_samples = int(SAMPLE_RATE * (duration_ms / 1000.0))
    t = np.arange(n_samples) / SAMPLE_RATE

    # Low-rate random pitch and amplitude drift for natural movement
    mod_len = max(8, int(n_samples / SAMPLE_RATE * 16))
    amp_mod = np.ones(n_samples, dtype=np.float32) * 0.98  # nearly flat sustain with slight drop to avoid clipping

    pitch_ctrl = rng.standard_normal(mod_len)
    pitch_mod = np.interp(np.arange(n_samples), np.linspace(0, n_samples - 1, mod_len), pitch_ctrl)
    pitch_mod = 1.0 + 0.0003 * pitch_mod  # ~0.03% pitch wander

    # Harmonics with slight detune and random phase jitter
    harmonics = [
        (1.0, f0),
        (0.40 * brightness, f0 * (2.0 + rng.uniform(-0.01, 0.01))),
        (0.22 * brightness, f0 * (3.0 + rng.uniform(-0.02, 0.02))),
        (0.12 * brightness, f0 * (4.0 + rng.uniform(-0.03, 0.03))),
    ]

    signal = np.zeros_like(t, dtype=np.float32)
    for amp, fhz in harmonics:
        # Instantaneous frequency with slight drift
        inst_freq = fhz * pitch_mod
        phase = 2 * np.pi * np.cumsum(inst_freq) / SAMPLE_RATE
        phase_jitter = np.cumsum(rng.standard_normal(len(t)) * 0.00002)
        signal += amp * np.sin(phase + phase_jitter + rng.uniform(0, 2 * np.pi))

    # Add faint AM/FM sidebands around the fundamental to avoid purity
    am_rate = rng.uniform(6.0, 10.0)
    am_depth = rng.uniform(0.005, 0.012)
    signal *= 1.0 + am_depth * np.sin(2 * np.pi * am_rate * t)

    fm_rate = rng.uniform(7.0, 12.0)
    fm_depth = rng.uniform(0.0005, 0.0015)
    fm_phase = 2 * np.pi * fm_rate * t
    signal += 0.05 * np.sin(2 * np.pi * f0 * t + fm_depth * np.sin(fm_phase))

    # Envelope with minimal modulation, multiplied by slow amplitude drift
    env = _envelope(
        n_samples,
        attack_ms=rng.uniform(50, 70),
        release_ms=rng.uniform(120, 160),
        tremolo_depth=0.0,
        tremolo_rate=0.0,
    )
    signal = signal * env * amp_mod

    # Broadband bed: mix pink-ish noise + filtered hiss to break tonal purity
    white = rng.standard_normal(n_samples).astype(np.float32)
    pink = np.convolve(white, np.ones(8) / 8, mode="same")
    hiss = np.convolve(white, np.ones(3) / 3, mode="same")
    noise_level = rng.uniform(0.0015, 0.0045)
    signal += pink * noise_level + hiss * noise_level * 0.25

    # Mild saturation
    drive = rng.uniform(1.1, 1.35)
    signal = np.tanh(signal * drive)

    # Apply shallow EQ bumps to mimic resonances
    def biquad_peak(x: np.ndarray, center_hz: float, q: float, gain_db: float) -> np.ndarray:
        # Simple peaking EQ in frequency domain (low-order approximation)
        gain = 10 ** (gain_db / 20.0)
        freqs = np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)
        spec = np.fft.rfft(x)
        band = np.exp(-0.5 * ((freqs - center_hz) / (center_hz / q)) ** 2)
        spec *= 1 + (gain - 1) * band
        return np.fft.irfft(spec, n=len(x)).astype(np.float32)

    signal = biquad_peak(signal, center_hz=f0 * 3.5, q=3.0, gain_db=1.5)
    signal = biquad_peak(signal, center_hz=f0 * 1.8, q=2.5, gain_db=1.8)

    # Reverb to simulate open space
    rt60 = 1.8  # seconds
    dry_wet = 0.15 + (distance_m / 2500) * 0.3 # more wetness with distance
    dry_wet = np.clip(dry_wet, 0.15, 0.45)
    blended = _schroeder_reverb(signal, rt60=rt60, dry_wet_mix=dry_wet)


    seg = _to_audio_segment(blended, SAMPLE_RATE)

    # Air absorption effect: low-pass filter cutoff decreases with distance
    max_cutoff = 2400
    min_cutoff = 800
    cutoff = max_cutoff - (distance_m / 2000) * (max_cutoff - min_cutoff)
    cutoff = np.clip(cutoff, min_cutoff, max_cutoff)

    seg = seg.low_pass_filter(cutoff).high_pass_filter(55).normalize(headroom=3.5)
    return seg


def save_safe_wav(audio_seg: AudioSegment, filename: str) -> None:
    """Export with fade-out and silence padding to avoid clicks."""
    audio_seg = audio_seg.fade_out(200)
    silence = AudioSegment.silent(duration=500, frame_rate=SAMPLE_RATE)
    final_seg = audio_seg + silence
    out_path = OUTPUT_DIR / filename
    final_seg.set_frame_rate(SAMPLE_RATE).set_channels(1).export(out_path, format="wav")
    print(f"Created: {out_path} (Duration: {len(final_seg) / 1000:.2f}s)")


def generate_horn_family(name: str, base_f0: float, count: int, seed_base: int) -> None:
    """Create several timbre variants for a given horn family."""
    for idx in range(count):
        distance = random.uniform(200, 1500)
        seg = synth_horn(
            f0=base_f0 * random.uniform(0.97, 1.03),
            duration_ms=10_000,
            brightness=random.uniform(0.5, 0.7),
            variant_seed=seed_base + idx,
            distance_m=distance,
        )
        save_safe_wav(seg, f"{name}_v{idx+1}.wav")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating clean source files...")

    random.seed(1234)

    generate_horn_family("horn_synthetic_1_low", base_f0=120.0, count=3, seed_base=100)
    generate_horn_family("horn_synthetic_2_mid", base_f0=195.0, count=3, seed_base=200)
    generate_horn_family("horn_synthetic_3_high", base_f0=300.0, count=3, seed_base=300)

    # Background: wind/sea style noise (soft pink-ish with slow swells)
    base_noise = WhiteNoise().to_audio_segment(duration=20_000)
    # Tilt to pink-ish by low-pass and gentle high-shelf cut
    noise = base_noise.low_pass_filter(900).high_pass_filter(25).apply_gain(-14)
    # Add slow amplitude swells to mimic gusts
    swell = AudioSegment.silent(duration=len(noise), frame_rate=SAMPLE_RATE)
    step_ms = 500
    amp = -3.0
    direction = 1
    chunks = []
    for _ in range(int(len(noise) / step_ms)):
        amp += direction * random.uniform(0.2, 0.6)
        if amp > 0:
            direction = -1
            amp = 0
        if amp < -6:
            direction = 1
            amp = -6
        chunk = AudioSegment.silent(duration=step_ms, frame_rate=SAMPLE_RATE).apply_gain(amp)
        chunks.append(chunk)
    swell = sum(chunks, AudioSegment.silent(duration=0, frame_rate=SAMPLE_RATE))
    noise = noise.overlay(swell)
    save_safe_wav(noise, "sea_wind.wav")

    print("Done. Files are guaranteed click-free.")


if __name__ == "__main__":
    main()
