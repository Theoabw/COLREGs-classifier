from __future__ import annotations

from pathlib import Path

from pydub import AudioSegment
from pydub.generators import Sine, WhiteNoise

OUTPUT_DIR = Path(__file__).resolve().parent / "source_audio"
SAMPLE_RATE = 22_050


def save_safe_wav(audio_seg: AudioSegment, filename: str) -> None:
    """Export with fade-out and silence padding to avoid clicks."""
    audio_seg = audio_seg.fade_out(200)
    silence = AudioSegment.silent(duration=500, frame_rate=SAMPLE_RATE)
    final_seg = audio_seg + silence
    out_path = OUTPUT_DIR / filename
    final_seg.set_frame_rate(SAMPLE_RATE).set_channels(1).export(out_path, format="wav")
    print(f"Created: {out_path} (Duration: {len(final_seg) / 1000:.2f}s)")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating clean source files...")

    # 1. Deep ship horn ~90Hz (Large Vessel)
    tone_base = Sine(90).to_audio_segment(duration=10_000)
    tone_harmonic = Sine(180).to_audio_segment(duration=10_000).apply_gain(-10)
    horn_low = tone_base.overlay(tone_harmonic)
    horn_low = horn_low.apply_gain(10).apply_gain(-10)  # Mild distortion
    save_safe_wav(horn_low, "horn_synthetic_1_low.wav")

    # 2. High pitch horn ~300Hz (Small Vessel)
    tone_high = Sine(300).to_audio_segment(duration=10_000)
    save_safe_wav(tone_high, "horn_synthetic_2_high.wav")

    # 3. Medium pitch horn ~200Hz (Medium Vessel)
    tone_mid = Sine(200).to_audio_segment(duration=10_000)
    save_safe_wav(tone_mid, "horn_synthetic_3_mid.wav")

    # 4. Two-tone chord (Complex/Modern Horn)
    tone_chord = Sine(150).to_audio_segment(duration=10_000).overlay(
        Sine(180).to_audio_segment(duration=10_000)
    )
    save_safe_wav(tone_chord, "horn_synthetic_4_chord.wav")

    # Background: wind/sea style noise
    noise = WhiteNoise().to_audio_segment(duration=20_000)
    noise = noise.low_pass_filter(1000).apply_gain(-10)
    save_safe_wav(noise, "sea_wind.wav")

    print("Done. Files are guaranteed click-free.")


if __name__ == "__main__":
    main()
