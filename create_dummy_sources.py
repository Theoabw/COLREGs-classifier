import os
import numpy as np
from scipy.io.wavfile import write

# --- CONFIGURATION ---
OUTPUT_DIR = "source_audio"
SAMPLE_RATE = 22050
DURATION_HORN = 10.0
DURATION_BG = 20.0


def apply_fade(audio_data, fade_duration=0.1):
    """Applies a linear fade-in and fade-out to a numpy array."""
    fade_samples = int(fade_duration * SAMPLE_RATE)

    # Ensure we don't fade more than half the file
    if fade_samples * 2 > len(audio_data):
        fade_samples = len(audio_data) // 2

    # Create ramps
    fade_in = np.linspace(0.0, 1.0, fade_samples)
    fade_out = np.linspace(1.0, 0.0, fade_samples)

    # Apply Fade In
    audio_data[:fade_samples] *= fade_in

    # Apply Fade Out
    audio_data[-fade_samples:] *= fade_out

    return audio_data


def save_wav(filename, data):
    # Normalize to 16-bit PCM range (-32768 to 32767)
    # Safety check: prevents clipping if math goes > 1.0
    max_val = np.max(np.abs(data))
    if max_val > 0:
        data = data / max_val

    normalized = np.int16(data * 32767)
    filepath = os.path.join(OUTPUT_DIR, filename)
    write(filepath, SAMPLE_RATE, normalized)
    print(f"Created clean file: {filepath}")


def generate_horn(freq, duration):
    t = np.linspace(0, duration, int(SAMPLE_RATE * duration), endpoint=False)

    # 1. Generate Tone
    audio = (0.6 * np.sin(2 * np.pi * freq * t) +
             0.3 * np.sin(2 * np.pi * (freq * 2) * t) +
             0.1 * np.sin(2 * np.pi * (freq * 3) * t))

    modulator = 1.0 + 0.05 * np.sin(2 * np.pi * 5 * t)
    audio = audio * modulator

    # 2. FIX: Apply Fade to prevent clicking at the end
    audio = apply_fade(audio, fade_duration=0.2)

    return audio


def generate_noise(duration):
    samples = int(SAMPLE_RATE * duration)
    noise = np.random.normal(0, 1, samples)

    kernel_size = 50
    kernel = np.ones(kernel_size) / kernel_size
    noise = np.convolve(noise, kernel, mode='same')

    # 2. FIX: Apply Fade to noise too (essential for looping)
    noise = apply_fade(noise, fade_duration=0.5)

    return noise


# --- MAIN ---
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Create Horns
    horn_low = generate_horn(freq=90, duration=DURATION_HORN)
    save_wav("horn_1.wav", horn_low)

    horn_high = generate_horn(freq=350, duration=DURATION_HORN)
    save_wav("horn_2.wav", horn_high)

    # 2. Create Background
    bg_noise = generate_noise(duration=DURATION_BG)
    save_wav("sea_wind.wav", bg_noise)

    print("Done! Source files are now click-free.")