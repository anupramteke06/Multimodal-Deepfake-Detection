import subprocess
import pandas as pd
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Audio configuration
SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160

# Load metadata
df = pd.read_csv("data/raw/pilot_metadata.csv")

# Select the same genuine video
sample = df[df["target"] == 0].iloc[0]

video_path = Path("data/raw/videos") / sample["video_path"]

# Create output directory
output_dir = Path("data/processed/demo/audio")
output_dir.mkdir(parents=True, exist_ok=True)

audio_path = output_dir / "sample_audio.wav"

# Extract audio using FFmpeg
command = [
    "ffmpeg",
    "-hide_banner",
    "-loglevel", "error",
    "-y",
    "-i", str(video_path),
    "-map", "0:a:0",
    "-vn",
    "-ac", "1",
    "-ar", str(SAMPLE_RATE),
    "-c:a", "pcm_s16le",
    str(audio_path)
]

subprocess.run(command, check=True)

print("Audio extracted:", audio_path)

# Load audio as a numerical array
audio, sr = librosa.load(
    audio_path,
    sr=SAMPLE_RATE,
    mono=True
)

print("\n========== AUDIO INFORMATION ==========")

print("Sampling rate:", sr)
print("Total samples:", len(audio))
print("Duration:", round(len(audio) / sr, 2), "seconds")
print("Audio shape:", audio.shape)
print("Data type:", audio.dtype)

# Generate Mel spectrogram
mel_spec = librosa.feature.melspectrogram(
    y=audio,
    sr=sr,
    n_fft=N_FFT,
    win_length=WIN_LENGTH,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS,
    power=2.0
)

# Convert power to decibels
mel_db = librosa.power_to_db(
    mel_spec,
    ref=np.max
)

print("\n========== MEL SPECTROGRAM ==========")

print("Shape:", mel_db.shape)
print("Mel frequency bands:", mel_db.shape[0])
print("Time frames:", mel_db.shape[1])

# Save spectrogram array
np.save(
    output_dir / "mel_spectrogram.npy",
    mel_db
)

# Visualize waveform and spectrogram
fig, axes = plt.subplots(2, 1, figsize=(12, 7))

librosa.display.waveshow(
    audio,
    sr=sr,
    ax=axes[0]
)

axes[0].set_title("Audio Waveform")

img = librosa.display.specshow(
    mel_db,
    sr=sr,
    hop_length=HOP_LENGTH,
    x_axis="time",
    y_axis="mel",
    ax=axes[1]
)

axes[1].set_title("Log-Mel Spectrogram")

fig.colorbar(img, ax=axes[1], format="%+2.0f dB")

plt.tight_layout()

plt.savefig(
    output_dir / "audio_analysis.png",
    dpi=150
)

plt.close(fig)

print("\nAudio analysis saved to:", output_dir)