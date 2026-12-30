import cv2
import numpy as np
import pandas as pd
import librosa
import subprocess

from pathlib import Path
from tqdm import tqdm

# ================= CONFIGURATION =================

NUM_FRAMES = 16
IMAGE_SIZE = 224
MIN_VALID_FACES = 12

DURATION = 6
SAMPLE_RATE = 16000
AUDIO_LENGTH = SAMPLE_RATE * DURATION

N_MELS = 64
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160

MODEL_PATH = "checkpoints/face_detection_yunet_2023mar.onnx"

RAW_DIR = Path("data/raw/videos")
PROCESSED_DIR = Path("data/processed/pilot")
METADATA_PATH = Path("data/raw/pilot_metadata.csv")


# ================= FACE DETECTOR =================

def create_face_detector(model_path=MODEL_PATH):

    return cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (320, 320),
        score_threshold=0.7,
        nms_threshold=0.3,
        top_k=5000
    )


# ================= VISUAL PREPROCESSING =================

def extract_visual_features(video_path, detector):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid frame rate")

        # Process the first six seconds
        available_frames = min(
            total_frames,
            int(np.ceil(fps * DURATION))
        )

        if available_frames < NUM_FRAMES:
            raise ValueError("Video is too short")

        indices = np.linspace(
            0,
            available_frames - 1,
            NUM_FRAMES,
            dtype=int
        )

        frames = [None] * NUM_FRAMES

        for i, index in enumerate(indices):

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

            success, frame = cap.read()

            if not success:
                continue

            height, width = frame.shape[:2]

            scale = min(1.0, 640 / max(width, height))

            small_width = int(width * scale)
            small_height = int(height * scale)

            small_frame = cv2.resize(
                frame,
                (small_width, small_height)
            )

            detector.setInputSize(
                (small_width, small_height)
            )

            _, faces = detector.detect(small_frame)

            if faces is None or len(faces) == 0:
                continue

            # Select largest face
            face_data = max(
                faces,
                key=lambda f: f[2] * f[3]
            )

            x, y, w, h = face_data[:4] / scale

            padding = 0.15

            x1 = max(0, int(x - w * padding))
            y1 = max(0, int(y - h * padding))

            x2 = min(width, int(x + w * (1 + padding)))
            y2 = min(height, int(y + h * (1 + padding)))

            face = frame[y1:y2, x1:x2]

            if face.size == 0:
                continue

            face = cv2.resize(
                face,
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

            frames[i] = face

    finally:
        cap.release()

    # Record successful detections
    mask = np.array(
        [frame is not None for frame in frames],
        dtype=bool
    )

    valid_indices = np.where(mask)[0]

    if len(valid_indices) < MIN_VALID_FACES:
        raise ValueError(
            f"Only {len(valid_indices)} valid faces"
        )

    # Fill missing frames using nearest available frame
    for i in range(NUM_FRAMES):

        if frames[i] is None:

            nearest = valid_indices[
                np.argmin(np.abs(valid_indices - i))
            ]

            frames[i] = frames[nearest].copy()

    return np.stack(frames), mask


# ================= AUDIO PREPROCESSING =================

def extract_audio_features(video_path):

    # Extract audio directly into memory
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(video_path),
        "-t", str(DURATION),
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_f32le",
        "-f", "f32le",
        "pipe:1"
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        check=True,
        timeout=60
    )

    audio = np.frombuffer(
        result.stdout,
        dtype="<f4"
    )

    if len(audio) == 0:
        raise ValueError("No audio samples found")

    if not np.isfinite(audio).all():
        raise ValueError("Invalid audio samples")

    if np.max(np.abs(audio)) < 1e-6:
        raise ValueError("Audio is effectively silent")

    original_length = len(audio)

    # Pad or truncate audio to a fixed length
    audio = librosa.util.fix_length(
        audio,
        size=AUDIO_LENGTH
    )

    # Generate Mel spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=np.max
    ).astype(np.float32)

    return mel_db, original_length


# ================= MAIN PIPELINE =================

def main():

    df = pd.read_csv(METADATA_PATH)

    detector = create_face_detector()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    successful = []
    failed = []

    print("Total videos:", len(df))

    for _, row in tqdm(df.iterrows(), total=len(df)):

        video_path = RAW_DIR / row["video_path"]

        try:
            # Visual preprocessing
            frames, face_mask = extract_visual_features(
                video_path,
                detector
            )

            # Audio preprocessing
            mel, audio_length = extract_audio_features(video_path)

            # Verify dimensions
            assert frames.shape == (16, 224, 224, 3)
            assert mel.shape == (64, 601)

            # Generate output path
            output_path = (
                PROCESSED_DIR / row["video_path"]
            ).with_suffix(".npz")

            output_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # Save processed data
            np.savez_compressed(
                output_path,
                frames=frames,
                mel=mel,
                face_mask=face_mask
            )

            record = row.to_dict()

            record["processed_path"] = str(output_path)
            record["valid_faces"] = int(face_mask.sum())
            record["original_audio_samples"] = audio_length

            successful.append(record)

        except Exception as e:

            failed.append({
                "video_path": row["video_path"],
                "visual_target": row["visual_target"],
                "audio_target": row["audio_target"],
                "error": str(e)
            })

            tqdm.write(f"Failed: {video_path} | {e}")

    # Save successful metadata
    processed_df = pd.DataFrame(successful)

    processed_df.to_csv(
        PROCESSED_DIR / "processed_metadata.csv",
        index=False
    )

    # Save failure report
    pd.DataFrame(
        failed,
        columns=[
            "video_path",
            "visual_target",
            "audio_target",
            "error"
        ]
    ).to_csv(
        PROCESSED_DIR / "failed_samples.csv",
        index=False
    )

    print("\n========== PREPROCESSING SUMMARY ==========")

    print("Total videos:", len(df))
    print("Successful:", len(successful))
    print("Failed:", len(failed))

    if not processed_df.empty:

        print("\nFinal category distribution:")

        print(
            processed_df.groupby(
                ["visual_target", "audio_target"]
            ).size()
        )

        print("\nAverage valid faces:", 
              processed_df["valid_faces"].mean())

    print("\nProcessed data saved to:", PROCESSED_DIR)


if __name__ == "__main__":
    main()