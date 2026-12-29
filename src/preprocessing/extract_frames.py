import cv2
import numpy as np
import pandas as pd
from pathlib import Path

NUM_FRAMES = 16
IMAGE_SIZE = 224

MODEL_PATH = "checkpoints/face_detection_yunet_2023mar.onnx"

# Load metadata
df = pd.read_csv("data/raw/pilot_metadata.csv")

sample = df[df["target"] == 0].iloc[0]

video_path = Path("data/raw/videos") / sample["video_path"]

# Create a separate output directory
output_dir = Path("data/processed/demo/yunet_faces")
output_dir.mkdir(parents=True, exist_ok=True)

# Initialize YuNet
face_detector = cv2.FaceDetectorYN.create(
    MODEL_PATH,
    "",
    (320, 320),
    score_threshold=0.7,
    nms_threshold=0.3,
    top_k=5000
)

# Open video
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Unable to open video")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if total_frames < NUM_FRAMES:
    cap.release()
    raise ValueError("Video contains too few frames")

frame_indices = np.linspace(
    0, total_frames - 1, NUM_FRAMES, dtype=int
)

processed_frames = []
failed_indices = []

try:
    for i, frame_index in enumerate(frame_indices):

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        success, frame = cap.read()

        if not success:
            failed_indices.append(int(frame_index))
            continue

        height, width = frame.shape[:2]

        # Resize detection input for faster processing
        scale = min(1.0, 640 / max(width, height))

        small_width = int(width * scale)
        small_height = int(height * scale)

        small_frame = cv2.resize(
            frame,
            (small_width, small_height)
        )

        face_detector.setInputSize(
            (small_width, small_height)
        )

        # Detect faces
        _, faces = face_detector.detect(small_frame)

        if faces is None or len(faces) == 0:
            failed_indices.append(int(frame_index))
            print(f"Frame {frame_index}: No face detected")
            continue

        # Select the largest detected face
        face_data = max(
            faces,
            key=lambda f: f[2] * f[3]
        )

        # Map coordinates to original resolution
        x, y, w, h = face_data[:4] / scale

        # Add facial context around bounding box
        padding = 0.15

        x1 = max(0, int(x - w * padding))
        y1 = max(0, int(y - h * padding))

        x2 = min(width, int(x + w * (1 + padding)))
        y2 = min(height, int(y + h * (1 + padding)))

        face = frame[y1:y2, x1:x2]

        if face.size == 0:
            failed_indices.append(int(frame_index))
            continue

        # Resize face to CNN input size
        face = cv2.resize(face, (IMAGE_SIZE, IMAGE_SIZE))

        cv2.imwrite(
            str(output_dir / f"frame_{i:02d}.jpg"),
            face
        )

        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        processed_frames.append(face_rgb)

        print(
            f"Frame {frame_index}: Face detected "
            f"| Confidence: {face_data[-1]:.3f}"
        )

finally:
    cap.release()

print("\n========== EXTRACTION SUMMARY ==========")

print("Requested frames:", NUM_FRAMES)
print("Successfully processed:", len(processed_frames))
print("Failed frames:", failed_indices)

print(
    "Detection success rate:",
    len(processed_frames) / NUM_FRAMES * 100,
    "%"
)

if len(processed_frames) == NUM_FRAMES:
    frames_array = np.stack(processed_frames)
    print("Final array shape:", frames_array.shape)

print("Faces saved to:", output_dir)