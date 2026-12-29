import cv2
import pandas as pd
from pathlib import Path

# Load metadata
df = pd.read_csv("data/raw/pilot_metadata.csv")

# Select one genuine video
sample = df[df["target"] == 0].iloc[0]

# Build the local video path
video_path = Path("data/raw/videos") / sample["video_path"]

print("Video path:", video_path)
print("Overall label:", sample["label"])

# Open video
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Unable to open video")

# Extract video properties
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

duration = frame_count / fps if fps > 0 else 0

print("\n========== VIDEO INFORMATION ==========")

print("FPS:", fps)
print("Total frames:", frame_count)
print("Width:", width)
print("Height:", height)
print("Duration:", round(duration, 2), "seconds")

# Read the first frame
success, frame = cap.read()

if success:

    print("\n========== FRAME INFORMATION ==========")

    print("Frame shape:", frame.shape)
    print("Data type:", frame.dtype)
    print("Minimum pixel value:", frame.min())
    print("Maximum pixel value:", frame.max())

    # Create output directory
    output_dir = Path("data/processed/demo")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the extracted frame
    output_path = output_dir / "first_frame.jpg"

    cv2.imwrite(str(output_path), frame)

    print("\nFrame saved to:", output_path)

else:
    print("Failed to extract frame")

# Release video resources
cap.release()