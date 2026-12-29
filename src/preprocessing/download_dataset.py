import pandas as pd
from pathlib import Path
from huggingface_hub import hf_hub_download
from tqdm import tqdm

# Configuration
REPO_ID = "unibuc-cs/MAVOS-DD"

METADATA_PATH = Path("data/raw/pilot_metadata.csv")
DOWNLOAD_DIR = Path("data/raw/videos")

# Create download directory
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Load selected metadata
df = pd.read_csv(METADATA_PATH)

print("Total videos to download:", len(df))

downloaded = 0
skipped = 0
failed = []

# Download each selected video
for _, row in tqdm(df.iterrows(), total=len(df)):

    video_path = row["video_path"]
    expected_size = int(row["size_bytes"])

    local_path = DOWNLOAD_DIR / video_path

    # Skip already downloaded and size-verified files
    if (
        local_path.exists()
        and local_path.stat().st_size == expected_size
    ):
        skipped += 1
        continue

    try:
        saved_path = hf_hub_download(
            repo_id=REPO_ID,
            filename=video_path,
            repo_type="dataset",
            local_dir=DOWNLOAD_DIR
        )

        if Path(saved_path).stat().st_size != expected_size:
            raise ValueError("Downloaded file size mismatch")

        downloaded += 1

    except Exception as e:
        failed.append(video_path)
        print(f"\nFailed: {video_path}")
        print("Error:", e)

# Display download summary
print("\n========== DOWNLOAD SUMMARY ==========")
print("Total selected:", len(df))
print("Newly downloaded:", downloaded)
print("Already downloaded:", skipped)
print("Failed:", len(failed))

if failed:
    print("\nFailed videos:")
    for path in failed:
        print(path)