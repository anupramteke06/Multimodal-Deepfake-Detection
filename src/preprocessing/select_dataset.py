import pandas as pd
from pathlib import Path
from datasets import Dataset
from huggingface_hub import hf_hub_download, HfApi

REPO_ID = "unibuc-cs/MAVOS-DD"
SAMPLES_PER_CATEGORY = 25
RANDOM_SEED = 42

# Load dataset metadata
metadata_path = hf_hub_download(
    repo_id=REPO_ID,
    filename="data-00000-of-00001.arrow",
    repo_type="dataset"
)

df = Dataset.from_file(metadata_path).to_pandas()

# Check whether exact file paths appear across different splits
cross_split = df.groupby("video_path")["split"].nunique()
print("Paths shared across splits:", (cross_split > 1).sum())

if (cross_split > 1).any():
    raise ValueError("Duplicate paths across dataset splits detected.")

# Select only English training videos
train_df = df[
    (df["language"] == "english") &
    (df["split"] == "train")
].copy()

train_df = train_df.drop_duplicates(subset="video_path")

# Define all four categories
categories = [
    (False, False),
    (False, True),
    (True, False),
    (True, True)
]

selected_groups = []

# Sample 25 videos from each category
for video_fake, audio_fake in categories:

    group = train_df[
        (train_df["video_fake"] == video_fake) &
        (train_df["audio_fake"] == audio_fake)
    ]

    selected = group.sample(
        n=SAMPLES_PER_CATEGORY,
        random_state=RANDOM_SEED
    )

    selected_groups.append(selected)

# Combine and shuffle selected samples
selected_df = pd.concat(
    selected_groups,
    ignore_index=True
)

selected_df = selected_df.sample(
    frac=1,
    random_state=RANDOM_SEED
).reset_index(drop=True)

# Create numerical target variables
selected_df["visual_target"] = selected_df["video_fake"].astype(int)
selected_df["audio_target"] = selected_df["audio_fake"].astype(int)
selected_df["target"] = selected_df["label"].map({
    "real": 0,
    "fake": 1
})

# Verify overall labels agree with modality labels
expected_target = (
    selected_df["video_fake"] |
    selected_df["audio_fake"]
).astype(int)

assert selected_df["target"].eq(expected_target).all()

# Retrieve file sizes without downloading videos
api = HfApi()

file_info = api.get_paths_info(
    repo_id=REPO_ID,
    paths=selected_df["video_path"].tolist(),
    repo_type="dataset"
)

file_sizes = {
    item.path: item.size
    for item in file_info
    if getattr(item, "size", None) is not None
}

selected_df["size_bytes"] = selected_df["video_path"].map(file_sizes)

if selected_df["size_bytes"].isna().any():
    raise ValueError("Some video file sizes could not be retrieved.")

# Calculate download size
total_size_mb = selected_df["size_bytes"].sum() / (1024 ** 2)

# Save selected metadata
output_path = Path("data/raw/pilot_metadata.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

selected_df.to_csv(output_path, index=False)

print("\n========== PILOT DATASET ==========")
print("Total selected videos:", len(selected_df))

print("\nCategory distribution:")
print(
    selected_df.groupby(
        ["visual_target", "audio_target"]
    ).size()
)

print("\nEstimated download size:", round(total_size_mb, 2), "MiB")

print("\nMetadata saved to:", output_path)