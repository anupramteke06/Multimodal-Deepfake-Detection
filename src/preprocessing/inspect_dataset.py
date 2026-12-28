import pandas as pd
from huggingface_hub import hf_hub_download
from datasets import Dataset

# Dataset configuration
REPO_ID = "unibuc-cs/MAVOS-DD"

# Download metadata
metadata_path = hf_hub_download(
    repo_id=REPO_ID,
    filename="data-00000-of-00001.arrow",
    repo_type="dataset"
)

# Load metadata
dataset = Dataset.from_file(metadata_path)

# Convert metadata into Pandas DataFrame
df = dataset.to_pandas()

print("\n========== DATASET OVERVIEW ==========")
print("Total records:", len(dataset))
print("Dataset shape:", df.shape)
print("Columns:", dataset.column_names)

print("\n========== FIRST RECORD ==========")
print(dataset[0])

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== CLASS DISTRIBUTION ==========")
print(df["label"].value_counts())

print("\n========== LANGUAGE DISTRIBUTION ==========")
print(df["language"].value_counts())

print("\n========== DATASET SPLITS ==========")
print(df["split"].value_counts())

# Select English videos
english_df = df[df["language"] == "english"].copy()

print("\n========== ENGLISH DATASET ==========")
print("Total English videos:", len(english_df))
print(english_df["label"].value_counts())

print("\n========== VISUAL GENERATION METHODS ==========")
print(english_df["generative_method"].value_counts(dropna=False))

print("\n========== AUDIO GENERATION METHODS ==========")
print(english_df["audio_generative_method"].value_counts(dropna=False))

print("\n========== AUDIO-VISUAL COMBINATIONS ==========")
print(
    english_df.groupby(
        ["video_fake", "audio_fake"],
        dropna=False
    ).size()
)

print("\n========== SPLIT-WISE CLASS DISTRIBUTION ==========")
print(pd.crosstab(english_df["split"], english_df["label"]))

print("\n========== SPLIT-WISE MODALITY DISTRIBUTION ==========")
print(
    english_df.groupby(
        ["split", "video_fake", "audio_fake"],
        dropna=False
    ).size()
)