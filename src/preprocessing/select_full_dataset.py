
from pathlib import Path

import pandas as pd

from datasets import Dataset
from huggingface_hub import hf_hub_download, HfApi
from tqdm import tqdm


REPO_ID = "unibuc-cs/MAVOS-DD"
RANDOM_SEED = 42

OUTPUT_PATH = Path("data/raw/full_metadata.csv")

# Required samples in each official split
SPLIT_CONFIG = {

    "train": {
        (False, False): 700,
        (False, True): 100,
        (True, False): 500,
        (True, True): 100
    },

    "validation": {
        (False, False): 150,
        (False, True): 25,
        (True, False): 100,
        (True, True): 25
    },

    "test": {
        (False, False): 150,
        (False, True): 50,
        (True, False): 50,
        (True, True): 50
    }
}


def main():

    # Load existing dataset metadata
    metadata_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="data-00000-of-00001.arrow",
        repo_type="dataset"
    )

    df = Dataset.from_file(
        metadata_path
    ).to_pandas()

    print("Total original records:", len(df))

    # Check duplicate file paths across splits
    cross_split = df.groupby(
        "video_path"
    )["split"].nunique()

    shared_paths = (cross_split > 1).sum()

    print("Paths shared across splits:", shared_paths)

    if shared_paths > 0:
        raise ValueError(
            "Duplicate paths across splits detected."
        )

    # Select English videos only
    english_df = df[
        df["language"] == "english"
    ].copy()

    english_df = english_df.drop_duplicates(
        subset="video_path"
    )

    print("Total English records:", len(english_df))

    selected_groups = []

    print("\n========== DATASET SELECTION ==========")

    # Iterate through official dataset splits
    for split, categories in SPLIT_CONFIG.items():

        split_df = english_df[
            english_df["split"] == split
        ]

        for (video_fake, audio_fake), count in categories.items():

            group = split_df[
                (split_df["video_fake"] == video_fake)
                & (split_df["audio_fake"] == audio_fake)
            ]

            # Ensure sufficient samples are available
            if len(group) < count:

                raise ValueError(
                    f"Insufficient samples in {split}: "
                    f"visual={video_fake}, "
                    f"audio={audio_fake}. "
                    f"Required={count}, "
                    f"Available={len(group)}"
                )

            selected = group.sample(
                n=count,
                random_state=RANDOM_SEED
            )

            selected_groups.append(selected)

            print(
                f"{split:12} | "
                f"Visual: {int(video_fake)} | "
                f"Audio: {int(audio_fake)} | "
                f"Selected: {count}"
            )

    # Combine selected groups
    selected_df = pd.concat(
        selected_groups,
        ignore_index=True
    )

    # Shuffle metadata rows
    selected_df = selected_df.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    # Convert labels into numerical targets
    selected_df["visual_target"] = (
        selected_df["video_fake"].astype(int)
    )

    selected_df["audio_target"] = (
        selected_df["audio_fake"].astype(int)
    )

    selected_df["target"] = selected_df["label"].map({
        "real": 0,
        "fake": 1
    })

    # Verify target consistency
    expected_target = (
        selected_df["video_fake"]
        | selected_df["audio_fake"]
    ).astype(int)

    if not selected_df["target"].eq(
        expected_target
    ).all():

        raise ValueError("Inconsistent target labels.")

    # Ensure no duplicate selected videos
    if selected_df["video_path"].duplicated().any():
        raise ValueError("Duplicate selected video paths.")

    # Retrieve file sizes in smaller batches
    api = HfApi()

    paths = selected_df["video_path"].tolist()

    file_sizes = {}

    print("\nChecking video file sizes...")

    for start in tqdm(
        range(0, len(paths), 100)
    ):

        batch_paths = paths[start:start + 100]

        file_info = api.get_paths_info(
            repo_id=REPO_ID,
            paths=batch_paths,
            repo_type="dataset"
        )

        for item in file_info:

            size = getattr(item, "size", None)

            if size is not None:
                file_sizes[item.path] = size

    selected_df["size_bytes"] = (
        selected_df["video_path"].map(file_sizes)
    )

    if selected_df["size_bytes"].isna().any():
        raise ValueError("Missing video file sizes.")

    selected_df["size_bytes"] = (
        selected_df["size_bytes"].astype("int64")
    )

    # Save selected metadata
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    selected_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # Dataset summary
    print("\n========== FULL DATASET SUMMARY ==========")

    print("Total selected videos:", len(selected_df))

    print("\nSplit distribution:")
    print(selected_df["split"].value_counts())

    print("\nCategory distribution:")

    print(
        selected_df.groupby([
            "split",
            "visual_target",
            "audio_target"
        ]).size()
    )

    print("\nOverall class distribution:")

    print(
        pd.crosstab(
            selected_df["split"],
            selected_df["target"]
        )
    )

    print("\nVisual class distribution:")

    print(
        pd.crosstab(
            selected_df["split"],
            selected_df["visual_target"]
        )
    )

    print("\nAudio class distribution:")

    print(
        pd.crosstab(
            selected_df["split"],
            selected_df["audio_target"]
        )
    )

    # Calculate required download size
    total_bytes = selected_df["size_bytes"].sum()

    total_mib = total_bytes / (1024 ** 2)
    total_gib = total_bytes / (1024 ** 3)

    print("\nEstimated total video size:")

    print(f"{total_mib:.2f} MiB")
    print(f"{total_gib:.2f} GiB")

    print("\nMetadata saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
