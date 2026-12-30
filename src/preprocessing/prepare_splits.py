
from pathlib import Path
from itertools import combinations

import pandas as pd


BASE_DIR = Path("data/processed/full")

METADATA_PATH = BASE_DIR / "processed_metadata.csv"

SELECTED_PATH = Path("data/raw/full_metadata.csv")

FAILED_PATH = BASE_DIR / "failed_samples.csv"


def main():

    df = pd.read_csv(METADATA_PATH)
    selected = pd.read_csv(SELECTED_PATH)
    failed = pd.read_csv(FAILED_PATH)

    print("\n========== DATASET AUDIT ==========")

    print("Selected videos:", len(selected))
    print("Processed videos:", len(df))
    print("Failed videos:", len(failed))

    # Check duplicate paths
    duplicates = df["video_path"].duplicated().sum()

    print("Duplicate video paths:", duplicates)

    if duplicates > 0:
        raise ValueError("Duplicate videos detected")

    # Verify all selected samples are accounted for
    completed_paths = set(df["video_path"])
    failed_paths = set(failed["video_path"])
    selected_paths = set(selected["video_path"])

    if completed_paths & failed_paths:
        raise ValueError("Conflicting processing records")

    if completed_paths | failed_paths != selected_paths:
        raise ValueError("Missing or unexpected records")

    # Check processed file paths
    missing_files = [
        path
        for path in df["processed_path"]
        if not Path(path).is_file()
    ]

    print("Missing processed files:", len(missing_files))

    if missing_files:
        raise FileNotFoundError(
            "Some processed files are missing"
        )

    if df["processed_path"].duplicated().any():
        raise ValueError("Duplicate processed files")

    # Validate binary labels
    targets = [
        "visual_target",
        "audio_target",
        "target"
    ]

    for target in targets:

        if not df[target].isin([0, 1]).all():
            raise ValueError(
                f"Invalid values in {target}"
            )

    # Verify labels and splits against selection metadata
    reference = selected.set_index("video_path")

    for column in ["split"] + targets:

        expected = df["video_path"].map(
            reference[column]
        )

        if not df[column].eq(expected).all():
            raise ValueError(
                f"Metadata mismatch: {column}"
            )

    # Verify overall label
    expected_target = (
        df["visual_target"]
        | df["audio_target"]
    )

    if not df["target"].eq(expected_target).all():
        raise ValueError("Inconsistent overall labels")

    print("Label consistency: Passed")

    # Check original split separation
    split_names = ["train", "validation", "test"]

    splits = {
        name: df[df["split"] == name].copy()
        for name in split_names
    }

    print("\n========== SPLIT DISTRIBUTION ==========")

    for name, subset in splits.items():

        print(f"\n{name.upper()}: {len(subset)} videos")

        if subset.empty:
            raise ValueError(f"Empty split: {name}")

        for target in targets:

            print(
                target,
                subset[target].value_counts()
                .sort_index().to_dict()
            )

    # Heuristic extraction of YouTube source IDs
    # from recognizable dataset filename patterns
    source_pattern = r"([A-Za-z0-9_-]{11})_\d+_\d+(?=_|$)"

    df["source_id"] = (
        df["video_path"]
        .map(lambda path: Path(path).stem)
        .str.extract(source_pattern, expand=False)
    )

    print("\n========== SOURCE LEAKAGE AUDIT ==========")

    print(
        "Recognizable source IDs:",
        df["source_id"].notna().sum(),
        "/",
        len(df)
    )

    source_sets = {}

    for name in split_names:

        subset = df[df["split"] == name]

        source_sets[name] = set(
            subset["source_id"].dropna()
        )

        print(
            f"{name}: "
            f"{len(source_sets[name])} unique recognized sources"
        )

    total_overlap = 0

    for first, second in combinations(split_names, 2):

        overlap = (
            source_sets[first]
            & source_sets[second]
        )

        total_overlap += len(overlap)

        print(
            f"{first} vs {second}: "
            f"{len(overlap)} shared source IDs"
        )

        if overlap:
            print("Examples:", sorted(overlap)[:5])

    if total_overlap > 0:

        print(
            "\nPotential source leakage detected."
        )

        print(
            "Review the overlap before training."
        )

        return

    # Calculate positive weights using training data only
    train_df = splits["train"]

    print("\n========== CLASS WEIGHTS ==========")

    for target in targets:

        negative = (train_df[target] == 0).sum()
        positive = (train_df[target] == 1).sum()

        if negative == 0 or positive == 0:
            raise ValueError(
                f"Missing training class: {target}"
            )

        weight = negative / positive

        print(
            f"{target}: "
            f"negative={negative}, "
            f"positive={positive}, "
            f"pos_weight={weight:.4f}"
        )

    # Save separate metadata files
    for name, subset in splits.items():

        output_path = BASE_DIR / f"{name}.csv"

        subset.to_csv(
            output_path,
            index=False
        )

        print("Saved:", output_path)

    print("\n========== AUDIT COMPLETED ==========")


if __name__ == "__main__":
    main()
