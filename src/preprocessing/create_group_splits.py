
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit


# ================= CONFIGURATION =================

BASE_DIR = Path("data/processed/full")

OUTPUT_DIR = BASE_DIR / "source_disjoint"

SEED = 42
NUM_CANDIDATES = 500

SOURCE_PATTERN = (
    r"([A-Za-z0-9_-]{11})_\d+_\d+(?=_|$)"
)


# ================= SOURCE ID EXTRACTION =================

def extract_source_ids(series):

    return (
        series
        .map(lambda path: Path(path).stem)
        .str.extract(
            SOURCE_PATTERN,
            expand=False
        )
    )


# ================= MAIN PIPELINE =================

def main():

    # Load processed dataset metadata
    df = pd.read_csv(
        BASE_DIR / "processed_metadata.csv"
    )

    # Extract recognizable source IDs
    df["source_id"] = extract_source_ids(
        df["video_path"]
    )

    # Preserve original official dataset split
    df["official_split"] = df["split"]

    # Separate recognized and unknown sources
    excluded = df[df["source_id"].isna()].copy()

    df = df[df["source_id"].notna()].copy()

    df = df.reset_index(drop=True)

    print("\n========== GROUP SPLIT CONFIGURATION ==========")

    print("Usable videos:", len(df))

    print("Unknown source videos:", len(excluded))

    print("Unique source groups:", df["source_id"].nunique())

    # ================= PROTECT PILOT SOURCES =================

    # Keep previously used pilot sources in training
    pilot = pd.read_csv(
        "data/raw/pilot_metadata.csv"
    )

    pilot_sources = set(
        extract_source_ids(
            pilot["video_path"]
        ).dropna()
    )

    groups = df["source_id"].to_numpy()

    forced_mask = df["source_id"].isin(
        pilot_sources
    ).to_numpy()

    forced_train = np.flatnonzero(forced_mask)

    available = np.flatnonzero(~forced_mask)

    print(
        "Videos reserved for training:",
        len(forced_train)
    )

    print(
        "Videos available for splitting:",
        len(available)
    )

    if len(available) == 0:

        raise ValueError(
            "No groups available for evaluation"
        )

    # ================= CATEGORY CONFIGURATION =================

    # Encode audio-visual categories
    # 0 = Real visual + Real audio
    # 1 = Real visual + Fake audio
    # 2 = Fake visual + Real audio
    # 3 = Fake visual + Fake audio

    categories = (
        2 * df["visual_target"]
        + df["audio_target"]
    ).to_numpy()

    category_totals = np.bincount(
        categories,
        minlength=4
    )

    # Identify categories that actually exist
    active_categories = category_totals > 0

    print("\n========== CATEGORY CONFIGURATION ==========")

    print("Category totals:", category_totals)

    print(
        "Available category indices:",
        np.flatnonzero(active_categories)
    )

    print(
        "Unavailable category indices:",
        np.flatnonzero(~active_categories)
    )

    # Desired train, validation and test proportions
    fractions = [0.70, 0.15, 0.15]

    # Account for mandatory training samples
    holdout_fraction = min(
        0.90,
        0.30 * len(df) / len(available)
    )

    # ================= GROUP-BASED SPLITTING =================

    splitter = GroupShuffleSplit(
        n_splits=NUM_CANDIDATES,
        test_size=holdout_fraction,
        random_state=SEED
    )

    best_score = float("inf")

    best_splits = None

    print("\nSearching for balanced group splits...")

    for attempt, (train_local, holdout_local) in enumerate(
        splitter.split(
            available,
            groups=groups[available]
        )
    ):

        # Combine mandatory pilot groups and new training groups
        train_idx = np.concatenate([
            forced_train,
            available[train_local]
        ])

        # Remaining samples for validation and testing
        holdout_idx = available[holdout_local]

        second_split = GroupShuffleSplit(
            n_splits=1,
            test_size=0.5,
            random_state=SEED + attempt
        )

        val_local, test_local = next(
            second_split.split(
                holdout_idx,
                groups=groups[holdout_idx]
            )
        )

        val_idx = holdout_idx[val_local]

        test_idx = holdout_idx[test_local]

        candidate = [
            train_idx,
            val_idx,
            test_idx
        ]

        score = 0.0

        valid_candidate = True

        # Evaluate candidate distribution
        for indices, fraction in zip(
            candidate,
            fractions
        ):

            counts = np.bincount(
                categories[indices],
                minlength=4
            )

            # Require examples from available categories only
            if (counts[active_categories] < 5).any():

                valid_candidate = False

                break

            expected = category_totals * fraction

            # Measure category distribution deviation
            score += np.mean(
                (
                    (
                        counts[active_categories]
                        - expected[active_categories]
                    )
                    / np.maximum(
                        expected[active_categories],
                        1
                    )
                ) ** 2
            )

            # Measure dataset size deviation
            score += (
                len(indices) / len(df)
                - fraction
            ) ** 2

        # Retain the best valid candidate
        if valid_candidate and score < best_score:

            best_score = score

            best_splits = candidate

    if best_splits is None:

        raise RuntimeError(
            "No suitable group split was found"
        )

    # ================= CREATE DATASET PARTITIONS =================

    names = [
        "train",
        "validation",
        "test"
    ]

    split_data = {}

    for name, indices in zip(
        names,
        best_splits
    ):

        subset = df.iloc[indices].copy()

        subset["split"] = name

        # Shuffle metadata rows
        split_data[name] = subset.sample(
            frac=1,
            random_state=SEED
        ).reset_index(drop=True)

    # ================= SOURCE LEAKAGE CHECK =================

    print("\n========== SOURCE LEAKAGE CHECK ==========")

    for first, second in combinations(names, 2):

        overlap = (
            set(split_data[first]["source_id"])
            & set(split_data[second]["source_id"])
        )

        print(
            f"{first} vs {second}: "
            f"{len(overlap)} shared sources"
        )

        if overlap:

            raise ValueError(
                "Source leakage detected"
            )

    # Verify pilot sources are excluded from evaluation
    for name in ["validation", "test"]:

        overlap = (
            set(split_data[name]["source_id"])
            & pilot_sources
        )

        if overlap:

            raise ValueError(
                "Pilot source leakage detected"
            )

    print("Pilot source leakage: 0")

    # Verify all eligible samples were assigned exactly once
    combined = pd.concat(
        split_data.values(),
        ignore_index=True
    )

    if combined["video_path"].duplicated().any():

        raise ValueError(
            "Duplicate video assignments detected"
        )

    if set(combined["video_path"]) != set(df["video_path"]):

        raise ValueError(
            "Missing or unexpected video assignments"
        )

    print("Video assignment integrity: Passed")

    # ================= SAVE DATASET SPLITS =================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========== FINAL GROUP SPLITS ==========")

    for name, subset in split_data.items():

        print(f"\n{name.upper()}")

        print("Videos:", len(subset))

        print(
            "Percentage:",
            f"{len(subset) / len(df) * 100:.2f}%"
        )

        print(
            "Unique sources:",
            subset["source_id"].nunique()
        )

        print("\nCategory distribution:")

        print(
            subset.groupby([
                "visual_target",
                "audio_target"
            ]).size()
        )

        print("\nOverall distribution:")

        print(
            subset["target"].value_counts()
            .sort_index()
        )

        output_path = OUTPUT_DIR / f"{name}.csv"

        subset.to_csv(
            output_path,
            index=False
        )

        print("Saved:", output_path)

    # Save unknown source samples separately
    excluded.to_csv(
        OUTPUT_DIR / "excluded_unknown_source.csv",
        index=False
    )

    # ================= CALCULATE CLASS WEIGHTS =================

    train_df = split_data["train"]

    print("\n========== TRAINING CLASS WEIGHTS ==========")

    for column in [
        "visual_target",
        "audio_target",
        "target"
    ]:

        negatives = (
            train_df[column] == 0
        ).sum()

        positives = (
            train_df[column] == 1
        ).sum()

        if negatives == 0 or positives == 0:

            raise ValueError(
                f"Missing training class for {column}"
            )

        weight = negatives / positives

        print(
            f"{column}: "
            f"Real={negatives}, "
            f"Fake={positives}, "
            f"Weight={weight:.4f}"
        )

    # ================= FINAL SUMMARY =================

    print("\n========== GROUP SPLITTING SUMMARY ==========")

    print("Total eligible videos:", len(df))

    print("Training videos:", len(split_data["train"]))

    print("Validation videos:", len(split_data["validation"]))

    print("Testing videos:", len(split_data["test"]))

    print("Excluded unknown sources:", len(excluded))

    print("Best split balance score:", best_score)

    print("Output directory:", OUTPUT_DIR)

    print("\n========== GROUP SPLITTING COMPLETED ==========")


if __name__ == "__main__":
    main()
