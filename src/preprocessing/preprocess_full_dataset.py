
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# Reuse existing preprocessing functions
from src.preprocessing.preprocess_dataset import (
    create_face_detector,
    extract_visual_features,
    extract_audio_features
)


RAW_DIR = Path("data/raw/videos")

PROCESSED_DIR = Path("data/processed/full")

METADATA_PATH = Path("data/raw/full_metadata.csv")

PILOT_METADATA = Path(
    "data/processed/pilot/processed_metadata.csv"
)

OUTPUT_METADATA = (
    PROCESSED_DIR / "processed_metadata.csv"
)

FAILED_METADATA = (
    PROCESSED_DIR / "failed_samples.csv"
)

SAVE_INTERVAL = 25

MIN_FREE_SPACE = 10 * (1024 ** 3)


# ================= LOAD EXISTING RECORDS =================

def load_records(path):

    if not path.exists():
        return {}

    df = pd.read_csv(path)

    return {
        row["video_path"]: row.to_dict()
        for _, row in df.iterrows()
    }


# ================= VALIDATE CACHED FILES =================

def validate_cached_file(record):

    if record is None:
        return False

    try:

        path = Path(record["processed_path"])

        if not path.is_file():
            return False

        with np.load(path, allow_pickle=False) as data:

            frames = data["frames"]
            mel = data["mel"]
            face_mask = data["face_mask"]

            return (
                frames.shape == (16, 224, 224, 3)
                and frames.dtype == np.uint8
                and mel.shape == (64, 601)
                and np.isfinite(mel).all()
                and face_mask.shape == (16,)
                and face_mask.dtype == np.bool_
                and face_mask.sum() >= 12
                and int(record["valid_faces"]) == face_mask.sum()
                and int(record["original_audio_samples"]) > 0
            )

    except Exception:

        return False


# ================= SAVE REPORTS =================

def save_reports(successful, failed, columns):

    processed_df = pd.DataFrame(
        successful.values(),
        columns=columns
    )

    failed_df = pd.DataFrame(
        failed.values(),
        columns=[
            "video_path",
            "split",
            "visual_target",
            "audio_target",
            "error"
        ]
    )

    # Save to temporary files first
    temp_processed = OUTPUT_METADATA.with_suffix(".tmp")
    temp_failed = FAILED_METADATA.with_suffix(".tmp")

    processed_df.to_csv(
        temp_processed,
        index=False
    )

    failed_df.to_csv(
        temp_failed,
        index=False
    )

    # Replace original reports atomically
    temp_processed.replace(OUTPUT_METADATA)
    temp_failed.replace(FAILED_METADATA)


# ================= MAIN PIPELINE =================

def main():

    df = pd.read_csv(METADATA_PATH)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    selected_paths = set(df["video_path"])

    # Load previous processing progress
    successful = {
        path: record
        for path, record in load_records(
            OUTPUT_METADATA
        ).items()
        if path in selected_paths
    }

    # Load existing pilot records
    pilot_records = load_records(
        PILOT_METADATA
    )

    failed = {}

    newly_processed = 0
    reused_pilot = 0
    reused_full = 0

    columns = list(df.columns) + [
        "processed_path",
        "valid_faces",
        "original_audio_samples"
    ]

    detector = create_face_detector()

    print("\n========== PREPROCESSING CONFIGURATION ==========")

    print("Total selected videos:", len(df))
    print("Existing full records:", len(successful))
    print("Available pilot records:", len(pilot_records))

    print(
        f"Available storage: "
        f"{shutil.disk_usage(PROCESSED_DIR).free / 1024**3:.2f} GiB"
    )

    progress = tqdm(
        df.iterrows(),
        total=len(df),
        desc="Preprocessing videos"
    )

    try:

        for step, (_, row) in enumerate(progress, start=1):

            relative_path = row["video_path"]

            video_path = RAW_DIR / relative_path

            record = row.to_dict()

            cached_record = successful.get(relative_path)
            pilot_record = pilot_records.get(relative_path)

            # Reuse full dataset progress
            if validate_cached_file(cached_record):

                for key in [
                    "processed_path",
                    "valid_faces",
                    "original_audio_samples"
                ]:
                    record[key] = cached_record[key]

                successful[relative_path] = record
                reused_full += 1

            # Reuse previously processed pilot data
            elif validate_cached_file(pilot_record):

                for key in [
                    "processed_path",
                    "valid_faces",
                    "original_audio_samples"
                ]:
                    record[key] = pilot_record[key]

                successful[relative_path] = record
                reused_pilot += 1

            else:

                # Remove any invalid cached metadata
                successful.pop(relative_path, None)

                # Check remaining disk space
                free_space = shutil.disk_usage(
                    PROCESSED_DIR
                ).free

                if free_space < MIN_FREE_SPACE:

                    print("\nStorage reserve reached.")
                    print("Stopping preprocessing safely.")

                    break

                temp_path = None

                try:

                    # Visual feature extraction
                    frames, face_mask = extract_visual_features(
                        video_path,
                        detector
                    )

                    # Audio feature extraction
                    mel, audio_length = extract_audio_features(
                        video_path
                    )

                    # Validate processed data
                    if frames.shape != (16, 224, 224, 3):
                        raise ValueError("Invalid video shape")

                    if mel.shape != (64, 601):
                        raise ValueError("Invalid Mel shape")

                    if not np.isfinite(mel).all():
                        raise ValueError("Invalid Mel values")

                    if face_mask.shape != (16,):
                        raise ValueError("Invalid face mask")

                    # Generate output location
                    output_path = (
                        PROCESSED_DIR / relative_path
                    ).with_suffix(".npz")

                    output_path.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    # Save to temporary file
                    temp_path = output_path.with_name(
                        output_path.name + ".tmp.npz"
                    )

                    np.savez_compressed(
                        temp_path,
                        frames=frames,
                        mel=mel,
                        face_mask=face_mask
                    )

                    # Rename only after successful saving
                    temp_path.replace(output_path)

                    # Update metadata
                    record["processed_path"] = str(
                        output_path
                    )

                    record["valid_faces"] = int(
                        face_mask.sum()
                    )

                    record["original_audio_samples"] = (
                        audio_length
                    )

                    successful[relative_path] = record

                    newly_processed += 1

                except Exception as error:

                    failed[relative_path] = {
                        "video_path": relative_path,
                        "split": row["split"],
                        "visual_target": row["visual_target"],
                        "audio_target": row["audio_target"],
                        "error": str(error)
                    }

                    tqdm.write(
                        f"Failed: {relative_path} | {error}"
                    )

                finally:

                    if temp_path is not None:
                        temp_path.unlink(missing_ok=True)

            # Save progress periodically
            if step % SAVE_INTERVAL == 0:

                save_reports(
                    successful,
                    failed,
                    columns
                )

            progress.set_postfix(
                new=newly_processed,
                pilot=reused_pilot,
                resumed=reused_full,
                failed=len(failed)
            )

    except KeyboardInterrupt:

        print("\nPreprocessing interrupted by user.")
        print("Saving current progress...")

    finally:

        progress.close()

        save_reports(
            successful,
            failed,
            columns
        )

    processed_df = pd.DataFrame(
        successful.values(),
        columns=columns
    )

    pending = (
        len(df) - len(successful) - len(failed)
    )

    print("\n========== PREPROCESSING SUMMARY ==========")

    print("Total selected:", len(df))
    print("Newly processed:", newly_processed)
    print("Reused pilot samples:", reused_pilot)
    print("Reused full samples:", reused_full)
    print("Total successful:", len(successful))
    print("Failed this run:", len(failed))
    print("Pending:", pending)

    if not processed_df.empty:

        print("\nSplit distribution:")
        print(processed_df["split"].value_counts())

        print("\nCategory distribution:")

        print(
            processed_df.groupby([
                "split",
                "visual_target",
                "audio_target"
            ]).size()
        )

        print(
            "\nAverage valid faces:",
            processed_df["valid_faces"].mean()
        )

    print("\nMetadata saved to:", OUTPUT_METADATA)

    print("Failed records:", FAILED_METADATA)

    print(
        f"Remaining storage: "
        f"{shutil.disk_usage(PROCESSED_DIR).free / 1024**3:.2f} GiB"
    )


if __name__ == "__main__":
    main()
