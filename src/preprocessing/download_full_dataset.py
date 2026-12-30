
import shutil
import time
from pathlib import Path

import pandas as pd

from huggingface_hub import hf_hub_download
from tqdm import tqdm


REPO_ID = "unibuc-cs/MAVOS-DD"

METADATA_PATH = Path("data/raw/full_metadata.csv")
DOWNLOAD_DIR = Path("data/raw/videos")

FAILED_PATH = Path("data/raw/failed_downloads.csv")

MIN_FREE_SPACE = 12 * (1024 ** 3)
MAX_RETRIES = 3


def main():

    df = pd.read_csv(METADATA_PATH)

    DOWNLOAD_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    total_videos = len(df)

    downloaded = 0
    skipped = 0
    failed = []

    remaining_bytes = 0

    # Calculate remaining download size
    for row in df.itertuples(index=False):

        local_path = DOWNLOAD_DIR / row.video_path

        if not (
            local_path.is_file()
            and local_path.stat().st_size == row.size_bytes
        ):
            remaining_bytes += row.size_bytes

    free_space = shutil.disk_usage(
        DOWNLOAD_DIR
    ).free

    print("\n========== DOWNLOAD CONFIGURATION ==========")

    print("Total selected videos:", total_videos)

    print(
        f"Remaining download size: "
        f"{remaining_bytes / (1024 ** 3):.2f} GiB"
    )

    print(
        f"Available disk space: "
        f"{free_space / (1024 ** 3):.2f} GiB"
    )

    # Check available storage before downloading
    if free_space < remaining_bytes + MIN_FREE_SPACE:

        raise RuntimeError(
            "Insufficient disk space while maintaining "
            "the required storage reserve."
        )

    progress = tqdm(
        df.itertuples(index=False),
        total=total_videos,
        desc="Downloading videos"
    )

    consecutive_failures = 0

    for row in progress:

        video_path = row.video_path
        expected_size = int(row.size_bytes)

        local_path = DOWNLOAD_DIR / video_path

        # Reuse completely downloaded videos
        if (
            local_path.is_file()
            and local_path.stat().st_size == expected_size
        ):

            skipped += 1
            consecutive_failures = 0

            progress.set_postfix(
                downloaded=downloaded,
                skipped=skipped,
                failed=len(failed)
            )

            continue

        # Verify storage during download
        free_space = shutil.disk_usage(
            DOWNLOAD_DIR
        ).free

        if free_space < MIN_FREE_SPACE + expected_size:

            print("\nStorage reserve reached.")
            print("Stopping download safely.")

            break

        success = False
        error_message = ""

        # Retry failed downloads
        for attempt in range(1, MAX_RETRIES + 1):

            try:

                downloaded_path = hf_hub_download(
                    repo_id=REPO_ID,
                    filename=video_path,
                    repo_type="dataset",
                    local_dir=DOWNLOAD_DIR,
                    force_download=(
                        local_path.exists()
                        or attempt > 1
                    )
                )

                actual_size = Path(
                    downloaded_path
                ).stat().st_size

                # Validate downloaded file size
                if actual_size != expected_size:

                    raise ValueError(
                        f"File size mismatch: "
                        f"expected {expected_size}, "
                        f"received {actual_size}"
                    )

                downloaded += 1
                success = True

                break

            except Exception as error:

                error_message = str(error)

                if attempt < MAX_RETRIES:
                    time.sleep(2 ** attempt)

        # Record unsuccessful downloads
        if not success:

            failed.append({
                "video_path": video_path,
                "error": error_message
            })

            consecutive_failures += 1

            tqdm.write(
                f"Failed: {video_path}"
            )

        else:

            consecutive_failures = 0

        progress.set_postfix(
            downloaded=downloaded,
            skipped=skipped,
            failed=len(failed)
        )

        # Avoid repeatedly failing if access or network
        # connectivity has been lost
        if consecutive_failures >= 5:

            print("\nToo many consecutive failures.")
            print("Check your internet and dataset access.")

            break

    # Save failed downloads report
    pd.DataFrame(
        failed,
        columns=["video_path", "error"]
    ).to_csv(
        FAILED_PATH,
        index=False
    )

    not_attempted = (
        total_videos
        - downloaded
        - skipped
        - len(failed)
    )

    print("\n========== DOWNLOAD SUMMARY ==========")

    print("Total selected:", total_videos)
    print("Newly downloaded:", downloaded)
    print("Already downloaded:", skipped)
    print("Failed:", len(failed))
    print("Not attempted:", not_attempted)

    print(
        "Total available:",
        downloaded + skipped
    )

    print("Videos saved to:", DOWNLOAD_DIR)
    print("Failure report:", FAILED_PATH)

    print(
        f"Remaining disk space: "
        f"{shutil.disk_usage(DOWNLOAD_DIR).free / (1024 ** 3):.2f} GiB"
    )


if __name__ == "__main__":
    main()
