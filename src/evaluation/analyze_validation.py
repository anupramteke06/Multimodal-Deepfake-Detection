
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.training.dataset import DeepfakeDataset

from src.models.multimodal_model import (
    MultimodalDeepfakeDetector
)


TASKS = {
    "visual": "visual_target",
    "audio": "audio_target",
    "overall": "target"
}


def metrics(targets, predictions):

    return {
        "accuracy": accuracy_score(
            targets, predictions
        ),
        "balanced_accuracy": balanced_accuracy_score(
            targets, predictions
        ),
        "precision": precision_score(
            targets, predictions, zero_division=0
        ),
        "recall": recall_score(
            targets, predictions, zero_division=0
        ),
        "f1": f1_score(
            targets, predictions, zero_division=0
        )
    }


def find_best_threshold(targets, scores):

    candidates = np.unique(
        np.concatenate([
            scores,
            [0.0, 0.5, 1.0]
        ])
    )

    best_threshold = 0.5
    best_key = None

    for threshold in candidates:

        predictions = (
            scores >= threshold
        ).astype(int)

        result = metrics(
            targets,
            predictions
        )

        # Optimize balanced accuracy
        # Prefer thresholds closer to 0.5 on ties
        key = (
            result["balanced_accuracy"],
            -abs(threshold - 0.5)
        )

        if best_key is None or key > best_key:

            best_key = key

            best_threshold = float(threshold)

    return best_threshold


def main():

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    dataset = DeepfakeDataset(
        "data/processed/full/source_disjoint/validation.csv"
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    model = MultimodalDeepfakeDetector()

    checkpoint = torch.load(
        "checkpoints/baseline_model.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    model.eval()

    all_targets = {
        task: []
        for task in TASKS
    }

    all_scores = {
        task: []
        for task in TASKS
    }

    print("Evaluating saved baseline model...")

    with torch.no_grad():

        for batch in loader:

            outputs = model(
                batch["video"].to(device),
                batch["audio"].to(device)
            )

            for task, column in TASKS.items():

                scores = torch.sigmoid(
                    outputs[f"{task}_logits"]
                )

                all_scores[task].extend(
                    scores.cpu().numpy().tolist()
                )

                all_targets[task].extend(
                    batch[column].numpy().tolist()
                )

    thresholds = {}

    report = []

    for task in TASKS:

        y = np.asarray(all_targets[task])

        scores = np.asarray(all_scores[task])

        best_threshold = find_best_threshold(
            y, scores
        )

        thresholds[task] = best_threshold

        print(f"\n========== {task.upper()} ==========")

        for name, threshold in [
            ("default", 0.5),
            ("optimized", best_threshold)
        ]:

            predictions = (
                scores >= threshold
            ).astype(int)

            result = metrics(
                y, predictions
            )

            print(f"\n{name.upper()}")

            print(f"Threshold: {threshold:.6f}")

            for key, value in result.items():

                print(f"{key}: {value:.4f}")

            print(
                confusion_matrix(
                    y, predictions, labels=[0, 1]
                )
            )

            report.append({
                "task": task,
                "method": name,
                "threshold": threshold,
                **result
            })

    # Compare ANN fusion against modality OR rule
    visual_predictions = (
        np.asarray(all_scores["visual"])
        >= thresholds["visual"]
    )

    audio_predictions = (
        np.asarray(all_scores["audio"])
        >= thresholds["audio"]
    )

    or_predictions = (
        visual_predictions | audio_predictions
    ).astype(int)

    result = metrics(
        all_targets["overall"],
        or_predictions
    )

    print("\n========== MODALITY OR BASELINE ==========")

    for key, value in result.items():

        print(f"{key}: {value:.4f}")

    report.append({
        "task": "overall",
        "method": "modality_or",
        "threshold": None,
        **result
    })

    output_path = Path(
        "reports/baseline_validation_analysis.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(report).to_csv(
        output_path,
        index=False
    )

    print("\nReport saved to:", output_path)


if __name__ == "__main__":
    main()
