
import json
from pathlib import Path

import numpy as np
import pandas as pd

import torch

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
    average_precision_score
)

from src.training.dataset import DeepfakeDataset

from src.evaluation.analyze_validation import metrics

from src.evaluation.compare_models import (
    load_model,
    collect_predictions
)


# ================= CONFIGURATION =================

CONFIG_PATH = Path(
    "configs/selected_model.json"
)

TEST_METADATA = Path(
    "data/processed/full/source_disjoint/test.csv"
)

REPORT_DIR = Path("reports")


# ================= MAIN EVALUATION =================

def main():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load frozen model selection configuration
    with open(CONFIG_PATH) as file:

        config = json.load(file)

    architecture = config["architecture"]

    checkpoint_path = config["checkpoint"]

    thresholds = config["thresholds"]

    decision_rule = config["decision_rule"]

    # Select hardware
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    # Load test dataset
    dataset = DeepfakeDataset(
        TEST_METADATA
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    print("\n========== FINAL TEST CONFIGURATION ==========")

    print("Architecture:", architecture)

    print("Decision rule:", decision_rule)

    print("Device:", device)

    print("Test observations:", len(dataset))

    print("Thresholds:", thresholds)

    # Load selected model
    model, checkpoint = load_model(
        architecture,
        checkpoint_path,
        device
    )

    if checkpoint["epoch"] != config["checkpoint_epoch"]:

        raise ValueError(
            "Checkpoint epoch does not match configuration"
        )

    print("Checkpoint epoch:", checkpoint["epoch"])

    # ================= GENERATE PREDICTIONS =================

    print("\nEvaluating held-out test data...")

    targets, scores = collect_predictions(
        model,
        loader,
        device
    )

    # Individual modality predictions
    visual_predictions = (
        scores["visual"] >= thresholds["visual"]
    ).astype(int)

    audio_predictions = (
        scores["audio"] >= thresholds["audio"]
    ).astype(int)

    # Final overall prediction
    if decision_rule == "modality_or":

        overall_predictions = (
            visual_predictions | audio_predictions
        ).astype(int)

        # Signed decision margin
        # A margin >= 0 corresponds to a fake prediction
        overall_scores = np.maximum(

            scores["visual"] - thresholds["visual"],

            scores["audio"] - thresholds["audio"]
        )

    elif decision_rule == "ann":

        overall_scores = scores["overall"]

        overall_predictions = (
            overall_scores >= thresholds["overall"]
        ).astype(int)

    else:

        raise ValueError(
            "Unknown decision rule"
        )

    predictions = {

        "visual": visual_predictions,

        "audio": audio_predictions,

        "overall": overall_predictions
    }

    evaluation_scores = {

        "visual": scores["visual"],

        "audio": scores["audio"],

        "overall": overall_scores
    }

    # ================= CALCULATE TEST METRICS =================

    report = []

    matrices = {}

    for task in [
        "visual",
        "audio",
        "overall"
    ]:

        y_true = targets[task]

        y_pred = predictions[task]

        y_score = evaluation_scores[task]

        result = metrics(
            y_true,
            y_pred
        )

        result["roc_auc"] = roc_auc_score(
            y_true,
            y_score
        )

        result["average_precision"] = (
            average_precision_score(
                y_true,
                y_score
            )
        )

        matrices[task] = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        )

        print(
            f"\n========== {task.upper()} TEST RESULTS =========="
        )

        for name, value in result.items():

            print(f"{name}: {value:.4f}")

        print("\nConfusion matrix:")

        print(matrices[task])

        print("\nClassification report:")

        print(
            classification_report(

                y_true,

                y_pred,

                labels=[0, 1],

                target_names=["Real", "Fake"],

                zero_division=0
            )
        )

        report.append({
            "task": task,
            **result
        })

    # ================= SAVE METRICS =================

    metrics_path = (
        REPORT_DIR / "test_metrics.csv"
    )

    pd.DataFrame(report).to_csv(
        metrics_path,
        index=False
    )

    # ================= CONFUSION MATRIX PLOT =================

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    for ax, task in zip(
        axes,
        ["visual", "audio", "overall"]
    ):

        display = ConfusionMatrixDisplay(

            confusion_matrix=matrices[task],

            display_labels=["Real", "Fake"]
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False
        )

        ax.set_title(
            f"{task.capitalize()} Classification"
        )

    fig.suptitle(
        "Multimodal Deepfake Detection — Test Results",
        fontsize=15
    )

    fig.tight_layout()

    plot_path = (
        REPORT_DIR / "test_confusion_matrices.png"
    )

    fig.savefig(
        plot_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # ================= CATEGORY-WISE EVALUATION =================

    category_report = []

    print("\n========== CATEGORY-WISE DETECTION ==========")

    for visual_target, audio_target in [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1)
    ]:

        mask = (
            (targets["visual"] == visual_target)
            & (targets["audio"] == audio_target)
        )

        count = int(mask.sum())

        if count == 0:

            continue

        correct = int(
            (
                overall_predictions[mask]
                == targets["overall"][mask]
            ).sum()
        )

        accuracy = correct / count

        category_report.append({

            "visual_target": visual_target,

            "audio_target": audio_target,

            "samples": count,

            "correct": correct,

            "accuracy": accuracy
        })

        print(

            f"Visual={visual_target}, "

            f"Audio={audio_target} | "

            f"Correct: {correct}/{count} | "

            f"Accuracy: {accuracy * 100:.2f}%"
        )

    category_path = (
        REPORT_DIR / "test_category_breakdown.csv"
    )

    pd.DataFrame(category_report).to_csv(
        category_path,
        index=False
    )

    # ================= FINAL SUMMARY =================

    print("\n========== TEST EVALUATION COMPLETED ==========")

    print("Test samples:", len(dataset))

    print("Metrics saved to:", metrics_path)

    print("Confusion matrices:", plot_path)

    print("Category breakdown:", category_path)


if __name__ == "__main__":
    main()
