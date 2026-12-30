
import json
from pathlib import Path

import numpy as np
import pandas as pd

import torch

from torch.utils.data import DataLoader

from sklearn.metrics import roc_auc_score

from src.training.dataset import DeepfakeDataset

from src.models.multimodal_model import (
    MultimodalDeepfakeDetector
)

from src.models.transfer_model import (
    TransferMultimodalDeepfakeDetector
)

from src.evaluation.analyze_validation import (
    metrics,
    find_best_threshold,
    TASKS
)


MODELS = {

    "baseline": "checkpoints/baseline_model.pth",

    "resnet18_frozen": "checkpoints/transfer_best_model.pth"
}


# ================= LOAD SAVED MODEL =================

def load_model(architecture, checkpoint_path, device):

    if architecture == "baseline":

        model = MultimodalDeepfakeDetector()

    else:

        # Pretrained weights will be loaded
        # from our saved checkpoint
        model = TransferMultimodalDeepfakeDetector(
            pretrained=False
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    model.eval()

    return model, checkpoint


# ================= VALIDATION PREDICTIONS =================

def collect_predictions(model, loader, device):

    targets = {
        task: []
        for task in TASKS
    }

    scores = {
        task: []
        for task in TASKS
    }

    with torch.no_grad():

        for batch in loader:

            outputs = model(
                batch["video"].to(device),
                batch["audio"].to(device)
            )

            for task, column in TASKS.items():

                probabilities = torch.sigmoid(
                    outputs[f"{task}_logits"]
                )

                scores[task].extend(
                    probabilities.cpu().numpy().tolist()
                )

                targets[task].extend(
                    batch[column].numpy().tolist()
                )

    targets = {
        key: np.asarray(value)
        for key, value in targets.items()
    }

    scores = {
        key: np.asarray(value)
        for key, value in scores.items()
    }

    return targets, scores


# ================= MAIN COMPARISON =================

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

    report = []

    candidates = []

    print("Validation videos:", len(dataset))

    print("Device:", device)

    for architecture, checkpoint_path in MODELS.items():

        print(
            f"\n========== {architecture.upper()} =========="
        )

        model, checkpoint = load_model(
            architecture,
            checkpoint_path,
            device
        )

        targets, scores = collect_predictions(
            model,
            loader,
            device
        )

        thresholds = {}

        optimized_predictions = {}

        print("Saved checkpoint epoch:", checkpoint["epoch"])

        # Optimize individual classifier thresholds
        for task in TASKS:

            threshold = find_best_threshold(
                targets[task],
                scores[task]
            )

            thresholds[task] = threshold

            auc = roc_auc_score(
                targets[task],
                scores[task]
            )

            print(f"\n{task.upper()}")

            for method, cutoff in [
                ("default", 0.5),
                ("optimized", threshold)
            ]:

                predictions = (
                    scores[task] >= cutoff
                ).astype(int)

                result = metrics(
                    targets[task],
                    predictions
                )

                print(
                    f"{method} | "
                    f"Threshold: {cutoff:.6f} | "
                    f"Balanced accuracy: "
                    f"{result['balanced_accuracy']:.4f} | "
                    f"F1: {result['f1']:.4f} | "
                    f"AUC: {auc:.4f}"
                )

                report.append({

                    "architecture": architecture,

                    "task": task,

                    "method": method,

                    "threshold": cutoff,

                    "roc_auc": auc,

                    **result
                })

                if method == "optimized":

                    optimized_predictions[task] = predictions

        # ================= ANN FUSION =================

        ann_result = metrics(

            targets["overall"],

            optimized_predictions["overall"]
        )

        candidates.append({

            "architecture": architecture,

            "checkpoint": checkpoint_path,

            "checkpoint_epoch": checkpoint["epoch"],

            "decision_rule": "ann",

            "thresholds": thresholds.copy(),

            "validation_metrics": ann_result
        })

        # ================= MODALITY OR RULE =================

        or_predictions = (
            optimized_predictions["visual"]
            | optimized_predictions["audio"]
        ).astype(int)

        or_result = metrics(
            targets["overall"],
            or_predictions
        )

        print("\nMODALITY OR RULE")

        for name, value in or_result.items():

            print(f"{name}: {value:.4f}")

        report.append({

            "architecture": architecture,

            "task": "overall",

            "method": "modality_or",

            "threshold": None,

            "roc_auc": None,

            **or_result
        })

        candidates.append({

            "architecture": architecture,

            "checkpoint": checkpoint_path,

            "checkpoint_epoch": checkpoint["epoch"],

            "decision_rule": "modality_or",

            "thresholds": thresholds.copy(),

            "validation_metrics": or_result
        })

        del model

    # ================= SELECT BEST CANDIDATE =================

    print("\n========== FINAL VALIDATION COMPARISON ==========")

    for candidate in candidates:

        result = candidate["validation_metrics"]

        print(

            f"{candidate['architecture']} | "

            f"{candidate['decision_rule']} | "

            f"Balanced accuracy: "
            f"{result['balanced_accuracy']:.4f} | "

            f"F1: {result['f1']:.4f}"
        )

    selected = max(

        candidates,

        key=lambda item: (

            item["validation_metrics"]["balanced_accuracy"],

            item["validation_metrics"]["f1"]
        )
    )

    # Record model selection information
    selected["selection_metric"] = "balanced_accuracy"

    selected["tie_breaker"] = "f1"

    selected["dataset"] = "source_disjoint"

    selected["validation_samples"] = len(dataset)

    # ================= SAVE REPORTS =================

    report_path = Path(
        "reports/model_comparison.csv"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(report).to_csv(
        report_path,
        index=False
    )

    # Save final configuration
    config_path = Path(
        "configs/selected_model.json"
    )

    config_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(config_path, "w") as file:

        json.dump(
            selected,
            file,
            indent=4
        )

    print("\n========== SELECTED MODEL ==========")

    print(json.dumps(selected, indent=4))

    print("\nComparison report:", report_path)

    print("Selected configuration:", config_path)


if __name__ == "__main__":
    main()
