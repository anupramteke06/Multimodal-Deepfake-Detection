
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.training.dataset import DeepfakeDataset

from src.models.multimodal_model import (
    MultimodalDeepfakeDetector
)


# ================= CONFIGURATION =================

DATA_DIR = Path(
    "data/processed/full/source_disjoint"
)

CHECKPOINT_PATH = Path(
    "checkpoints/best_model.pth"
)

HISTORY_PATH = Path(
    "reports/full_training_history.csv"
)

SEED = 42

LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

PATIENCE = 5
MIN_DELTA = 0.0001

TASKS = {
    "visual": "visual_target",
    "audio": "audio_target",
    "overall": "target"
}

TASK_WEIGHTS = {
    "visual": 0.25,
    "audio": 0.25,
    "overall": 0.50
}


# ================= CLASS WEIGHTS =================

def calculate_class_weights(metadata_path):

    df = pd.read_csv(metadata_path)

    weights = {}

    for task, column in TASKS.items():

        negative = (df[column] == 0).sum()

        positive = (df[column] == 1).sum()

        if negative == 0 or positive == 0:

            raise ValueError(
                f"Missing class for {task}"
            )

        weights[task] = float(
            negative / positive
        )

    return weights


# ================= EVALUATION METRICS =================

def calculate_metrics(targets, probabilities):

    targets = np.asarray(targets)

    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    metrics = {
        "accuracy": accuracy_score(
            targets, predictions
        ),

        "balanced_accuracy": balanced_accuracy_score(
            targets, predictions
        ),

        "precision": precision_score(
            targets, predictions,
            zero_division=0
        ),

        "recall": recall_score(
            targets, predictions,
            zero_division=0
        ),

        "f1": f1_score(
            targets, predictions,
            zero_division=0
        ),

        "roc_auc": (
            roc_auc_score(targets, probabilities)
            if len(np.unique(targets)) == 2
            else float("nan")
        )
    }

    return metrics


# ================= SINGLE EPOCH =================

def run_epoch(
    model,
    loader,
    criteria,
    device,
    optimizer=None,
    description="Training"
):

    training = optimizer is not None

    # Training or evaluation mode
    model.train(training)

    running_loss = 0.0

    total_samples = 0

    all_targets = {
        task: []
        for task in TASKS
    }

    all_probabilities = {
        task: []
        for task in TASKS
    }

    progress = tqdm(
        loader,
        desc=description
    )

    for batch in progress:

        videos = batch["video"].to(device)

        audio = batch["audio"].to(device)

        targets = {
            task: batch[column].to(device)

            for task, column in TASKS.items()
        }

        # Clear previous gradients
        if training:

            optimizer.zero_grad(
                set_to_none=True
            )

        # Enable gradients only during training
        with torch.set_grad_enabled(training):

            # Forward propagation
            outputs = model(videos, audio)

            # Calculate task-specific losses
            losses = {
                task: criteria[task](
                    outputs[f"{task}_logits"],
                    targets[task]
                )

                for task in TASKS
            }

            # Combined multi-task loss
            loss = sum(
                TASK_WEIGHTS[task] * losses[task]

                for task in TASKS
            )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Non-finite loss detected"
                )

            # Backpropagation and optimizer update
            if training:

                loss.backward()

                optimizer.step()

        batch_size = videos.size(0)

        running_loss += (
            loss.item() * batch_size
        )

        total_samples += batch_size

        # Collect predictions for metrics
        for task in TASKS:

            probabilities = torch.sigmoid(
                outputs[f"{task}_logits"].detach()
            )

            all_probabilities[task].extend(
                probabilities.cpu().numpy().tolist()
            )

            all_targets[task].extend(
                targets[task].cpu().numpy().tolist()
            )

        progress.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    epoch_loss = (
        running_loss / total_samples
    )

    results = {
        "loss": epoch_loss
    }

    # Calculate metrics for each task
    for task in TASKS:

        results[task] = calculate_metrics(
            all_targets[task],
            all_probabilities[task]
        )

    return results


# ================= SAVE HISTORY =================

def save_history(history):

    HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(history).to_csv(
        HISTORY_PATH,
        index=False
    )


# ================= PRINT EPOCH RESULTS =================

def print_results(results, name):

    print(f"\n{name} loss: {results['loss']:.4f}")

    for task in TASKS:

        metrics = results[task]

        print(f"\n{task.upper()}")

        print(
            f"Accuracy: "
            f"{metrics['accuracy'] * 100:.2f}%"
        )

        print(
            f"Balanced accuracy: "
            f"{metrics['balanced_accuracy'] * 100:.2f}%"
        )

        print(
            f"Precision: "
            f"{metrics['precision']:.4f}"
        )

        print(
            f"Recall: "
            f"{metrics['recall']:.4f}"
        )

        print(
            f"F1-score: "
            f"{metrics['f1']:.4f}"
        )

        print(
            f"ROC-AUC: "
            f"{metrics['roc_auc']:.4f}"
        )


# ================= MAIN TRAINING =================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=30
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4
    )

    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu"],
        default="auto"
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:

        raise ValueError(
            "Epochs and batch size must be positive"
        )

    torch.manual_seed(SEED)

    np.random.seed(SEED)

    # Select hardware
    if args.device == "auto":

        device = torch.device(
            "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

    else:

        device = torch.device(args.device)

    # ================= LOAD DATA =================

    train_path = DATA_DIR / "train.csv"

    val_path = DATA_DIR / "validation.csv"

    train_dataset = DeepfakeDataset(train_path)

    val_dataset = DeepfakeDataset(val_path)

    train_loader = DataLoader(

        train_dataset,

        batch_size=args.batch_size,

        shuffle=True,

        num_workers=0,

        generator=torch.Generator().manual_seed(SEED)
    )

    val_loader = DataLoader(

        val_dataset,

        batch_size=args.batch_size,

        shuffle=False,

        num_workers=0
    )

    # ================= INITIALIZE MODEL =================

    # Train a fresh model, not the pilot checkpoint
    model = MultimodalDeepfakeDetector().to(device)

    # ================= WEIGHTED LOSS =================

    class_weights = calculate_class_weights(
        train_path
    )

    criteria = {}

    for task, weight in class_weights.items():

        criteria[task] = nn.BCEWithLogitsLoss(

            pos_weight=torch.tensor(
                [weight],
                dtype=torch.float32,
                device=device
            )
        )

    # ================= OPTIMIZER =================

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=WEIGHT_DECAY
    )

    # ================= LEARNING RATE SCHEDULER =================

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(

        optimizer,

        mode="min",

        factor=0.5,

        patience=2,

        threshold=MIN_DELTA,

        threshold_mode="abs",

        min_lr=1e-6
    )

    # ================= EARLY STOPPING =================

    best_val_loss = float("inf")

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    CHECKPOINT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========== TRAINING CONFIGURATION ==========")

    print("Device:", device)

    print("Training samples:", len(train_dataset))

    print("Validation samples:", len(val_dataset))

    print("Training batches:", len(train_loader))

    print("Validation batches:", len(val_loader))

    print("Batch size:", args.batch_size)

    print("Maximum epochs:", args.epochs)

    print("Learning rate:", LEARNING_RATE)

    print("Early stopping patience:", PATIENCE)

    print("\nClass weights:")

    for task, weight in class_weights.items():

        print(f"{task}: {weight:.4f}")

    # ================= TRAINING LOOP =================

    for epoch in range(1, args.epochs + 1):

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\n========== EPOCH {epoch}/{args.epochs} ==========")

        # Training phase
        train_results = run_epoch(

            model=model,

            loader=train_loader,

            criteria=criteria,

            device=device,

            optimizer=optimizer,

            description="Training"
        )

        # Validation phase
        val_results = run_epoch(

            model=model,

            loader=val_loader,

            criteria=criteria,

            device=device,

            optimizer=None,

            description="Validation"
        )

        # Display training summary
        print(f"\nTraining loss: {train_results['loss']:.4f}")

        for task in TASKS:

            print(
                f"{task} training accuracy: "
                f"{train_results[task]['accuracy'] * 100:.2f}%"
            )

        # Display validation metrics
        print_results(
            val_results,
            "Validation"
        )

        # ================= RECORD HISTORY =================

        record = {

            "epoch": epoch,

            "learning_rate": current_lr,

            "train_loss": train_results["loss"],

            "val_loss": val_results["loss"]
        }

        for task in TASKS:

            for metric, value in train_results[task].items():

                record[f"train_{task}_{metric}"] = value

            for metric, value in val_results[task].items():

                record[f"val_{task}_{metric}"] = value

        history.append(record)

        save_history(history)

        # ================= SAVE BEST MODEL =================

        val_loss = val_results["loss"]

        if val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = val_loss

            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": {
                        key: value.detach().cpu()

                        for key, value
                        in model.state_dict().items()
                    },

                    "epoch": epoch,

                    "val_loss": val_loss,

                    "class_weights": class_weights,

                    "task_weights": TASK_WEIGHTS,

                    "seed": SEED
                },

                CHECKPOINT_PATH
            )

            print("\nBest model saved successfully.")

        else:

            epochs_without_improvement += 1

            print(
                "\nEpochs without improvement:",
                epochs_without_improvement,
                "/",
                PATIENCE
            )

        # ================= UPDATE LEARNING RATE =================

        scheduler.step(val_loss)

        new_lr = optimizer.param_groups[0]["lr"]

        if new_lr < current_lr:

            print(
                f"Learning rate reduced: "
                f"{current_lr:.6f} -> {new_lr:.6f}"
            )

        print("Current learning rate:", new_lr)

        # ================= STOP TRAINING =================

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # ================= FINAL SUMMARY =================

    print("\n========== TRAINING COMPLETED ==========")

    print("Best epoch:", best_epoch)

    print(f"Best validation loss: {best_val_loss:.4f}")

    print("Best model:", CHECKPOINT_PATH)

    print("Training history:", HISTORY_PATH)


if __name__ == "__main__":
    main()
