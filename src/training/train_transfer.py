
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from src.training.dataset import DeepfakeDataset

from src.models.transfer_model import (
    TransferMultimodalDeepfakeDetector
)

# Reuse baseline training functions
from src.training.train_full import (
    run_epoch,
    calculate_class_weights,
    print_results,
    TASKS,
    TASK_WEIGHTS,
    SEED,
    LEARNING_RATE,
    WEIGHT_DECAY,
    PATIENCE,
    MIN_DELTA,
    DATA_DIR
)


# ================= OUTPUT CONFIGURATION =================

CHECKPOINT_PATH = Path(
    "checkpoints/transfer_best_model.pth"
)

HISTORY_PATH = Path(
    "reports/transfer_training_history.csv"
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

    # ================= SELECT DEVICE =================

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

    train_dataset = DeepfakeDataset(
        train_path
    )

    val_dataset = DeepfakeDataset(
        val_path
    )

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

    model = TransferMultimodalDeepfakeDetector(
        pretrained=True
    ).to(device)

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

    # Optimize only trainable parameters
    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.Adam(

        trainable_parameters,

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

    HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========== TRANSFER TRAINING CONFIGURATION ==========")

    print("Device:", device)

    print("Training samples:", len(train_dataset))

    print("Validation samples:", len(val_dataset))

    print("Training batches:", len(train_loader))

    print("Validation batches:", len(val_loader))

    print("Batch size:", args.batch_size)

    print("Maximum epochs:", args.epochs)

    print("Learning rate:", LEARNING_RATE)

    print(
        "Trainable parameters:",
        sum(p.numel() for p in trainable_parameters)
    )

    print("\nClass weights:")

    for task, weight in class_weights.items():

        print(f"{task}: {weight:.4f}")

    # ================= TRAINING LOOP =================

    for epoch in range(1, args.epochs + 1):

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"\n========== EPOCH {epoch}/{args.epochs} =========="
        )

        # Training
        train_results = run_epoch(

            model=model,

            loader=train_loader,

            criteria=criteria,

            device=device,

            optimizer=optimizer,

            description="Training"
        )

        # Validation
        val_results = run_epoch(

            model=model,

            loader=val_loader,

            criteria=criteria,

            device=device,

            optimizer=None,

            description="Validation"
        )

        # Display training results
        print(
            f"\nTraining loss: "
            f"{train_results['loss']:.4f}"
        )

        for task in TASKS:

            print(
                f"{task} training accuracy: "
                f"{train_results[task]['accuracy'] * 100:.2f}%"
            )

        # Display validation results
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

        pd.DataFrame(history).to_csv(
            HISTORY_PATH,
            index=False
        )

        # ================= SAVE BEST MODEL =================

        val_loss = val_results["loss"]

        if val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = val_loss

            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                {
                    "architecture": "resnet18_frozen",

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

            print("\nBest transfer model saved.")

        else:

            epochs_without_improvement += 1

            print(
                "\nEpochs without improvement:",
                epochs_without_improvement,
                "/",
                PATIENCE
            )

        # ================= LEARNING RATE UPDATE =================

        scheduler.step(val_loss)

        new_lr = optimizer.param_groups[0]["lr"]

        if new_lr < current_lr:

            print(
                f"Learning rate reduced: "
                f"{current_lr:.6f} -> {new_lr:.6f}"
            )

        print("Current learning rate:", new_lr)

        # ================= EARLY STOPPING CHECK =================

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # ================= FINAL SUMMARY =================

    print("\n========== TRANSFER TRAINING COMPLETED ==========")

    print("Best epoch:", best_epoch)

    print(
        f"Best validation loss: "
        f"{best_val_loss:.4f}"
    )

    print("Best model:", CHECKPOINT_PATH)

    print("Training history:", HISTORY_PATH)


if __name__ == "__main__":
    main()
