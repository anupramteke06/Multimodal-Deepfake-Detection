
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from tqdm import tqdm

from src.training.dataset import DeepfakeDataset
from src.models.multimodal_model import (
    MultimodalDeepfakeDetector
)


def main():

    # Training configuration
    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu"],
        default="auto"
    )

    args = parser.parse_args()

    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 0.0001
    SEED = 42

    torch.manual_seed(SEED)

    # Select hardware
    if args.device == "auto":
        device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    else:
        device = torch.device(args.device)

    # Load pilot dataset
    dataset = DeepfakeDataset(
        "data/processed/pilot/processed_metadata.csv"
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED)
    )

    # Initialize model
    model = MultimodalDeepfakeDetector().to(device)

    # Loss function
    criterion = nn.BCEWithLogitsLoss()

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    print("\n========== TRAINING CONFIGURATION ==========")

    print("Device:", device)
    print("Training videos:", len(dataset))
    print("Batch size:", args.batch_size)
    print("Batches per epoch:", len(loader))
    print("Epochs:", args.epochs)
    print("Learning rate:", LEARNING_RATE)

    # Training loop
    for epoch in range(args.epochs):

        model.train()

        running_loss = 0.0

        visual_correct = 0
        audio_correct = 0
        overall_correct = 0

        total_samples = 0

        progress = tqdm(
            loader,
            desc=f"Epoch {epoch + 1}/{args.epochs}"
        )

        for batch in progress:

            # Move input data to device
            videos = batch["video"].to(device)
            audio = batch["audio"].to(device)

            # Move actual labels to device
            visual_targets = batch["visual_target"].to(device)
            audio_targets = batch["audio_target"].to(device)
            overall_targets = batch["target"].to(device)

            # Step 1: Clear previous gradients
            optimizer.zero_grad(set_to_none=True)

            # Step 2: Forward propagation
            outputs = model(videos, audio)

            # Step 3: Calculate individual losses
            visual_loss = criterion(
                outputs["visual_logits"],
                visual_targets
            )

            audio_loss = criterion(
                outputs["audio_logits"],
                audio_targets
            )

            overall_loss = criterion(
                outputs["overall_logits"],
                overall_targets
            )

            # Step 4: Combined multi-task loss
            loss = (
                0.25 * visual_loss
                + 0.25 * audio_loss
                + 0.50 * overall_loss
            )

            # Stop if numerical instability occurs
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss detected")

            # Step 5: Backpropagation
            loss.backward()

            # Step 6: Update model parameters
            optimizer.step()

            # Calculate training metrics
            with torch.no_grad():

                batch_size = videos.size(0)

                running_loss += loss.item() * batch_size

                visual_predictions = (
                    outputs["visual_logits"] >= 0
                ).float()

                audio_predictions = (
                    outputs["audio_logits"] >= 0
                ).float()

                overall_predictions = (
                    outputs["overall_logits"] >= 0
                ).float()

                visual_correct += (
                    visual_predictions == visual_targets
                ).sum().item()

                audio_correct += (
                    audio_predictions == audio_targets
                ).sum().item()

                overall_correct += (
                    overall_predictions == overall_targets
                ).sum().item()

                total_samples += batch_size

            progress.set_postfix(
                loss=f"{loss.item():.4f}"
            )

        # Epoch metrics
        epoch_loss = running_loss / total_samples

        visual_accuracy = (
            100 * visual_correct / total_samples
        )

        audio_accuracy = (
            100 * audio_correct / total_samples
        )

        overall_accuracy = (
            100 * overall_correct / total_samples
        )

        print(f"\n========== EPOCH {epoch + 1} RESULTS ==========")

        print(f"Training loss: {epoch_loss:.4f}")

        print(f"Visual accuracy: {visual_accuracy:.2f}%")

        print(f"Audio accuracy: {audio_accuracy:.2f}%")

        print(f"Overall accuracy: {overall_accuracy:.2f}%")

    # Save trained pilot model
    Path("checkpoints").mkdir(exist_ok=True)

    checkpoint_path = "checkpoints/pilot_model.pth"

    torch.save(
        {
            "model_state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
            "epochs": args.epochs,
            "learning_rate": LEARNING_RATE,
            "seed": SEED
        },
        checkpoint_path
    )

    print("\n========== TRAINING COMPLETED ==========")

    print("Model saved to:", checkpoint_path)


if __name__ == "__main__":
    main()
