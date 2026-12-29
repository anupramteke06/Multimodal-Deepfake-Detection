
import torch
import torch.nn as nn


class AudioCNN(nn.Module):

    def __init__(self, embedding_dim=128):

        super().__init__()

        self.features = nn.Sequential(

            # Convolutional Block 1
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolutional Block 2
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolutional Block 3
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Convolutional Block 4
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Preserve coarse time-frequency information
            nn.AdaptiveAvgPool2d((2, 4))
        )

        # Audio feature embedding
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 2 * 4, embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        # Separate audio prediction head
        self.classifier = nn.Linear(
            embedding_dim, 1
        )

    def forward(self, audio):

        x = self.features(audio)

        audio_features = self.projection(x)

        audio_logits = self.classifier(
            audio_features
        ).squeeze(-1)

        return audio_features, audio_logits


if __name__ == "__main__":

    from torch.utils.data import DataLoader
    from src.training.dataset import DeepfakeDataset

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    dataset = DeepfakeDataset(
        "data/processed/pilot/processed_metadata.csv"
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False
    )

    batch = next(iter(loader))

    audio = batch["audio"].to(device)

    model = AudioCNN().to(device)
    model.eval()

    with torch.no_grad():

        features, logits = model(audio)

        probabilities = torch.sigmoid(logits)

    print("Device:", device)

    print("\n========== AUDIO ENCODER ==========")

    print("Input shape:", audio.shape)

    print("Audio feature shape:", features.shape)

    print("Audio logits shape:", logits.shape)

    print("\nAudio probabilities:")
    print(probabilities.cpu())

    print("\nActual audio targets:")
    print(batch["audio_target"])

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("\nTotal parameters:", total_params)
