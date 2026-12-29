
import torch
import torch.nn as nn


class VisualCNN(nn.Module):

    def __init__(self, embedding_dim=128):

        super().__init__()

        self.features = nn.Sequential(

            # Convolutional Block 1
            nn.Conv2d(
                3, 16, kernel_size=3,
                stride=2, padding=1
            ),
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

            # Fixed spatial output
            nn.AdaptiveAvgPool2d((2, 2))
        )

        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 2 * 2, embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.projection(x)

        return x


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

    videos = batch["video"].to(device)

    B, T, C, H, W = videos.shape

    model = VisualCNN().to(device)
    model.eval()

    print("Device:", device)
    print("Original video shape:", videos.shape)

    # Combine batch and time dimensions
    frames = videos.reshape(B * T, C, H, W)

    print("CNN input shape:", frames.shape)

    with torch.no_grad():

        features = model(frames)

        print("CNN output shape:", features.shape)

        # Restore the temporal dimension
        features = features.reshape(B, T, -1)

    print("Sequence shape:", features.shape)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("Total parameters:", total_params)
