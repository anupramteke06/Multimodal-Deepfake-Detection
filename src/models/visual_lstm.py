
import torch
import torch.nn as nn

from src.models.visual_cnn import VisualCNN


class VisualEncoder(nn.Module):

    def __init__(
        self,
        embedding_dim=128,
        hidden_dim=128
    ):

        super().__init__()

        # Spatial feature extraction
        self.cnn = VisualCNN(
            embedding_dim=embedding_dim
        )

        # Temporal feature extraction
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )

        # Regularization
        self.dropout = nn.Dropout(0.3)

        # Separate visual prediction head
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, videos):

        B, T, C, H, W = videos.shape

        # Process all frames through CNN
        frames = videos.reshape(B * T, C, H, W)

        frame_features = self.cnn(frames)

        # Restore video sequence
        frame_features = frame_features.reshape(
            B, T, -1
        )

        # Process sequence through LSTM
        lstm_output, (hidden, cell) = self.lstm(
            frame_features
        )

        # Final hidden state
        visual_features = hidden[-1]

        visual_features = self.dropout(
            visual_features
        )

        # Visual manipulation prediction
        visual_logits = self.classifier(
            visual_features
        ).squeeze(-1)

        return visual_features, visual_logits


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

    model = VisualEncoder().to(device)
    model.eval()

    with torch.no_grad():

        features, logits = model(videos)

        probabilities = torch.sigmoid(logits)

    print("Device:", device)

    print("\n========== VISUAL ENCODER ==========")

    print("Input shape:", videos.shape)

    print("Visual feature shape:", features.shape)

    print("Visual logits shape:", logits.shape)

    print("\nVisual probabilities:")
    print(probabilities.cpu())

    print("\nActual visual targets:")
    print(batch["visual_target"])

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("\nTotal parameters:", total_params)
