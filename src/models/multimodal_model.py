
import torch
import torch.nn as nn

from src.models.visual_lstm import VisualEncoder
from src.models.audio_cnn import AudioCNN


class MultimodalDeepfakeDetector(nn.Module):

    def __init__(self):

        super().__init__()

        # Visual branch: CNN + LSTM
        self.visual_encoder = VisualEncoder(
            embedding_dim=128,
            hidden_dim=128
        )

        # Audio branch: CNN
        self.audio_encoder = AudioCNN(
            embedding_dim=128
        )

        # ANN feature fusion classifier
        self.fusion = nn.Sequential(

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 1)
        )

    def forward(self, video, audio):

        # Extract visual features and logits
        visual_features, visual_logits = (
            self.visual_encoder(video)
        )

        # Extract audio features and logits
        audio_features, audio_logits = (
            self.audio_encoder(audio)
        )

        # Multimodal feature concatenation
        fused_features = torch.cat(
            [visual_features, audio_features],
            dim=1
        )

        # Overall deepfake prediction
        overall_logits = self.fusion(
            fused_features
        ).squeeze(-1)

        return {
            "visual_logits": visual_logits,
            "audio_logits": audio_logits,
            "overall_logits": overall_logits,
            "fused_features": fused_features
        }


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
        shuffle=False,
        num_workers=0
    )

    batch = next(iter(loader))

    videos = batch["video"].to(device)
    audio = batch["audio"].to(device)

    model = MultimodalDeepfakeDetector().to(device)

    model.eval()

    with torch.no_grad():

        outputs = model(videos, audio)

    print("Device:", device)

    print("\n========== MULTIMODAL MODEL ==========")

    for key, value in outputs.items():
        print(key, ":", value.shape)

    print("\n========== PREDICTIONS ==========")

    print("Visual probabilities:")
    print(torch.sigmoid(outputs["visual_logits"]).cpu())

    print("Audio probabilities:")
    print(torch.sigmoid(outputs["audio_logits"]).cpu())

    print("Overall probabilities:")
    print(torch.sigmoid(outputs["overall_logits"]).cpu())

    print("\n========== ACTUAL LABELS ==========")

    print("Visual:", batch["visual_target"])
    print("Audio:", batch["audio_target"])
    print("Overall:", batch["target"])

    print("\n========== MODEL PARAMETERS ==========")

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_params)
    print("Trainable parameters:", trainable_params)
