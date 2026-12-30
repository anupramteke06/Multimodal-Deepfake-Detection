
import torch
import torch.nn as nn

from torchvision.models import (
    resnet18,
    ResNet18_Weights
)

from src.models.visual_lstm import VisualEncoder

from src.models.multimodal_model import (
    MultimodalDeepfakeDetector
)


# ================= PRETRAINED VISUAL CNN =================

class PretrainedVisualCNN(nn.Module):

    def __init__(
        self,
        embedding_dim=128,
        pretrained=True
    ):

        super().__init__()

        # Load pretrained ResNet-18
        weights = (
            ResNet18_Weights.DEFAULT
            if pretrained
            else None
        )

        self.backbone = resnet18(
            weights=weights
        )

        # Remove original ImageNet classifier
        self.backbone.fc = nn.Identity()

        # Freeze pretrained parameters
        for parameter in self.backbone.parameters():

            parameter.requires_grad = False

        # Prevent pretrained batch normalization updates
        self.backbone.eval()

        # ImageNet normalization values
        self.register_buffer(
            "mean",
            torch.tensor([
                0.485,
                0.456,
                0.406
            ]).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor([
                0.229,
                0.224,
                0.225
            ]).view(1, 3, 1, 1)
        )

        # Convert 512 ResNet features to 128
        self.projection = nn.Sequential(

            nn.Linear(
                512,
                embedding_dim
            ),

            nn.ReLU(),

            nn.Dropout(0.3)
        )

    def train(self, mode=True):

        super().train(mode)

        # Keep frozen backbone in evaluation mode
        self.backbone.eval()

        return self

    def forward(self, x):

        # Normalize images for pretrained ResNet
        x = (x - self.mean) / self.std

        # Extract fixed pretrained features
        with torch.no_grad():

            features = self.backbone(x)

        # Trainable projection layer
        features = self.projection(features)

        return features


# ================= TRANSFER VISUAL ENCODER =================

class TransferVisualEncoder(VisualEncoder):

    def __init__(
        self,
        embedding_dim=128,
        hidden_dim=128,
        pretrained=True
    ):

        super().__init__(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim
        )

        # Replace custom CNN with pretrained ResNet
        self.cnn = PretrainedVisualCNN(
            embedding_dim=embedding_dim,
            pretrained=pretrained
        )


# ================= TRANSFER MULTIMODAL MODEL =================

class TransferMultimodalDeepfakeDetector(
    MultimodalDeepfakeDetector
):

    def __init__(self, pretrained=True):

        super().__init__()

        # Replace visual branch
        self.visual_encoder = TransferVisualEncoder(
            embedding_dim=128,
            hidden_dim=128,
            pretrained=pretrained
        )


# ================= MODEL VERIFICATION =================

if __name__ == "__main__":

    from torch.utils.data import DataLoader

    from src.training.dataset import DeepfakeDataset

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    dataset = DeepfakeDataset(
        "data/processed/full/source_disjoint/train.csv"
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0
    )

    batch = next(iter(loader))

    videos = batch["video"].to(device)

    audio = batch["audio"].to(device)

    model = TransferMultimodalDeepfakeDetector(
        pretrained=True
    ).to(device)

    # Verify frozen backbone behavior
    model.train()

    print(
        "ResNet backbone training mode:",
        model.visual_encoder.cnn.backbone.training
    )

    model.eval()

    with torch.no_grad():

        outputs = model(
            videos,
            audio
        )

    print("\n========== TRANSFER MODEL ==========")

    print("Device:", device)

    for key, value in outputs.items():

        print(key, ":", value.shape)

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen_params = (
        total_params - trainable_params
    )

    print("\nTotal parameters:", total_params)

    print("Trainable parameters:", trainable_params)

    print("Frozen parameters:", frozen_params)
