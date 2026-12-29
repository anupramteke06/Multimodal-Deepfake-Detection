import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader


class DeepfakeDataset(Dataset):

    def __init__(self, metadata_path):

        self.df = pd.read_csv(metadata_path)

    def __len__(self):

        return len(self.df)

    def __getitem__(self, index):

        # Get metadata for one video
        row = self.df.iloc[index]

        # Load preprocessed arrays
        with np.load(
            row["processed_path"],
            allow_pickle=False
        ) as data:

            frames = data["frames"]
            mel = data["mel"]
            face_mask = data["face_mask"]

        # Convert visual frames into PyTorch tensor
        frames = torch.from_numpy(frames).float()

        # Normalize pixels from 0-255 to 0-1
        frames = frames / 255.0

        # Rearrange dimensions
        # (T, H, W, C) -> (T, C, H, W)
        frames = frames.permute(0, 3, 1, 2).contiguous()

        # Convert Mel spectrogram to tensor
        mel = torch.from_numpy(mel).float()

        # Scale relative decibel values to 0-1
        mel = (mel.clamp(-80, 0) + 80) / 80

        # Add channel dimension
        mel = mel.unsqueeze(0)

        # Convert labels to tensors
        visual_target = torch.tensor(
            row["visual_target"],
            dtype=torch.float32
        )

        audio_target = torch.tensor(
            row["audio_target"],
            dtype=torch.float32
        )

        target = torch.tensor(
            row["target"],
            dtype=torch.float32
        )

        return {
            "video": frames,
            "audio": mel,
            "visual_target": visual_target,
            "audio_target": audio_target,
            "target": target,
            "face_mask": torch.from_numpy(face_mask)
        }


# ================= TEST DATASET =================

if __name__ == "__main__":

    dataset = DeepfakeDataset(
        "data/processed/pilot/processed_metadata.csv"
    )

    print("Total observations:", len(dataset))

    sample = dataset[0]

    print("\n========== SINGLE SAMPLE ==========")

    for key, value in sample.items():
        print(key, ":", value.shape)

    print("\nVisual target:", sample["visual_target"])
    print("Audio target:", sample["audio_target"])
    print("Overall target:", sample["target"])

    # Create DataLoader
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(42)
    )

    print("\nTotal batches:", len(loader))

    # Retrieve first batch
    batch = next(iter(loader))

    print("\n========== BATCH INFORMATION ==========")

    for key, value in batch.items():
        print(key, ":", value.shape)

    print("\nMPS available:", torch.backends.mps.is_available())