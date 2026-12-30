
import argparse
import json
import threading

from pathlib import Path

import torch

from src.preprocessing.preprocess_dataset import (
    create_face_detector,
    extract_visual_features,
    extract_audio_features
)

from src.models.multimodal_model import (
    MultimodalDeepfakeDetector
)

from src.models.transfer_model import (
    TransferMultimodalDeepfakeDetector
)


# ================= PROJECT CONFIGURATION =================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    PROJECT_ROOT / "configs/selected_model.json"
)

FACE_MODEL_PATH = (
    PROJECT_ROOT
    / "checkpoints/face_detection_yunet_2023mar.onnx"
)


# ================= PREDICTOR CLASS =================

class DeepfakePredictor:

    def __init__(self, device="auto"):

        # Select device
        if device == "auto":

            self.device = torch.device(
                "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )

        else:

            self.device = torch.device(device)

        # Load selected model configuration
        with open(CONFIG_PATH) as file:

            self.config = json.load(file)

        self.thresholds = self.config["thresholds"]

        self.decision_rule = self.config["decision_rule"]

        architecture = self.config["architecture"]

        checkpoint_path = (
            PROJECT_ROOT
            / self.config["checkpoint"]
        )

        # Initialize selected architecture
        if architecture == "baseline":

            self.model = MultimodalDeepfakeDetector()

        elif architecture == "resnet18_frozen":

            self.model = TransferMultimodalDeepfakeDetector(
                pretrained=False
            )

        else:

            raise ValueError(
                f"Unsupported architecture: {architecture}"
            )

        # Load trained weights
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint["epoch"] != self.config["checkpoint_epoch"]:

            raise ValueError("Checkpoint epoch mismatch")

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model = self.model.to(self.device)

        self.model.eval()

        # Initialize face detector
        self.face_detector = create_face_detector(
            FACE_MODEL_PATH
        )

        # Protect shared detector and model during prediction
        self.lock = threading.Lock()

    # ================= PREPROCESS INPUT =================

    def preprocess(self, video_path):

        frames, face_mask = extract_visual_features(
            video_path,
            self.face_detector
        )

        mel, original_audio_samples = extract_audio_features(
            video_path
        )

        # Verify input dimensions
        if frames.shape != (16, 224, 224, 3):

            raise ValueError("Invalid visual input shape")

        if mel.shape != (64, 601):

            raise ValueError("Invalid audio input shape")

        # Visual normalization and tensor conversion
        video_tensor = torch.from_numpy(
            frames
        ).float() / 255.0

        video_tensor = video_tensor.permute(
            0, 3, 1, 2
        ).contiguous()

        # Add batch dimension
        video_tensor = video_tensor.unsqueeze(0)

        # Audio normalization
        audio_tensor = torch.from_numpy(
            mel
        ).float()

        audio_tensor = (
            audio_tensor.clamp(-80, 0) + 80
        ) / 80

        # Add channel and batch dimensions
        audio_tensor = audio_tensor.unsqueeze(0)
        audio_tensor = audio_tensor.unsqueeze(0)

        quality = {

            "sampled_frames": 16,

            "valid_faces": int(face_mask.sum()),

            "original_audio_samples": int(
                original_audio_samples
            ),

            "audio_duration_seconds": (
                original_audio_samples / 16000
            ),

            "maximum_analysis_duration_seconds": 6
        }

        return video_tensor, audio_tensor, quality

    # ================= MAKE PREDICTION =================

    def predict(self, video_path):

        video_path = Path(
            video_path
        ).expanduser().resolve()

        if not video_path.is_file():

            raise FileNotFoundError(
                "Input video does not exist"
            )

        if video_path.suffix.lower() != ".mp4":

            raise ValueError(
                "Currently only MP4 videos are supported"
            )

        with self.lock:

            video, audio, quality = self.preprocess(
                video_path
            )

            video = video.to(self.device)

            audio = audio.to(self.device)

            # Forward propagation without gradients
            with torch.inference_mode():

                outputs = self.model(
                    video,
                    audio
                )

                visual_score = torch.sigmoid(
                    outputs["visual_logits"]
                ).item()

                audio_score = torch.sigmoid(
                    outputs["audio_logits"]
                ).item()

                ann_score = torch.sigmoid(
                    outputs["overall_logits"]
                ).item()

        # Apply saved thresholds
        visual_fake = (
            visual_score >= self.thresholds["visual"]
        )

        audio_fake = (
            audio_score >= self.thresholds["audio"]
        )

        # Apply selected decision rule
        if self.decision_rule == "modality_or":

            overall_fake = visual_fake or audio_fake

            decision_margin = max(

                visual_score - self.thresholds["visual"],

                audio_score - self.thresholds["audio"]
            )

        elif self.decision_rule == "ann":

            overall_fake = (
                ann_score >= self.thresholds["overall"]
            )

            decision_margin = (
                ann_score - self.thresholds["overall"]
            )

        else:

            raise ValueError(
                "Unsupported decision rule"
            )

        # ================= RETURN STRUCTURED RESULT =================

        result = {

            "status": "success",

            "prediction": (
                "potential_manipulation"
                if overall_fake
                else "no_manipulation_flagged"
            ),

            "manipulation_detected": overall_fake,

            "visual": {

                "score": visual_score,

                "threshold": self.thresholds["visual"],

                "flagged": visual_fake
            },

            "audio": {

                "score": audio_score,

                "threshold": self.thresholds["audio"],

                "flagged": audio_fake
            },

            "overall": {

                "ann_score": ann_score,

                "decision_margin": decision_margin,

                "flagged": overall_fake,

                "decision_rule": self.decision_rule
            },

            "quality": quality,

            "model": self.config["architecture"],

            "disclaimer": (
                "Experimental detector. Scores are not "
                "calibrated probabilities. Results are "
                "not definitive evidence of authenticity."
            )
        }

        return result


# ================= COMMAND LINE INTERFACE =================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "video",
        help="Path to an MP4 video"
    )

    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu"],
        default="auto"
    )

    args = parser.parse_args()

    try:

        predictor = DeepfakePredictor(
            device=args.device
        )

        result = predictor.predict(
            args.video
        )

        print(
            json.dumps(
                result,
                indent=4
            )
        )

    except Exception as error:

        parser.exit(
            1,
            f"Analysis failed: {error}\n"
        )


if __name__ == "__main__":
    main()
