import os
import unittest
from pathlib import Path

import requests


BASE_URL = os.getenv(
    "TEST_API_URL",
    "http://127.0.0.1:8080"
).rstrip("/")

TIMEOUT = 180


class TestDeepfakeAPI(unittest.TestCase):

    # ================= FRONTEND TEST =================

    def test_frontend_available(self):

        response = requests.get(
            BASE_URL,
            timeout=10
        )

        self.assertEqual(response.status_code, 200)

        self.assertIn(
            "text/html",
            response.headers.get("Content-Type", "")
        )


    # ================= HEALTH CHECK =================

    def test_health_endpoint(self):

        response = requests.get(
            f"{BASE_URL}/health",
            timeout=10
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["status"], "healthy")

        self.assertTrue(data["model_loaded"])


    # ================= MISSING FILE =================

    def test_missing_file(self):

        response = requests.post(
            f"{BASE_URL}/api/predict",
            timeout=10
        )

        self.assertEqual(response.status_code, 422)


    # ================= INVALID FILE TYPE =================

    def test_invalid_file_type(self):

        files = {
            "file": (
                "sample.txt",
                b"This is not a video.",
                "text/plain"
            )
        }

        response = requests.post(
            f"{BASE_URL}/api/predict",
            files=files,
            timeout=10
        )

        self.assertEqual(response.status_code, 400)


    # ================= EMPTY VIDEO =================

    def test_empty_video(self):

        files = {
            "file": (
                "empty.mp4",
                b"",
                "video/mp4"
            )
        }

        response = requests.post(
            f"{BASE_URL}/api/predict",
            files=files,
            timeout=10
        )

        self.assertEqual(response.status_code, 400)


    # ================= CORRUPTED VIDEO =================

    def test_corrupted_video(self):

        files = {
            "file": (
                "corrupted.mp4",
                b"Invalid video content",
                "video/mp4"
            )
        }

        response = requests.post(
            f"{BASE_URL}/api/predict",
            files=files,
            timeout=30
        )

        self.assertEqual(response.status_code, 422)


    # ================= VALID VIDEO INFERENCE =================

    def test_valid_video_prediction(self):

        video_path = os.getenv("TEST_VIDEO_PATH")

        if not video_path:

            self.skipTest(
                "TEST_VIDEO_PATH is not configured."
            )

        path = Path(video_path)

        self.assertTrue(
            path.is_file(),
            "Test video does not exist."
        )

        with path.open("rb") as video:

            files = {
                "file": (
                    path.name,
                    video,
                    "video/mp4"
                )
            }

            response = requests.post(
                f"{BASE_URL}/api/predict",
                files=files,
                timeout=TIMEOUT
            )

        self.assertEqual(
            response.status_code,
            200,
            response.text
        )

        data = response.json()

        self.assertEqual(data["status"], "success")

        self.assertIn("visual", data)
        self.assertIn("audio", data)
        self.assertIn("overall", data)
        self.assertIn("quality", data)
        self.assertIn("disclaimer", data)

        # Validate modality scores and thresholds

        for modality in ["visual", "audio"]:

            score = data[modality]["score"]
            threshold = data[modality]["threshold"]

            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

            self.assertEqual(
                data[modality]["flagged"],
                score >= threshold
            )

        # Validate our selected OR decision rule

        expected_prediction = (
            data["visual"]["flagged"]
            or data["audio"]["flagged"]
        )

        self.assertEqual(
            data["manipulation_detected"],
            expected_prediction
        )

        self.assertEqual(
            data["overall"]["flagged"],
            expected_prediction
        )

        self.assertEqual(
            data["overall"]["decision_rule"],
            "modality_or"
        )

        # Validate preprocessing quality

        quality = data["quality"]

        self.assertEqual(
            quality["sampled_frames"],
            16
        )

        self.assertGreaterEqual(
            quality["valid_faces"],
            12
        )

        self.assertLessEqual(
            quality["valid_faces"],
            16
        )

        self.assertGreater(
            quality["original_audio_samples"],
            0
        )

        self.assertEqual(
            quality["maximum_analysis_duration_seconds"],
            6
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)