# Multimodal Deepfake Detection

An end-to-end deep learning application for detecting potential visual and
audio manipulation in videos using CNNs, LSTMs, transfer learning and
multimodal classification.

The system analyzes facial imagery and audio independently before
combining their predictions. It provides a React-based web interface,
a FastAPI inference backend and a Docker Compose environment.

## Key Features

- Independent visual and audio deepfake detection
- ResNet18-based visual feature extraction
- LSTM-based temporal feature learning
- CNN-based audio spectrogram classification
- Multi-task training with ANN feature fusion
- Source-disjoint dataset splitting
- Weighted binary cross-entropy for class imbalance
- Validation-based threshold optimization
- Interactive video upload and prediction interface
- REST API for model inference
- Dockerized frontend and backend
- Automated API smoke tests

## System Architecture

```mermaid
flowchart TD
    A[Input MP4 Video] --> B[Preprocessing]
    B --> C[Visual Processing]
    B --> D[Audio Processing]

    C --> E[OpenCV and YuNet Face Detection]
    E --> F[16 Facial Frames]
    F --> G[Pretrained ResNet18]
    G --> H[LSTM]
    H --> I[128D Visual Features]

    D --> J[FFmpeg Audio Extraction]
    J --> K[Mel Spectrogram]
    K --> L[Audio CNN]
    L --> M[128D Audio Features]

    I --> N[Visual Classification]
    M --> O[Audio Classification]

    I --> P[256D Feature Fusion]
    M --> P
    P --> Q[ANN Overall Classifier]

    N --> R[Validated Modality OR Rule]
    O --> R
    R --> S[Final Prediction]
```

The ANN fusion classifier is trained jointly with the modality-specific
classification heads. The deployed model uses the modality OR decision
rule because it achieved better validation performance.

## Technology Stack

| Category | Technologies |
|----------|-------------|
| Programming Languages | Python, JavaScript |
| Deep Learning | PyTorch, Torchvision |
| Models | CNN, LSTM, ANN, ResNet18 |
| Computer Vision | OpenCV, YuNet |
| Audio Processing | FFmpeg, Librosa |
| Data Processing | NumPy, Pandas |
| Model Evaluation | Scikit-learn, Matplotlib |
| Backend | FastAPI, Uvicorn |
| Frontend | React, Vite, CSS |
| Containerization | Docker, Docker Compose, Nginx |
| Testing | Unittest, Requests |
| Version Control | Git, GitHub |

## Dataset

The project uses MAVOS-DD, a multilingual audio-video deepfake
detection benchmark.

Dataset:
https://huggingface.co/datasets/unibuc-cs/MAVOS-DD

The original dataset contains 87,038 records. An English-language
subset was selected to accommodate available computational resources.

### Dataset Preparation

| Stage | Videos |
|-------|-------:|
| Downloaded videos | 2,000 |
| Successfully preprocessed | 1,925 |
| Preprocessing failures | 75 |
| Excluded due to unidentified source IDs | 174 |
| Final experimental dataset | 1,751 |

### Final Source-Disjoint Splits

| Split | Videos | Recognized source groups |
|-------|-------:|-------------------------:|
| Training | 1,226 | 163 |
| Validation | 255 | 64 |
| Testing | 270 | 64 |
| Total | 1,751 | 291 |

Source grouping was used to prevent videos originating from the same
recognized source from appearing across training, validation and test
splits.

This custom split is not the official MAVOS-DD benchmark split.

### Training Distribution

| Modality | Real | Fake |
|----------|-----:|-----:|
| Visual | 780 | 446 |
| Audio | 1,108 | 118 |
| Overall | 662 | 564 |

Class imbalance was handled using positive class weights in binary
cross-entropy loss.

## Data Preprocessing

### Visual Pipeline

1. Analyze up to the first six seconds of the video.
2. Uniformly sample 16 frames.
3. Detect faces using the YuNet face detector.
4. Crop the largest detected face with padding.
5. Resize the facial images to 224 x 224 pixels.
6. Convert images from BGR to RGB.
7. Require at least 12 successful face detections.
8. Replace missing frames using the nearest valid frame.
9. Normalize pixel values for model inference.

Visual input tensor:

```text
[Batch, 16, 3, 224, 224]
```

### Audio Pipeline

1. Extract the audio stream using FFmpeg.
2. Convert it to mono audio.
3. Resample the waveform to 16,000 Hz.
4. Pad or truncate to six seconds.
5. Generate a 64-band Mel spectrogram.
6. Convert spectrogram power to a logarithmic decibel scale.
7. Normalize the spectrogram.

Audio input tensor:

```text
[Batch, 1, 64, 601]
```

## Model Architecture

### Visual Branch

The visual branch uses a pretrained ResNet18 backbone to extract
spatial features independently from each sampled facial frame.

A trainable projection layer generates a 128-dimensional embedding
for each frame.

The sequence of embeddings is processed by an LSTM to learn temporal
patterns across the video.

### Audio Branch

The audio branch processes Mel spectrograms through a custom CNN
and generates a 128-dimensional audio feature representation.

### Feature Fusion

Visual and audio features are concatenated into a 256-dimensional
feature vector.

An ANN processes the fused representation to generate a separate
overall manipulation score during multi-task training.

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 4 |
| Loss | Weighted binary cross-entropy |
| Learning rate scheduling | ReduceLROnPlateau |
| Regularization | Dropout and weight decay |
| Training device | Apple Silicon MPS |
| Total selected model parameters | 11,644,579 |
| Trainable parameters | 468,067 |
| Frozen parameters | 11,176,512 |

## Model Comparison

Two architectures were evaluated using the validation dataset.

| Architecture | Decision Rule | Balanced Accuracy | F1 Score |
|--------------|---------------|------------------:|---------:|
| Custom CNN + LSTM | ANN Fusion | 62.34% | 0.5592 |
| Custom CNN + LSTM | Modality OR | 66.09% | 0.6667 |
| Frozen ResNet18 + LSTM | ANN Fusion | 73.74% | 0.7100 |
| Frozen ResNet18 + LSTM | Modality OR | **75.78%** | **0.7451** |

The selected architecture uses frozen ResNet18 visual feature
extraction and the modality OR rule.

## Final Test Results

Evaluation was performed on 270 held-out, source-disjoint videos.
Model selection and classification thresholds were determined using
validation data before test evaluation.

| Metric | Visual | Audio | Overall |
|--------|-------:|------:|--------:|
| Accuracy | 77.78% | 92.59% | 76.67% |
| Balanced Accuracy | 76.85% | 94.12% | 76.98% |
| Precision | 67.92% | 55.81% | 71.74% |
| Recall | 73.47% | 96.00% | 80.49% |
| F1 Score | 0.7059 | 0.7059 | 0.7586 |
| ROC-AUC | 0.8468 | 0.9869 | 0.8351 |

### Overall Confusion Matrix

| Actual / Predicted | No Manipulation | Manipulation |
|--------------------|----------------:|-------------:|
| Real | 108 | 39 |
| Fake | 24 | 99 |

### Category-Wise Detection

| Category | Correct Predictions | Accuracy |
|----------|--------------------:|---------:|
| Real video, real audio | 108/147 | 73.47% |
| Real video, fake audio | 24/25 | 96.00% |
| Fake video, real audio | 75/98 | 76.53% |

The category containing both fake video and fake audio was excluded
from the final experiment because reliable source IDs could not be
established for the selected samples.

These results describe performance on the selected experimental
dataset and should not be interpreted as universal real-world
deepfake detection accuracy.

## Final Decision Logic

The deployed detector compares each modality score with its
validation-selected threshold.

| Modality | Threshold |
|----------|----------:|
| Visual | 0.3206556 |
| Audio | 0.1233724 |

Potential manipulation is flagged when either modality exceeds
or equals its threshold.

```text
visual_flag = visual_score >= visual_threshold
audio_flag = audio_score >= audio_threshold

overall_flag = visual_flag OR audio_flag
```

The model scores are not calibrated probabilities.

## Web Application Architecture

```mermaid
flowchart TD
    A[User Browser] --> B[React Frontend]
    B --> C[Nginx Reverse Proxy]
    C --> D[FastAPI Backend]
    D --> E[Video Preprocessing]
    E --> F[PyTorch Inference]
    F --> G[Modality Predictions]
    G --> H[JSON Response]
    H --> C
    C --> B
```

The production frontend is served by Nginx. Docker Compose connects
the frontend and backend services through an internal Docker network.

## Application Features

- MP4 video upload
- Drag-and-drop file selection
- Local video preview
- Visual manipulation score
- Audio manipulation score
- Overall prediction
- Classification thresholds
- Face extraction quality
- Audio analysis duration
- Backend health indicator
- Error handling
- Responsive interface

## Project Structure

```text
Multimodal-Deepfake-Detection/
|
|-- backend/
|   |-- main.py
|   |-- Dockerfile
|
|-- frontend/
|   |-- src/
|   |-- package.json
|   |-- Dockerfile
|   |-- nginx.conf
|
|-- src/
|   |-- preprocessing/
|   |-- models/
|   |-- training/
|   |-- evaluation/
|   |-- inference/
|
|-- configs/
|-- reports/
|-- tests/
|-- checkpoints/              # Local, excluded from Git
|-- data/                     # Local, excluded from Git
|-- requirements.txt
|-- requirements-inference.txt
|-- docker-compose.yml
|-- .dockerignore
|-- .gitignore
|-- README.md
```

## Installation

### Prerequisites

- Git
- Docker and Docker Compose
- Required trained model files

For native execution:

- Python 3.12
- Node.js and npm
- FFmpeg

### Clone the Repository

```bash
git clone https://github.com/anupramteke06/Multimodal-Deepfake-Detection.git

cd Multimodal-Deepfake-Detection
```

### Model Checkpoints

The required model files are not bundled in this repository.

Place authorized copies of the following files inside the
`checkpoints/` directory:

```text
checkpoints/
|-- transfer_best_model.pth
|-- face_detection_yunet_2023mar.onnx
```

The trained classification checkpoint can be produced through the
project's training pipeline after obtaining authorized dataset access
and preparing the required processed dataset and split metadata.

The original dataset and trained weights are not redistributed
by this repository.

## Running with Docker

Build and start the application:

```bash
docker compose up -d --build
```

Open the website:

```text
http://127.0.0.1:8080
```

Check service status:

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs -f
```

Stop the application:

```bash
docker compose down
```

Docker uses CPU inference. The model checkpoint directory is mounted
read-only into the backend container.

An ARM64 CPU compatibility workaround is included for PyTorch
LSTM inference in the tested Docker environment.

## Native Development

Create a Python virtual environment:

```bash
python3.12 -m venv .venv

source .venv/bin/activate
```

Install Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Ensure FFmpeg is installed and available on PATH.

The recorded development requirements were generated on macOS.
Other platforms may require platform-specific dependency adjustments.

Start FastAPI:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In a separate terminal:

```bash
cd frontend

npm ci

npm run dev -- --host 127.0.0.1
```

Frontend:

```text
http://127.0.0.1:5173
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## Command-Line Inference

```bash
python -m src.inference.predict "/actual/path/to/video.mp4"
```

Replace the example path with the actual location of an MP4 video.

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | Backend service information |
| GET | /health | Model readiness check |
| POST | /api/predict | Upload and analyze an MP4 video |

### Prediction Request

Using the Docker Compose deployment:

```bash
curl -X POST \
  "http://127.0.0.1:8080/api/predict" \
  -F "file=@/actual/path/to/video.mp4"
```

The prediction response includes:

- Overall manipulation flag
- Visual score and threshold
- Audio score and threshold
- ANN score
- Decision rule
- Valid face detection count
- Processed audio duration
- Model information
- Experimental-use disclaimer

## Automated Testing

Run the API smoke tests while the Docker application is running:

```bash
TEST_VIDEO_PATH="/actual/path/to/video.mp4" \
python -m unittest discover -s tests -p "test_api.py" -v
```

Verified test scenarios:

| Test | Status |
|------|--------|
| Frontend accessibility | Passed |
| Backend health | Passed |
| Missing file handling | Passed |
| Invalid file type handling | Passed |
| Empty video handling | Passed |
| Corrupted video handling | Passed |
| Valid video inference | Passed |

All seven tests completed successfully in the tested environment.

These tests verify application functionality, not model accuracy
or comprehensive production security.

## Limitations

- The detector analyzes only the first six seconds of a video.
- Visual analysis uses 16 sampled facial frames.
- Reliable face detection and an audible audio stream are required.
- Missing facial frames may be replaced with nearby valid frames.
- Training was limited to a subset of English-language videos.
- The final test set excludes jointly manipulated video and audio.
- Source grouping does not guarantee identity-level separation.
- Generalization to unseen deepfake generators and recording
  conditions remains limited.
- False positives and false negatives are possible.
- Genuine real-world videos have been incorrectly flagged during
  preliminary testing.
- Audio-visual lip synchronization is not explicitly modeled.
- Model scores are not calibrated probabilities.
- The local deployment is not hardened for unrestricted public use.

The system is intended as an experimental educational project,
not a definitive forensic verification tool.

## Future Improvements

- Expand and diversify the training dataset.
- Improve real-world generalization.
- Fine-tune additional ResNet18 layers.
- Evaluate audio-visual synchronization.
- Improve classification threshold calibration.
- Include verified jointly manipulated video and audio examples.
- Evaluate unseen generative methods.
- Add explainable AI visualizations.
- Strengthen automated testing and deployment security.
- Investigate authorized public deployment options.

## Dataset Attribution

MAVOS-DD: Multilingual Audio-Video Open-Set Deepfake Detection
Benchmark.

Dataset source:
https://huggingface.co/datasets/unibuc-cs/MAVOS-DD

The dataset is provided under its stated CC BY-NC-SA 4.0 license
and access conditions. Dataset and model distribution permissions
must be reviewed before redistribution or public deployment.

## Author

Anup Ramteke

Final-year B.Tech student  
MIT Academy of Engineering, Pune

GitHub: https://github.com/anupramteke06