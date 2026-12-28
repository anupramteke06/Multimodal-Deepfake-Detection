# Multimodal Deepfake Detection

A deep learning project for detecting manipulated audio
and visual content using multimodal neural networks.

## Objective

Develop a system that detects facial manipulation,
synthetic speech, and combined audio-visual deepfakes.

## Proposed Architecture

- Visual model: CNN + LSTM
- Audio model: CNN + GRU
- Multimodal fusion: ANN
- Backend: FastAPI
- Frontend: React

## Dataset

MAVOS-DD (Multilingual Audio-Video Open-Set Deepfake
Detection Benchmark).

- Total dataset records: 87,038
- English videos: 18,876
- Selected pilot samples: 100
- Estimated pilot download size: 202.81 MiB
- Dataset license: CC BY-NC-SA 4.0

Dataset:
https://huggingface.co/datasets/unibuc-cs/MAVOS-DD

The dataset is used for non-commercial educational
purposes. Raw videos are not distributed in this repository.

## Project Status

- [x] Project initialization
- [x] Python environment setup
- [x] Dataset access and metadata acquisition
- [x] Exploratory data analysis
- [x] Pilot dataset selection
- [ ] Video downloading
- [ ] Audio and video preprocessing
- [ ] Model development and training
- [ ] Model evaluation
- [ ] Backend development
- [ ] Frontend development
- [ ] Deployment

## Author

Anup Ramteke