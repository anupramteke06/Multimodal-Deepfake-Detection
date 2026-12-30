import platform
import torch
import asyncio
import logging
import subprocess
import tempfile

from contextlib import asynccontextmanager
from pathlib import Path

import cv2

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from src.inference.predict import DeepfakePredictor


# ================= CONFIGURATION =================

MAX_FILE_SIZE = 100 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024

logger = logging.getLogger(__name__)


# ================= MODEL INITIALIZATION =================

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Workaround for PyTorch CPU LSTM compatibility
    # on Linux ARM64 environments

    if (
        platform.system() == "Linux"
        and platform.machine().lower() in (
            "aarch64",
            "arm64"
        )
        and not torch.cuda.is_available()
    ):

        torch.backends.mkldnn.enabled = False

        print(
            "MKLDNN disabled for ARM64 CPU compatibility."
        )

    print("Loading deepfake detection model...")

    app.state.predictor = await run_in_threadpool(
        DeepfakePredictor
    )

    app.state.inference_slot = asyncio.Semaphore(1)

    print("Model loaded successfully.")

    yield

    del app.state.predictor


# ================= FASTAPI APPLICATION =================

app = FastAPI(
    title="Multimodal Deepfake Detection",
    description="Audio-visual deepfake detection API",
    version="1.0.0",
    lifespan=lifespan
)


# ================= CORS CONFIGURATION =================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"]
)


# ================= HOME ENDPOINT =================

@app.get("/")
def home():

    return {
        "project": "Multimodal Deepfake Detection",
        "version": "1.0.0",
        "status": "running"
    }


# ================= HEALTH ENDPOINT =================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": hasattr(app.state, "predictor")
    }


# ================= PREDICTION ENDPOINT =================

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):

    try:

        filename = file.filename or ""

        # Validate file extension
        if Path(filename).suffix.lower() != ".mp4":

            raise HTTPException(
                status_code=400,
                detail="Only MP4 videos are supported."
            )

        # Create temporary storage
        with tempfile.TemporaryDirectory() as temp_dir:

            video_path = Path(temp_dir) / "upload.mp4"

            total_size = 0

            # Save uploaded video in chunks
            with open(video_path, "wb") as output:

                while chunk := await file.read(CHUNK_SIZE):

                    total_size += len(chunk)

                    if total_size > MAX_FILE_SIZE:

                        raise HTTPException(
                            status_code=413,
                            detail="Maximum file size is 100 MB."
                        )

                    output.write(chunk)

            if total_size == 0:

                raise HTTPException(
                    status_code=400,
                    detail="Uploaded video is empty."
                )

            # Run one inference at a time
            async with app.state.inference_slot:

                result = await run_in_threadpool(
                    app.state.predictor.predict,
                    video_path
                )

            return result

    except HTTPException:

        raise

    except (
        ValueError,
        cv2.error,
        subprocess.CalledProcessError
    ):

        raise HTTPException(
            status_code=422,
            detail=(
                "Unable to process the video. "
                "Ensure it contains a visible face and audible audio."
            )
        )

    except subprocess.TimeoutExpired:

        raise HTTPException(
            status_code=422,
            detail="Video processing timed out."
        )

    except RuntimeError as error:

        if "Cannot open video" in str(error):

            raise HTTPException(
                status_code=422,
                detail="Unable to open the uploaded video."
            )

        logger.exception("Inference failed")

        raise HTTPException(
            status_code=500,
            detail="An error occurred during model inference."
        )

    except Exception:

        logger.exception("Unexpected prediction error")

        raise HTTPException(
            status_code=500,
            detail="An unexpected server error occurred."
        )

    finally:

        await file.close()