# ================= BASE IMAGE =================

FROM python:3.12-slim-bookworm


# ================= ENVIRONMENT =================

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

WORKDIR /app


# ================= SYSTEM DEPENDENCIES =================

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    libgomp1 && \
    rm -rf /var/lib/apt/lists/*


# ================= PYTORCH CPU =================

RUN python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.16.0 \
    torchvision==0.29.2


# ================= PYTHON DEPENDENCIES =================

COPY requirements-inference.txt .

RUN python -m pip install -r requirements-inference.txt && \
    python -m pip check


# ================= APPLICATION FILES =================

COPY src/ ./src/
COPY backend/ ./backend/
COPY configs/ ./configs/


# ================= SERVER =================

EXPOSE 8000

CMD ["python", "-m", "uvicorn", \
     "backend.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000"]