# ==============================================================================
# SVARA-VEDHA — Production Dockerfile for Render (Linux CPU, Python 3.12)
# Preserves all 4 AI/ML models, PostgreSQL, MongoDB Atlas, DHYAN, OAuth, SMTP,
# static assets, and persistent biometric vault support.
# ==============================================================================
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=10000 \
    DEBUG=False \
    MODEL_DIR=/var/data/models \
    VOICE_MODELS_DIR=/var/data/models/voice \
    INSIGHTFACE_ROOT=/var/data/models/.insightface \
    BIOMETRIC_DB_PATH=/var/data/biometrics_vault.db \
    HF_HOME=/var/data/.cache/huggingface \
    ENABLE_FACE_WARMUP=true \
    GUNICORN_WORKERS=1 \
    GUNICORN_THREADS=4 \
    GUNICORN_TIMEOUT=180

# System libraries required by PyAV, soundfile, pydub/audio, OpenCV, ONNX Runtime,
# and native C/C++ builds (insightface cython extensions if no wheel matches).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        ffmpeg \
        libsndfile1 \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch wheels first to avoid downloading multi-GB CUDA libraries.
# Versions match the verified local environment.
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip setuptools wheel \
    && pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.15.0 torchaudio==2.11.1 \
    && pip install -r /app/requirements.txt

# Copy application code (models/, .env, biometrics_vault.db are excluded via .dockerignore)
COPY . /app

# Prepare runtime directories (mounted over by Render Persistent Disk in production)
RUN mkdir -p /var/data/models/voice /var/data/models/.insightface /var/data/.cache/huggingface /app/staticfiles \
    && chmod +x /app/docker-entrypoint.sh

# Collect static assets at build time using a temporary placeholder secret
RUN SECRET_KEY=build-time-collectstatic-placeholder DEBUG=False \
    python manage.py collectstatic --noinput

# Run as a non-root user for production security
RUN groupadd --system appuser \
    && useradd --system --gid appuser --home-dir /app appuser \
    && chown -R appuser:appuser /app /var/data

USER appuser

EXPOSE 10000

ENTRYPOINT ["/app/docker-entrypoint.sh"]
