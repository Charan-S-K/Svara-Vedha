#!/usr/bin/env sh
set -eu

PORT="${PORT:-10000}"
GUNICORN_WORKERS="${GUNICORN_WORKERS:-1}"
GUNICORN_THREADS="${GUNICORN_THREADS:-4}"
GUNICORN_TIMEOUT="${GUNICORN_TIMEOUT:-180}"
RUN_MIGRATIONS="${RUN_MIGRATIONS:-true}"
PROVISION_MODELS_ON_STARTUP="${PROVISION_MODELS_ON_STARTUP:-true}"

# Ensure configured model and biometric directories exist and are writable
mkdir -p "${MODEL_DIR:-/var/data/models}" \
         "${VOICE_MODELS_DIR:-/var/data/models/voice}" \
         "${INSIGHTFACE_ROOT:-/var/data/models/.insightface}" \
         "${HF_HOME:-/var/data/.cache/huggingface}" \
         "$(dirname "${BIOMETRIC_DB_PATH:-/var/data/biometrics_vault.db}")"

# Apply non-destructive Django database migrations when PostgreSQL is configured
if [ "${RUN_MIGRATIONS}" = "true" ] && { [ -n "${DATABASE_URL:-}" ] || [ -n "${DB_HOST:-}" ]; }; then
    echo "[entrypoint] Running Django migrations..."
    python manage.py migrate --noinput
fi

# Provision missing/invalid AI/ML models from the private Hugging Face repository
if [ "${PROVISION_MODELS_ON_STARTUP}" = "true" ] && [ -n "${HF_MODEL_REPO:-}" ]; then
    echo "[entrypoint] Checking and provisioning AI/ML models from HF_MODEL_REPO..."
    python manage.py download_models
else
    echo "[entrypoint] Skipping automatic HF model download (HF_MODEL_REPO unset or PROVISION_MODELS_ON_STARTUP=false)."
fi

# Launch Gunicorn (default 1 worker + 4 threads prevents duplicating ~3.1 GB ML models in RAM)
echo "[entrypoint] Starting Gunicorn on 0.0.0.0:${PORT} (workers=${GUNICORN_WORKERS}, threads=${GUNICORN_THREADS}, timeout=${GUNICORN_TIMEOUT}s)..."
exec gunicorn config.wsgi:application \
    --bind "0.0.0.0:${PORT}" \
    --workers "${GUNICORN_WORKERS}" \
    --threads "${GUNICORN_THREADS}" \
    --timeout "${GUNICORN_TIMEOUT}" \
    --graceful-timeout 30 \
    --access-logfile - \
    --error-logfile - \
    --log-level info
