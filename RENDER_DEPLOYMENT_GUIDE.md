# SVARA-VEDHA — Complete Render Deployment Guide

This guide walks you step by step through deploying the complete **Svara-Vedha** Django application to **Render** using **Docker** and a **private Hugging Face model repository**, preserving all existing features, UI, AI/ML models, weights, authentication flows, databases, and biometric storage.

Baseline repository: `https://github.com/Charan-S-K/Svara-Vedha.git`, branch **`main`** (built directly on commit `e31e7ec`).

---

## Section A — Architecture Overview

```text
GitHub Repository (Charan-S-K/Svara-Vedha, branch: main)
        │
        ▼
Render Docker Web Service (svara-vedha)
        ├── Gunicorn (1 worker, 4 threads, timeout 180s, bound to 0.0.0.0:$PORT)
        ├── WhiteNoise (serves collected Django & frontend static assets)
        ├── Django Application (all existing routes, templates, APIs unchanged)
        │     ├── Auth: Email/Password, OTP (Gmail SMTP), Google OAuth (allauth)
        │     ├── Face Auth & Attendance (InsightFace ArcFace + Geofence)
        │     ├── Voice Analysis (Stress, Strain/Auralis, 7-Class Emotion)
        │     ├── Dashboard, Profile, Timetable, SVARA Coach
        │     └── Mentor / Mentee Management + QR Code Generation
        ├── AI/ML Models (loaded on CPU, exact original weights & math)
        ├── External PostgreSQL (Render Postgres via DATABASE_URL)
        ├── Primary MongoDB Atlas (MONGODB_URI: biometrics, attendance, users, timetable)
        ├── DHYAN MongoDB / Endpoint (DHYAN: mentor.mentees)
        └── Render Persistent Disk (/var/data, 5 GB)
              ├── /var/data/models/voice/{stress,wav2vec2-base,emotion}/
              ├── /var/data/models/.insightface/models/buffalo_l/
              ├── /var/data/.cache/huggingface/
              └── /var/data/biometrics_vault.db (encrypted SQLite biometric vault)
```

- **Why Docker?** The application requires Linux native libraries (`ffmpeg`, `libsndfile1`, `libgl1`, `libglib2.0-0`, `libgomp1`, C/C++ build tools for InsightFace) and CPU-only PyTorch wheels (avoiding multi-GB CUDA downloads).
- **How Gunicorn runs Django:** `docker-entrypoint.sh` starts `gunicorn config.wsgi:application` with `--workers 1 --threads 4 --timeout 180` so the ~3.13 GB ML stack is never duplicated across multiple worker processes.
- **How static files are served:** `collectstatic --noinput` runs at Docker build time into `/app/staticfiles`; WhiteNoise serves them directly in production (`DEBUG=False`).
- **How models are provisioned:** `manage.py download_models` downloads missing/invalid files atomically from your **private** Hugging Face model repository onto `/var/data/models`, verifies exact byte sizes and SHA-256 checksums, and caches `.verified.json` sidecar markers so restarts/redeployments skip redundant downloads.
- **How requests reach the app:** Render terminates HTTPS at its reverse proxy and forwards requests to `0.0.0.0:$PORT` with `X-Forwarded-Proto: https`. Django trusts that header when `DEBUG=False`, enabling secure cookies, HTTPS OAuth callbacks, and browser camera/mic permissions.

---

## Section B — Final Project Requirements

- **Python version:** `3.12.10` (`.python-version` and `python:3.12-slim` in `Dockerfile`).
- **Python dependencies:** Complete pinned manifest in `requirements.txt` (original `requirement.txt` is preserved untouched).
  - Key runtime packages: `Django==6.1.1`, `gunicorn>=23.0.0`, `whitenoise>=6.8.0`, `django-allauth==65.19.7`, `psycopg==3.3.6`, `psycopg-binary==3.3.6`, `pymongo==4.20.0`, `dnspython==2.9.2`, `cryptography==50.0.2`, `segno==1.6.6`, `torch==2.15.0` (CPU wheel), `torchaudio==2.11.1` (CPU wheel), `transformers==5.23.0`, `huggingface_hub==2.4.0`, `auralis-vfs==1.1.0`, `speechbrain==1.1.2`, `insightface==2.1`, `onnxruntime==1.31.1`, `opencv-python-headless==5.0.0.93`, `soundfile==0.14.0`, `av==19.0.2`, `librosa==1.0.1`, `pydub==0.25.1`.
- **Linux system packages (installed in `Dockerfile`):**
  - `ffmpeg` — required by `pydub` / audio codec fallback for WebM, MP3, M4A, AAC.
  - `libsndfile1` — required by `soundfile` for WAV/FLAC/OGG decoding.
  - `libgl1`, `libglib2.0-0` — required by OpenCV (`cv2`).
  - `libgomp1` — OpenMP runtime required by PyTorch / ONNX Runtime / scikit-learn / numba.
  - `build-essential`, `gcc`, `g++` — required if `insightface` compiles Cython extensions on Linux.
  - `ca-certificates`, `curl` — TLS roots and diagnostics.
- **Model files size:** **`~2.23 GB`** total across 9 downloaded files (+ `8.8 MB` bundled inside `auralis-vfs`).
- **RAM requirement (measured locally, CPU):** **`3,128.5 MB` (3.13 GB)** combined peak RSS with all 4 models loaded.
- **CPU / Instance:** Minimum **Render Pro (`4 GB RAM / 2 CPU`)**.
- **Persistent disk:** **5 GB** mounted at `/var/data`.
- **Databases:** PostgreSQL (`DATABASE_URL`), Primary MongoDB Atlas (`MONGODB_URI`), DHYAN (`DHYAN`).
- **Auth & Email:** Gmail SMTP (App Password; requires **paid** Render instance for outbound port 587/465) and Google OAuth 2.0.

---

## Section C — GitHub Preparation

1. **Repository:** `https://github.com/Charan-S-K/Svara-Vedha.git`
2. **Branch:** `main`
3. **Verify pushed code:** Open the repository on GitHub and confirm `Dockerfile`, `docker-entrypoint.sh`, `render.yaml`, `requirements.txt`, `.dockerignore`, `.python-version`, `.env.example`, `RENDER_DEPLOYMENT_GUIDE.md`, `accounts/services/model_provisioning.py`, and `accounts/management/commands/download_models.py` are present on `main`.
4. **Why model files are NOT in Git:** `models/voice/emotion/pytorch_model.bin` alone is **1.27 GB**, exceeding GitHub's 100 MB per-file limit, and total model assets are **~2.23 GB**.
5. **Why secrets & biometrics are NOT in Git:** `.gitignore` excludes `.env`, `models/` (including `models/biometrics_vault.db`), `db.sqlite3`, `.venv`, and `staticfiles/`. `.dockerignore` also excludes them from the Docker image.
6. **Future updates:** Always edit locally, test, `git status` / `git diff` to verify no secrets or model files are staged, then `git commit` and `git push origin main`.

---

## Section D — Private Hugging Face Model Repository

### Model Files & Licensing

| Model file | Local path on your Mac | HF destination (`repo_path`) | Size (bytes) | SHA-256 | License / Restriction |
|---|---|---|---|---|---|
| Stress checkpoint | `models/voice/stress/model.pt` | `voice/stress/model.pt` | `392,808,011` | `2ec29939d0bbe5536f325edc4ffa4bfd516f81329aa922584930e91b1a21e844` | Project custom checkpoint — keep **private** |
| Wav2Vec2-base config | `~/.cache/huggingface/hub/models--facebook--wav2vec2-base/snapshots/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8/config.json` | `voice/wav2vec2-base/config.json` | `1,842` | `4937977e24d12d1bba70cdce8709c3c04807a8e4ae8ddac4229c48c436ae99ae` | Apache-2.0 (`facebook/wav2vec2-base`) |
| Wav2Vec2-base preprocessor | `~/.cache/huggingface/hub/models--facebook--wav2vec2-base/snapshots/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8/preprocessor_config.json` | `voice/wav2vec2-base/preprocessor_config.json` | `159` | `b225d617c025463b9e157e06afea8b90dc7078fc70b013c533328423e0486b4a` | Apache-2.0 |
| Wav2Vec2-base weights | `~/.cache/huggingface/hub/models--facebook--wav2vec2-base/snapshots/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8/pytorch_model.bin` | `voice/wav2vec2-base/pytorch_model.bin` | `380,267,417` | `3249fe98bfc62fcbc26067f724716a6ec49d12c4728a2af1df659013905dff21` | Apache-2.0 |
| Strain (Auralis VFS) | *(bundled in `auralis-vfs==1.1.0` wheel)* | Installed automatically via `pip` | `8.8 MB` + `60 KB` | Managed by PyPI wheel | MIT |
| Emotion config | `models/voice/emotion/config.json` | `voice/emotion/config.json` | `2,733` | `35f2c2aff2c816bcecb85ad58d17f1f916e3b89c7db57f36d5efcd2f83a0892a` | Apache-2.0 (`r-f/wav2vec-english-speech-emotion-recognition`) |
| Emotion preprocessor | `models/voice/emotion/preprocessor_config.json` | `voice/emotion/preprocessor_config.json` | `262` | `2c594304e9d9832162bedd5345051df29e8daf458a845cbed58c6ede23ceeae3` | Apache-2.0 |
| Emotion weights | `models/voice/emotion/pytorch_model.bin` | `voice/emotion/pytorch_model.bin` | `1,266,126,445` | `f6470434ecf20ae93b22284ac83877984fb8765e332037c36a54df6607e3a206` | Apache-2.0 |
| InsightFace detector | `models/.insightface/models/buffalo_l/det_10g.onnx` | `.insightface/models/buffalo_l/det_10g.onnx` | `16,923,827` | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` | **Non-commercial research only** (InsightFace pretrained pack) — keep **private**, do not redistribute publicly or use commercially without InsightFace license |
| InsightFace ArcFace | `models/.insightface/models/buffalo_l/w600k_r50.onnx` | `.insightface/models/buffalo_l/w600k_r50.onnx` | `174,383,860` | `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43` | **Non-commercial research only** — keep **private** |

> **NEVER upload `models/biometrics_vault.db`, `.cache/`, or `.env` to Hugging Face!**
> `1k3d68.onnx`, `2d106det.onnx`, and `genderage.onnx` are unused (`allowed_modules=["detection", "recognition"]`) and do not need to be uploaded.
> *Alternative for InsightFace if you prefer not to mirror `buffalo_l`:* upload the two ONNX files directly to your Render persistent disk (`/var/data/models/.insightface/models/buffalo_l/`) over Render SSH/SCP.

### Step-by-step upload commands

1. Sign in at <https://huggingface.co> and go to **New Model** (<https://huggingface.co/new>).
   - Type: **Model**
   - Visibility: **Private**
   - Name: `svara-vedha-models`
2. Go to **Settings → Access Tokens** (<https://huggingface.co/settings/tokens>) and create:
   - A temporary **Write** token (for uploading from your Mac).
   - A fine-grained **Read-only** token scoped **only** to `svara-vedha-models` (for Render `HF_TOKEN`).
3. Verify checksums locally (optional):
   ```bash
   cd /Users/charantejsk/Desktop/Svara-Veda/Svara-Vedha
   .venv/bin/python manage.py download_models --verify-only --groups stress emotion insightface --verify-checksums
   ```
4. Sign in locally using your temporary Write token:
   ```bash
   .venv/bin/hf auth login
   ```
5. Upload the exact 9 files preserving the required paths:
   ```bash
   cd /Users/charantejsk/Desktop/Svara-Veda/Svara-Vedha
   .venv/bin/python -c "
   from pathlib import Path
   from huggingface_hub import HfApi
   api = HfApi()
   repo_id = '<YOUR_HF_USERNAME>/svara-vedha-models'
   w2v2 = Path.home() / '.cache/huggingface/hub/models--facebook--wav2vec2-base/snapshots/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8'
   uploads = [
       ('models/voice/stress/model.pt', 'voice/stress/model.pt'),
       (str((w2v2 / 'config.json').resolve()), 'voice/wav2vec2-base/config.json'),
       (str((w2v2 / 'preprocessor_config.json').resolve()), 'voice/wav2vec2-base/preprocessor_config.json'),
       (str((w2v2 / 'pytorch_model.bin').resolve()), 'voice/wav2vec2-base/pytorch_model.bin'),
       ('models/voice/emotion/config.json', 'voice/emotion/config.json'),
       ('models/voice/emotion/preprocessor_config.json', 'voice/emotion/preprocessor_config.json'),
       ('models/voice/emotion/pytorch_model.bin', 'voice/emotion/pytorch_model.bin'),
       ('models/.insightface/models/buffalo_l/det_10g.onnx', '.insightface/models/buffalo_l/det_10g.onnx'),
       ('models/.insightface/models/buffalo_l/w600k_r50.onnx', '.insightface/models/buffalo_l/w600k_r50.onnx'),
   ]
   for src, dst in uploads:
       print(f'Uploading {dst}...')
       api.upload_file(path_or_fileobj=src, path_in_repo=dst, repo_id=repo_id, repo_type='model')
   print('Upload complete!')
   "
   ```
6. Open your HF repo → **Files** → copy the **40-character commit SHA** → save it for Render `HF_MODEL_REVISION`.
7. Revoke or delete the temporary Write token once upload finishes. Keep only the Read-only token on Render.

---

## Section E — Render PostgreSQL Setup

1. Open **Render Dashboard** → **New +** → **PostgreSQL**.
2. **Name:** `svara-vedha-db`
3. **Region:** `Singapore` (same region as the Web Service for lowest latency).
4. **Plan:** `Basic` (`$6/mo`, 256 MB RAM, persistent with backups). *Note: Render Free PostgreSQL expires after 30 days and is deleted 14 days later.*
5. After creation, copy the **Internal Database URL** (`postgresql://...`).
6. In your Web Service → **Environment**, set `DATABASE_URL` to that URL.
7. `DB_SSLMODE`: Render **Internal** URLs may not require SSL (try removing or setting `prefer` if connection errors mention SSL); **External** URLs and Neon/Supabase require `require`.
8. **Migrations:** Run automatically by `docker-entrypoint.sh` (`python manage.py migrate --noinput`). Existing migrations: `accounts/migrations/0001_initial.py`, `0002_attendancerecord.py`.
9. **Migrating existing local PostgreSQL data (optional, manual only):**
   ```bash
   # Export from your existing local Postgres
   pg_dump -Fc -d "$LOCAL_DB_NAME" -f svara_backup.dump
   # Restore to Render Postgres using its EXTERNAL Database URL (never run on a populated DB you want to keep)
   pg_restore --no-owner --no-privileges -d "$RENDER_EXTERNAL_DATABASE_URL" svara_backup.dump
   ```

---

## Section F — MongoDB Atlas Setup (Primary)

1. Use your existing Atlas cluster containing:
   - `svaraabhava_biometrics` (`face_templates`, `attendance_records`)
   - `user` (`users`)
   - `time_table` (`table`)
2. **Database User:** Ensure a dedicated user has `readWrite` privileges on those databases (use a strong password).
3. **Network Access:** Render web services on standard/pro plans use **dynamic outbound IPs** (Dedicated/Static IPs cost extra on higher Render workspace tiers). In **Atlas → Network Access → Add IP Address**, adding `0.0.0.0/0` allows Render to connect.
   - **Security implication:** `0.0.0.0/0` opens network reachability globally, so enforce strong random database passwords, least-privilege roles, and TLS (already enabled via `certifi` in `mongo_connection.py`).
4. Set `MONGODB_URI` in Render Environment Variables (plus `MONGODB_DATABASE`, `MONGODB_COLLECTION`, `MONGODB_ATTENDANCE_COLLECTION`, `MONGODB_USER_DATABASE`, `MONGODB_USER_COLLECTION`, `TIME_DATABASE`, `TIME_COLLECTION`).
5. **Verify connection** in Render Shell:
   ```bash
   python -c "import os, django; os.environ.setdefault('DJANGO_SETTINGS_MODULE','config.settings'); django.setup(); from accounts.services.mongo_connection import ping_mongo; print('PRIMARY_MONGO_OK:', ping_mongo())"
   ```

---

## Section G — DHYAN Setup (Mentor / Mentee Feature)

1. Set `DHYAN` in Render Environment Variables to your existing connection string (`mongodb+srv://...` or HTTPS JSON endpoint URL — exact same format as your local `.env`).
2. Keep existing database/collection variables unchanged:
   - `MENTOR_DATABASE=mentor`
   - `MENTEES_COLLECTION=mentees`
   - `LEETCODE_STATS_COLLECTION=leetcode_stats`
   - `ATTENDANCE_SHORTAGE_THRESHOLD=75.0`
   - `LEETCODE_CACHE_TTL_HOURS=12`
3. If `DHYAN` is a MongoDB Atlas URI on a separate cluster, configure Network Access + TLS on that Atlas cluster too.
4. **Verify DHYAN** in Render Shell:
   ```bash
   python -c "import os, django; os.environ.setdefault('DJANGO_SETTINGS_MODULE','config.settings'); django.setup(); from accounts.services.mentee_service import fetch_external_mentees; print('DHYAN_RECORDS:', len(fetch_external_mentees()))"
   ```

---

## Section H — Render Web Service Setup

### Option 1 — Blueprint (`render.yaml`, recommended)
1. Push your code to GitHub (`main`).
2. Render Dashboard → **New +** → **Blueprint**.
3. Select repository `Charan-S-K/Svara-Vedha`, branch `main`.
4. Render reads `render.yaml` (`docker`, `pro`, `singapore`, 5 GB disk at `/var/data`, `/healthz/`).
5. Fill in every `sync: false` secret/URL environment variable prompted by Render.
6. Click **Apply** and monitor logs.

### Option 2 — Manual Web Service creation
1. Render Dashboard → **New +** → **Web Service**.
2. Connect GitHub → select `Charan-S-K/Svara-Vedha`, branch **`main`**.
3. **Runtime:** `Docker` | **Region:** `Singapore` | **Instance Type:** `Pro` (`4 GB RAM / 2 CPU`).
4. **Dockerfile Path:** `./Dockerfile` | **Docker Command:** *(leave blank)*.
5. **Health Check Path:** `/healthz/`
6. **Disk (Advanced → Add Disk):** Name `svara-vedha-data`, Mount Path `/var/data`, Size `5 GB`.
7. Add all environment variables from Section I.
8. Click **Create Web Service** and monitor:
   - **Build Logs:** system packages, CPU-only PyTorch, `requirements.txt`, `collectstatic --noinput` (138 files).
   - **Deploy/Startup Logs:** `migrate --noinput` → `download_models` (downloads + SHA-256 verifies 9 files) → `gunicorn` bound to `0.0.0.0:10000` (`workers=1, threads=4, timeout=180`).

---

## Section I — Environment Variables

| Variable | Purpose | Required | Example format | Where to obtain |
|---|---|---|---|---|
| `SECRET_KEY` | Django signing secret | **Yes** | `<50+-char-random>` | Auto-generated by Render Blueprint or `python -c "import secrets; print(secrets.token_urlsafe(50))"` |
| `DEBUG` | Production mode | **Yes** | `False` | Set manually |
| `ALLOWED_HOSTS` | Allowed host headers | **Yes** | `your-app.onrender.com` | Render service URL hostname (`RENDER_EXTERNAL_HOSTNAME` also auto-added) |
| `CSRF_TRUSTED_ORIGINS` | Allowed HTTPS origins | **Yes** | `https://your-app.onrender.com` | Render service HTTPS URL (`RENDER_EXTERNAL_HOSTNAME` also auto-added) |
| `DJANGO_LOG_LEVEL` | Log verbosity | Optional | `INFO` | Set manually |
| `DATABASE_URL` | PostgreSQL URL | **Yes** | `postgresql://<u>:<p>@<h>:5432/<db>` | Render Postgres → Internal Database URL |
| `DB_SSLMODE` | Postgres SSL mode | Optional | `prefer` (internal) / `require` (external) | DB provider |
| `DB_CONN_MAX_AGE` | Connection reuse (s) | Optional | `60` | Default `60` |
| `HF_MODEL_REPO` | Private HF model repo | **Yes** | `<user>/svara-vedha-models` | Hugging Face |
| `HF_MODEL_REVISION` | Pinned HF commit SHA | Recommended | `<40-char-sha>` | HF repo Files tab |
| `HF_TOKEN` | Read-only HF token | **Yes** | `hf_...` | HF Settings → Access Tokens |
| `PROVISION_MODELS_ON_STARTUP` | Run `download_models` at boot | Optional | `true` | Default `true` |
| `VERIFY_MODEL_CHECKSUMS` | Force SHA-256 re-hash every boot | Optional | `false` | Default `false` |
| `MODEL_DIR` | Root model dir | **Yes** | `/var/data/models` | Disk mount path |
| `VOICE_MODELS_DIR` | Voice models dir | **Yes** | `/var/data/models/voice` | Disk mount path |
| `INSIGHTFACE_ROOT` | InsightFace root dir | **Yes** | `/var/data/models/.insightface` | Disk mount path |
| `BIOMETRIC_DB_PATH` | Encrypted SQLite vault | **Yes** | `/var/data/biometrics_vault.db` | Disk mount path |
| `HF_HOME` | HF cache path | Optional | `/var/data/.cache/huggingface` | Disk mount path |
| `GUNICORN_WORKERS` | Gunicorn workers | Recommended | `1` | Keep `1` (avoids duplicating ML RAM) |
| `GUNICORN_THREADS` | Threads per worker | Recommended | `4` | Default `4` |
| `GUNICORN_TIMEOUT` | Worker timeout (s) | Recommended | `180` | Accommodates CPU voice inference |
| `RUN_MIGRATIONS` | Run `migrate` on startup | Optional | `true` | Default `true` |
| `ENABLE_FACE_WARMUP` | Warm InsightFace at boot | Optional | `true` | Default `true` |
| `MONGODB_URI` | Primary Atlas URI | **Yes** | `mongodb+srv://...` | MongoDB Atlas |
| `MONGODB_DATABASE` | Biometrics DB | Yes (defaulted) | `svaraabhava_biometrics` | Existing `.env` |
| `MONGODB_COLLECTION` | Face templates coll | Yes (defaulted) | `face_templates` | Existing `.env` |
| `MONGODB_ATTENDANCE_COLLECTION` | Attendance coll | Yes (defaulted) | `attendance_records` | Existing `.env` |
| `MONGODB_USER_DATABASE` | User sync DB | Yes (defaulted) | `user` | Existing `.env` |
| `MONGODB_USER_COLLECTION` | User sync coll | Yes (defaulted) | `users` | Existing `.env` |
| `TIME_DATABASE` | Timetable DB | **Yes** | `time_table` | Existing `.env` |
| `TIME_COLLECTION` | Timetable coll | **Yes** | `table` | Existing `.env` |
| `DHYAN` | Mentor/Mentee data source | **Yes** | `mongodb+srv://...` or `https://...` | Existing `.env` |
| `MENTOR_DATABASE` | Mentor DB | Optional | `mentor` | Default `mentor` |
| `MENTEES_COLLECTION` | Mentees coll | Optional | `mentees` | Default `mentees` |
| `LEETCODE_STATS_COLLECTION` | LeetCode cache coll | Optional | `leetcode_stats` | Default `leetcode_stats` |
| `ATTENDANCE_SHORTAGE_THRESHOLD` | Shortage % | Optional | `75.0` | Default `75.0` |
| `LEETCODE_CACHE_TTL_HOURS` | Cache TTL (h) | Optional | `12` | Default `12` |
| `MENTEE_REGISTRATION_URL` | Optional link | Optional | *(URL or blank)* | Existing config |
| `BIOMETRIC_ENCRYPTION_KEY` | Fernet 32-byte key | **Yes** | `<base64-fernet-key>` | Existing `.env` (keep identical to decrypt existing enrollments!) |
| `FACE_SIMILARITY_THRESHOLD` | ArcFace threshold | Optional | `0.50` | Existing `.env` |
| `FACE_DEV_MODE` | Hide vector debug in prod | Recommended | `false` | Set manually |
| `COLLEGE_GEOFENCE_LATITUDE` | Campus lat | Yes (defaulted) | `17.385044` | Existing `.env` |
| `COLLEGE_GEOFENCE_LONGITUDE` | Campus lng | Yes (defaulted) | `78.486671` | Existing `.env` |
| `COLLEGE_GEOFENCE_RADIUS_METERS` | Radius (m) | Yes (defaulted) | `500.0` | Existing `.env` |
| `MAX_ALLOWED_GPS_ACCURACY_METERS` | Max GPS accuracy (m) | Yes (defaulted) | `100.0` | Existing `.env` |
| `EMAIL_HOST` | SMTP server | Optional | `smtp.gmail.com` | Default `smtp.gmail.com` |
| `EMAIL_PORT` | SMTP port | Optional | `587` | Default `587` (`465` for SSL) |
| `EMAIL_USE_TLS` | Enable STARTTLS | Optional | `true` | Default `true` |
| `EMAIL_USE_SSL` | Enable implicit SSL | Optional | `false` | Default `false` |
| `EMAIL_TIMEOUT` | Socket timeout (s) | Optional | `15` | Default `15` |
| `EMAIL_HOST_USER` | Gmail sender | **Yes** | `you@gmail.com` | Gmail account |
| `EMAIL_HOST_PASSWORD` | Gmail App Password | **Yes** | `<16-char-app-password>` | Google Account → App Passwords |
| `GOOGLE_CLIENT_ID` | Google OAuth client ID | **Yes** | `<id>.apps.googleusercontent.com` | Google Cloud Console |
| `GOOGLE_CLIENT_SECRET` | Google OAuth secret | **Yes** | `<secret>` | Google Cloud Console |

*(Render sets `PORT` and `RENDER_EXTERNAL_HOSTNAME` automatically.)*

---

## Section J — Google OAuth Configuration

1. Open **Google Cloud Console** (<https://console.cloud.google.com>) → select your existing project.
2. **APIs & Services → Credentials** → click your existing OAuth 2.0 Web Client ID.
3. Add to **Authorized JavaScript origins**:
   - `https://<your-render-domain>.onrender.com`
4. Add to **Authorized redirect URIs** (exact `django-allauth` route mounted at `/accounts/`):
   - `https://<your-render-domain>.onrender.com/accounts/google/login/callback/`
5. Set `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` in Render. With `DEBUG=False`, Django automatically generates `https://` callback URLs (`ACCOUNT_DEFAULT_HTTP_PROTOCOL=https`).
6. Test by clicking **Sign in with Google** → verify redirect back to `/dashboard/`.

---

## Section K — Gmail SMTP Configuration

1. Enable **2-Step Verification** on the Gmail account for `EMAIL_HOST_USER`.
2. Create a **16-character App Password** under **Google Account → Security → App Passwords**. Never use your normal Gmail password.
3. Set `EMAIL_HOST=smtp.gmail.com`, `EMAIL_PORT=587`, `EMAIL_USE_TLS=true`, `EMAIL_USE_SSL=false`, `EMAIL_TIMEOUT=15`, `EMAIL_HOST_USER`, `EMAIL_HOST_PASSWORD`.
4. **Render Plan Requirement:** Render **blocks outbound SMTP ports 25, 465, and 587 on Free** web services. On **Pro** (paid), port 587 is permitted. If 587 is blocked by any firewall, switch to `EMAIL_PORT=465`, `EMAIL_USE_SSL=true`, `EMAIL_USE_TLS=false`.
5. `mail.py` logs send success/failure without ever printing OTP values or passwords.

---

## Section L — Persistent Storage & Biometric Data

- **Persistent disk:** 5 GB mounted at `/var/data`.
- **Separated layout:**
  - `/var/data/models/` — AI/ML weights (~2.23 GB) downloaded from private HF repo.
  - `/var/data/.cache/huggingface/` — HF cache directory.
  - `/var/data/biometrics_vault.db` — encrypted SQLite biometric vault (`BIOMETRIC_DB_PATH`).
- **Permissions:** `Dockerfile` runs as non-root `appuser` owning `/app` and `/var/data`.
- **Restarts & redeployments:** All files in `/var/data` survive restarts and redeployments as long as the disk remains attached. Do **not** scale horizontally past `1` instance while using SQLite on a disk.
- **Backup (Render Shell):**
  ```bash
  sqlite3 /var/data/biometrics_vault.db ".backup '/var/data/biometrics_vault_backup.db'"
  ```
- **Migrating existing 3 local enrollments (optional, manual):** Transfer `models/biometrics_vault.db` directly via Render SSH/SCP to `/var/data/biometrics_vault.db` **only after** setting the exact same `BIOMETRIC_ENCRYPTION_KEY`. Never upload it to GitHub or Hugging Face.

---

## Section M — Model Verification

In **Render Shell**:
```bash
# Verify all 9 files exist and match exact byte sizes + SHA-256 checksums
python manage.py download_models --verify-only --verify-checksums

# Smoke-test all 4 model services load cleanly
python -c "
import os, django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
django.setup()
from home.services.voice_models import VoiceStressService, VoiceStrainService, VoiceEmotionService
from accounts.services.face_recognition import FaceRecognitionService
print('Stress:', VoiceStressService.get_instance().model is not None)
print('Strain:', VoiceStrainService.get_instance()._initialized)
print('Emotion:', VoiceEmotionService.get_instance().model is not None)
print('Face:', FaceRecognitionService.get_instance().app is not None)
"
```

---

## Section N — Post-Deployment Testing Checklist

- [ ] Homepage opens cleanly (UI identical to local)
- [ ] Static assets (CSS, logos, `face-scanner-frame.png`, `resonance-field.jpg`) load (`200`)
- [ ] `GET /healthz/` returns `200 {"status": "ok"}`
- [ ] Email registration sends OTP and verifies account
- [ ] Login / Logout work
- [ ] Password reset OTP arrives and updates password
- [ ] Google OAuth logs in and redirects to `/dashboard/`
- [ ] Face enrollment works over HTTPS camera permission and persists
- [ ] Face login accepts enrolled face and rejects impostor
- [ ] Voice recording works via browser microphone
- [ ] Audio upload works (WAV/MP3/WebM/M4A)
- [ ] Stress, Strain, and 7-Class Emotion predictions return real values
- [ ] Results dashboard displays charts & animations cleanly
- [ ] Dashboard, Profile, and Timetable save/load via MongoDB
- [ ] Face attendance punch validates geofence & records attendance
- [ ] Mentor/Mentee page loads from DHYAN and QR code modal works
- [ ] Mobile responsive layout matches local
- [ ] Restart keeps `biometrics_vault.db` and skips HF re-download
- [ ] Redeploy keeps `biometrics_vault.db` and skips HF re-download

---

## Section O — Troubleshooting

| Issue | Likely Cause | Diagnosis / Fix |
|---|---|---|
| Docker build fails on `torch`/`torchaudio` | Missing Linux wheel on CPU index | Check exact wheel tag on `https://download.pytorch.org/whl/cpu`. |
| Docker build fails on `insightface` | Missing C++ compiler | Keep `build-essential`, `gcc`, `g++` in `Dockerfile`. |
| `AudioProcessingError` / WebM decode fails | Missing `ffmpeg` | Verify `which ffmpeg` in Render Shell. |
| `ModelProvisioningError: HF_MODEL_REPO is not configured` | Missing env var | Set `HF_MODEL_REPO` and `HF_TOKEN` in Render. |
| `401 Unauthorized` from Hugging Face | Invalid/expired/scoped token | Regenerate Read-only token scoped to your private HF repo. |
| `sha256 mismatch` | Wrong or modified file uploaded | Re-upload exact original file from Section D table. |
| Container exit `137` / OOM kill | Insufficient RAM or >1 worker | Confirm plan is **Pro (4 GB)** and `GUNICORN_WORKERS=1`. |
| Gunicorn `WORKER TIMEOUT` | Cold model load > timeout | Confirm `GUNICORN_TIMEOUT=180`. |
| Port binding failure | Wrong port binding | Keep `docker-entrypoint.sh` binding `0.0.0.0:${PORT:-10000}`. |
| Static files 404 | WhiteNoise missing or `DEBUG=True` | Confirm `DEBUG=False` and `collectstatic --noinput` ran in Docker build. |
| `403 CSRF verification failed` | Missing origin | Add `https://<your-domain>.onrender.com` to `CSRF_TRUSTED_ORIGINS`. |
| `DisallowedHost` | Host missing | Add `<your-domain>.onrender.com` to `ALLOWED_HOSTS`. |
| PostgreSQL SSL error | `sslmode` mismatch | Set `DB_SSLMODE=prefer` for Render internal URL or `require` for external. |
| MongoDB timeout / `TLSV1_ALERT_INTERNAL_ERROR` | Atlas IP access list | Allow Render outbound traffic (`0.0.0.0/0` with strong auth) on **both** primary & DHYAN clusters. |
| SQLite read-only / lost faces | Disk missing or wrong path | Confirm `/var/data` disk attached and `BIOMETRIC_DB_PATH=/var/data/biometrics_vault.db`. |
| `redirect_uri_mismatch` | OAuth callback mismatch | Add exact `https://<domain>/accounts/google/login/callback/` in Google Cloud Console. |
| SMTP timeout / OTP not received | Free plan blocks ports 25/465/587 or wrong App Password | Confirm paid plan, 2FA enabled, 16-char App Password, or try port `465` with `EMAIL_USE_SSL=true`. |
| Health check fails | Port mismatch or startup blocked | Verify `GET /healthz/` returns `200` and check startup logs for migration/HF errors. |

---

## Section P — Monthly Cost and Resource Summary

Based on measured local RAM (**3.13 GB** peak with all 4 models loaded) and current Render pricing:

| Component | Plan / Tier | Specs | Est. Monthly Cost |
|---|---|---|---|
| **Web Service (Docker)** | Render **Pro** | 4 GB RAM, 2 CPU, unblocked SMTP 587 | **~$85 / mo** |
| **Persistent Disk** | SSD (`5 GB` at `/var/data`) | Model cache + encrypted biometric vault | **~$1.25 / mo** (`$0.25/GB`) |
| **PostgreSQL** | Render **Basic** *(or external free Postgres like Neon/Supabase)* | 256 MB RAM, 1 GB disk, persistent | **~$6 / mo** *(Free expires in 30 days)* |
| **Private HF Model Repo** | Hugging Face Free | Private model storage | **$0 / mo** |
| **MongoDB Atlas + DHYAN** | Existing clusters | Existing setup | **$0 extra** |
| **Estimated Total** | | | **~$92.25 / mo** (or ~$86.25/mo with external Postgres) |

- **Why Render Free (`$0`, 512 MB), Starter (`$7`, 512 MB), and Standard (`$25`, 2 GB) are insufficient:** All 4 models together reach **3.13 GB peak RSS** (Emotion alone peaks at **2.79 GB** during load), and Free additionally blocks outbound SMTP ports 25/465/587, has no persistent disk, and expires Free Postgres after 30 days.

---

## Section Q — Future Updates

1. Make changes locally and verify with `.venv/bin/python manage.py check` and tests.
2. Run `git status` and `git diff` to confirm no `.env`, `models/`, or `*.db` files are staged.
3. Commit and push to `main`: `git add ... && git commit -m "..." && git push origin main`.
4. Render automatically rebuilds and redeploys (`autoDeploy: true`).
5. On startup, `docker-entrypoint.sh` applies any new migrations, verifies existing models in `/var/data/models` (skipping re-download), and preserves `/var/data/biometrics_vault.db`.
6. **Model updates:** Upload new model versions to HF **without overwriting** existing files if you want rollback safety, then update `MODEL_MANIFEST` checksums and `HF_MODEL_REVISION` together in a deliberate commit.
7. **Rollback:** Use Render Dashboard → **Events** → select a previous successful deploy → **Rollback to this deploy**. `/var/data/biometrics_vault.db` remains untouched.
