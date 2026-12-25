"""
Private Hugging Face model provisioning and integrity verification for Svara-Vedha.

Downloads ONLY missing or corrupted model files required by the existing four
AI/ML pipelines (Stress, Emotion, Face Recognition, and facebook/wav2vec2-base).
The Auralis ECAPA-TDNN-VHE weights (8.8 MB) are bundled inside the `auralis-vfs`
Python package and do not require separate download.

Security & Reliability:
- Never logs HF_TOKEN or credentials.
- Never stores, downloads, or touches biometric embeddings / biometrics_vault.db.
- Verifies exact byte size and SHA-256 checksums against the pinned manifest.
- Downloads atomically via a temporary path and promotes with os.replace.
- Uses an intra-process lock and cross-process advisory file lock (flock).
- Skips downloads when valid cached files already exist on disk.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any, Dict, List, Optional, Tuple

from django.conf import settings

logger = logging.getLogger(__name__)

_PROVISION_LOCK = threading.Lock()
_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB streaming hash buffer


# Exact verified manifest matching the local project model files.
# Keys inside each entry:
#   - repo_path: relative path inside the private Hugging Face model repository
#   - size_bytes: exact file size in bytes
#   - sha256: exact SHA-256 hex digest
MODEL_MANIFEST: Dict[str, List[Dict[str, Any]]] = {
    "stress": [
        {
            "repo_path": "voice/stress/model.pt",
            "local_relpath": "voice/stress/model.pt",
            "size_bytes": 392808011,
            "sha256": "2ec29939d0bbe5536f325edc4ffa4bfd516f81329aa922584930e91b1a21e844",
        },
    ],
    "wav2vec2_base": [
        {
            "repo_path": "voice/wav2vec2-base/config.json",
            "local_relpath": "voice/wav2vec2-base/config.json",
            "size_bytes": 1842,
            "sha256": "4937977e24d12d1bba70cdce8709c3c04807a8e4ae8ddac4229c48c436ae99ae",
        },
        {
            "repo_path": "voice/wav2vec2-base/preprocessor_config.json",
            "local_relpath": "voice/wav2vec2-base/preprocessor_config.json",
            "size_bytes": 159,
            "sha256": "b225d617c025463b9e157e06afea8b90dc7078fc70b013c533328423e0486b4a",
        },
        {
            "repo_path": "voice/wav2vec2-base/pytorch_model.bin",
            "local_relpath": "voice/wav2vec2-base/pytorch_model.bin",
            "size_bytes": 380267417,
            "sha256": "3249fe98bfc62fcbc26067f724716a6ec49d12c4728a2af1df659013905dff21",
        },
    ],
    "emotion": [
        {
            "repo_path": "voice/emotion/config.json",
            "local_relpath": "voice/emotion/config.json",
            "size_bytes": 2733,
            "sha256": "35f2c2aff2c816bcecb85ad58d17f1f916e3b89c7db57f36d5efcd2f83a0892a",
        },
        {
            "repo_path": "voice/emotion/preprocessor_config.json",
            "local_relpath": "voice/emotion/preprocessor_config.json",
            "size_bytes": 262,
            "sha256": "2c594304e9d9832162bedd5345051df29e8daf458a845cbed58c6ede23ceeae3",
        },
        {
            "repo_path": "voice/emotion/pytorch_model.bin",
            "local_relpath": "voice/emotion/pytorch_model.bin",
            "size_bytes": 1266126445,
            "sha256": "f6470434ecf20ae93b22284ac83877984fb8765e332037c36a54df6607e3a206",
        },
    ],
    "insightface": [
        {
            "repo_path": ".insightface/models/buffalo_l/det_10g.onnx",
            "local_relpath": ".insightface/models/buffalo_l/det_10g.onnx",
            "size_bytes": 16923827,
            "sha256": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
        },
        {
            "repo_path": ".insightface/models/buffalo_l/w600k_r50.onnx",
            "local_relpath": ".insightface/models/buffalo_l/w600k_r50.onnx",
            "size_bytes": 174383860,
            "sha256": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
        },
    ],
}


class ModelProvisioningError(RuntimeError):
    """Raised when required model provisioning or integrity verification fails."""


def get_model_root() -> Path:
    """Resolve the root directory for provisioned model assets."""
    configured = os.getenv("MODEL_DIR") or getattr(settings, "MODEL_DIR", None)
    if configured and str(configured).strip():
        return Path(str(configured).strip()).resolve()
    base_dir = getattr(settings, "BASE_DIR", Path.cwd())
    return (Path(base_dir) / "models").resolve()


def get_hf_config() -> Tuple[str, Optional[str], Optional[str]]:
    """Return (repo_id, revision, token) from env/settings without logging secrets."""
    repo_id = (
        os.getenv("HF_MODEL_REPO")
        or getattr(settings, "HF_MODEL_REPO", "")
        or ""
    ).strip()
    revision = (
        os.getenv("HF_MODEL_REVISION")
        or getattr(settings, "HF_MODEL_REVISION", "")
        or ""
    ).strip() or None
    token = (
        os.getenv("HF_TOKEN")
        or getattr(settings, "HF_TOKEN", "")
        or ""
    ).strip() or None
    return repo_id, revision, token


def _resolve_target_path(spec: Dict[str, Any], group: str) -> Path:
    """
    Resolve target local path for a manifest entry while respecting
    VOICE_MODELS_DIR and INSIGHTFACE_ROOT overrides.
    """
    rel = spec["local_relpath"]
    if group == "insightface":
        insight_root = os.getenv("INSIGHTFACE_ROOT") or getattr(settings, "INSIGHTFACE_ROOT", None)
        if insight_root and str(insight_root).strip():
            # rel is ".insightface/models/buffalo_l/<file>"
            sub = rel.split(".insightface/", 1)[-1]
            return Path(str(insight_root).strip()).resolve() / sub
    else:
        voice_dir = os.getenv("VOICE_MODELS_DIR") or getattr(settings, "VOICE_MODELS_DIR", None)
        if voice_dir and str(voice_dir).strip():
            # rel is "voice/<subpath>"
            sub = rel.split("voice/", 1)[-1]
            return Path(str(voice_dir).strip()).resolve() / sub

    return get_model_root() / rel


def _marker_path(target: Path) -> Path:
    return target.parent / f".{target.name}.verified.json"


def _compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _is_file_valid(
    target: Path,
    spec: Dict[str, Any],
    revision: Optional[str] = None,
    force_checksum: bool = False,
) -> Tuple[bool, str]:
    """
    Validate existence, exact byte size, and (when unverified or forced) SHA-256 checksum.
    Uses a lightweight sidecar marker so repeated startups do not re-hash ~2 GB of weights.
    """
    if not target.exists() or not target.is_file():
        return False, "missing"

    stat = target.stat()
    expected_size = int(spec["size_bytes"])
    if stat.st_size != expected_size:
        return False, f"size mismatch (got {stat.st_size}, expected {expected_size})"

    expected_sha = spec["sha256"]
    marker = _marker_path(target)
    if not force_checksum and marker.exists():
        try:
            meta = json.loads(marker.read_text(encoding="utf-8"))
            if (
                meta.get("sha256") == expected_sha
                and meta.get("size_bytes") == expected_size
                and meta.get("mtime_ns") == stat.st_mtime_ns
                and (revision is None or meta.get("revision") in (None, revision))
            ):
                return True, "ok (cached marker)"
        except Exception:
            pass

    actual_sha = _compute_sha256(target)
    if actual_sha != expected_sha:
        return False, "sha256 mismatch"

    # Best-effort write of verification marker
    try:
        marker_data = {
            "sha256": expected_sha,
            "size_bytes": expected_size,
            "mtime_ns": stat.st_mtime_ns,
            "revision": revision,
        }
        tmp_marker = marker.with_suffix(marker.suffix + ".tmp")
        tmp_marker.write_text(json.dumps(marker_data), encoding="utf-8")
        os.replace(tmp_marker, marker)
    except Exception:
        pass

    return True, "ok (sha256 verified)"


def _acquire_file_lock(lock_file_path: Path):
    """Acquire a best-effort cross-process POSIX file lock."""
    lock_file_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(lock_file_path, "a+")
    try:
        import fcntl
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    except ImportError:
        pass
    return fh


def _release_file_lock(fh) -> None:
    try:
        import fcntl
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        fh.close()
    except Exception:
        pass


def _download_single_file(
    target: Path,
    spec: Dict[str, Any],
    repo_id: str,
    revision: Optional[str],
    token: Optional[str],
) -> None:
    """
    Download one file from Hugging Face Hub into a temporary directory on the
    same filesystem, verify exact size and SHA-256, and atomically move it into place.
    """
    from huggingface_hub import hf_hub_download

    target.parent.mkdir(parents=True, exist_ok=True)
    repo_path = spec["repo_path"]
    expected_size = int(spec["size_bytes"])
    expected_sha = spec["sha256"]

    logger.info(
        "Downloading model file '%s' from HF repo '%s' (revision=%s)...",
        repo_path,
        repo_id,
        revision or "default",
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix=".hf_dl_", dir=str(target.parent)))
    try:
        downloaded_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=repo_path,
                repo_type="model",
                revision=revision,
                token=token,
                local_dir=str(tmp_dir),
            )
        )
        if not downloaded_path.exists():
            raise ModelProvisioningError(
                f"Hugging Face download did not produce expected file for '{repo_path}'."
            )

        actual_size = downloaded_path.stat().st_size
        if actual_size != expected_size:
            raise ModelProvisioningError(
                f"Downloaded file '{repo_path}' failed size check "
                f"(got {actual_size}, expected {expected_size})."
            )

        actual_sha = _compute_sha256(downloaded_path)
        if actual_sha != expected_sha:
            raise ModelProvisioningError(
                f"Downloaded file '{repo_path}' failed SHA-256 integrity verification."
            )

        staged_target = target.parent / f".{target.name}.{os.getpid()}.part"
        try:
            shutil.move(str(downloaded_path), str(staged_target))
            os.replace(staged_target, target)
        finally:
            if staged_target.exists():
                staged_target.unlink(missing_ok=True)

        # Record verification marker immediately
        stat = target.stat()
        marker = _marker_path(target)
        tmp_marker = marker.with_suffix(marker.suffix + ".tmp")
        tmp_marker.write_text(
            json.dumps({
                "sha256": expected_sha,
                "size_bytes": expected_size,
                "mtime_ns": stat.st_mtime_ns,
                "revision": revision,
            }),
            encoding="utf-8",
        )
        os.replace(tmp_marker, marker)

        logger.info("Verified and installed model file '%s' (%d bytes).", repo_path, actual_size)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def get_models_status(
    groups: Optional[List[str]] = None,
    force_checksum: bool = False,
) -> Dict[str, Any]:
    """Inspect local availability and integrity of all requested model groups."""
    _, revision, _ = get_hf_config()
    selected = groups or list(MODEL_MANIFEST.keys())
    report: Dict[str, Any] = {"ok": True, "groups": {}}

    for group in selected:
        specs = MODEL_MANIFEST.get(group, [])
        group_items = []
        group_ok = True
        for spec in specs:
            target = _resolve_target_path(spec, group)
            valid, reason = _is_file_valid(target, spec, revision=revision, force_checksum=force_checksum)
            if not valid:
                group_ok = False
                report["ok"] = False
            group_items.append({
                "repo_path": spec["repo_path"],
                "local_path": str(target),
                "expected_size": spec["size_bytes"],
                "valid": valid,
                "status": reason,
            })
        report["groups"][group] = {"ok": group_ok, "files": group_items}

    return report


def ensure_models_available(
    groups: Optional[List[str]] = None,
    force_download: bool = False,
    force_checksum: bool = False,
    raise_on_missing_repo: bool = True,
) -> Dict[str, Any]:
    """
    Ensure all files for the specified model groups exist locally and pass
    integrity checks. Downloads missing or invalid files from the configured
    private Hugging Face repository (`HF_MODEL_REPO` + `HF_TOKEN`).
    """
    selected = groups or list(MODEL_MANIFEST.keys())
    repo_id, revision, token = get_hf_config()
    verify_env = os.getenv("VERIFY_MODEL_CHECKSUMS", "false").lower() in ("true", "1", "yes")
    do_checksum = force_checksum or verify_env

    with _PROVISION_LOCK:
        lock_root = get_model_root()
        lock_fh = _acquire_file_lock(lock_root / ".provisioning.lock")
        try:
            downloaded: List[str] = []
            verified: List[str] = []
            missing: List[str] = []

            for group in selected:
                for spec in MODEL_MANIFEST.get(group, []):
                    target = _resolve_target_path(spec, group)
                    valid = False
                    if not force_download:
                        valid, reason = _is_file_valid(
                            target,
                            spec,
                            revision=revision,
                            force_checksum=do_checksum,
                        )
                        if valid:
                            verified.append(spec["repo_path"])
                            continue
                        logger.info("Model file '%s' requires provisioning (%s).", spec["repo_path"], reason)

                    if not repo_id:
                        missing.append(f"{spec['repo_path']} -> {target}")
                        continue

                    _download_single_file(
                        target=target,
                        spec=spec,
                        repo_id=repo_id,
                        revision=revision,
                        token=token,
                    )
                    downloaded.append(spec["repo_path"])

            if missing and raise_on_missing_repo:
                raise ModelProvisioningError(
                    "Missing required model files and HF_MODEL_REPO is not configured: "
                    + ", ".join(missing)
                )

            return {
                "ok": len(missing) == 0,
                "repo_id": repo_id or None,
                "revision": revision,
                "verified_count": len(verified),
                "downloaded": downloaded,
                "missing": missing,
            }
        finally:
            _release_file_lock(lock_fh)
