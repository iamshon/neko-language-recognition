"""Model download and setup for NekoDB."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from nekodb.config import AVES_MODEL_SIZE_MB, AVES_MODEL_URL, MODELS_DIR, ensure_dirs


def is_setup_complete() -> bool:
    """Check if all required models are downloaded."""
    aves_path = MODELS_DIR / "aves_base.pt"
    return aves_path.exists()


def download_aves_model(
    progress_callback: callable | None = None,
) -> Path:
    """
    Download the AVES encoder model.

    Args:
        progress_callback: Called with (bytes_downloaded, total_bytes) during download.
                          If None, no progress is reported.

    Returns:
        Path to the downloaded model file.
    """
    ensure_dirs()
    dest = MODELS_DIR / "aves_base.pt"

    if dest.exists():
        return dest

    # Download with progress
    tmp_path = dest.with_suffix(".tmp")

    try:
        req = urllib.request.urlopen(AVES_MODEL_URL)
        total_size = int(req.headers.get("Content-Length", AVES_MODEL_SIZE_MB * 1024 * 1024))
        downloaded = 0
        chunk_size = 8192

        with open(tmp_path, "wb") as f:
            while True:
                chunk = req.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if progress_callback:
                    progress_callback(downloaded, total_size)

        # Move to final location
        tmp_path.rename(dest)
        return dest

    except Exception:
        # Clean up partial download
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def setup_all(progress_callback: callable | None = None) -> dict[str, Path]:
    """
    Run full setup: download all required models.

    Returns dict of model name → path.
    """
    paths = {}
    paths["aves"] = download_aves_model(progress_callback)
    return paths
