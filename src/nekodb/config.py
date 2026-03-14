"""Configuration and paths for NekoDB."""

from __future__ import annotations

from pathlib import Path

# Default data directory
DEFAULT_DATA_DIR = Path.home() / ".nekodb"
MODELS_DIR = DEFAULT_DATA_DIR / "models"
CATS_DIR = DEFAULT_DATA_DIR / "cats"

# Model files
AVES_MODEL_FILENAME = "aves_base.pt"
CAT_VAD_HEAD_FILENAME = "cat_vad_head.pt"
POPULATION_PRIOR_FILENAME = "population_prior.pt"

# AVES model download URL (Earth Species Project)
AVES_MODEL_URL = "https://storage.googleapis.com/esp-public-files/aves/aves-base-bio.torchaudio.pt"
AVES_MODEL_SIZE_MB = 380  # approximate

# Audio settings
SAMPLE_RATE = 16000
BIT_DEPTH = 16
CHANNELS = 1

# Cat-VAD settings
VAD_FRAME_LENGTH_MS = 25
VAD_HOP_LENGTH_MS = 10
VAD_ENERGY_ALPHA = 2.5  # dynamic threshold multiplier
VAD_ENERGY_WINDOW_S = 5.0  # rolling window for background energy
VAD_MIN_SEGMENT_MS = 50  # discard segments shorter than this
VAD_MERGE_GAP_MS = 100  # merge segments closer than this
VAD_PAD_BEFORE_MS = 50
VAD_PAD_AFTER_MS = 100
VAD_CAT_CONFIDENCE_THRESHOLD = 0.5  # minimum confidence to keep segment

# Session settings
SESSION_GAP_THRESHOLD_S = 5.0  # seconds of silence before new session

# Audio retention
DEFAULT_AUDIO_RETENTION_DAYS = 30

# Population prior
ADAPTATION_THRESHOLD = 30  # samples per label before per-cat fully dominates

# Time decay half-lives (days)
HALF_LIFE_KITTEN = 30  # < 1 year
HALF_LIFE_ADULT = 180  # 1-10 years
HALF_LIFE_SENIOR = 90  # > 10 years


def get_cat_dir(cat_name: str) -> Path:
    """Get the data directory for a specific cat."""
    safe_name = cat_name.lower().replace(" ", "_")
    return CATS_DIR / safe_name


def get_cat_db_path(cat_name: str) -> Path:
    """Get the SQLite database path for a specific cat."""
    return get_cat_dir(cat_name) / "nekodb.sqlite3"


def get_cat_audio_dir(cat_name: str) -> Path:
    """Get the audio storage directory for a specific cat."""
    return get_cat_dir(cat_name) / "audio"


def ensure_dirs() -> None:
    """Create all necessary directories."""
    DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CATS_DIR.mkdir(parents=True, exist_ok=True)
