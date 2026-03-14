"""SQLite storage layer for NekoDB."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1

SCHEMA_SQL = """
-- Cat profile
CREATE TABLE IF NOT EXISTS cat (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    breed TEXT,
    birth_date TEXT,
    created_at TEXT NOT NULL
);

-- Individual meow segments
CREATE TABLE IF NOT EXISTS segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    cat_confidence REAL NOT NULL,

    -- Path A: classical acoustic features (JSON)
    acoustic_features TEXT,

    -- Path B: AVES embedding (binary blob, float16)
    embedding BLOB,

    -- User label (nullable until user tags it)
    canonical_label TEXT,
    user_label_raw TEXT,
    label_confidence REAL,
    labeled_at TEXT,

    -- Context at time of recording (JSON)
    context TEXT,

    -- Raw audio file path (nullable, deleted after retention period)
    audio_path TEXT
);

-- Session grouping
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    segment_count INTEGER NOT NULL,
    total_duration_ms INTEGER NOT NULL,
    inter_segment_gaps TEXT  -- JSON array
);

-- Label alias registry
CREATE TABLE IF NOT EXISTS label_aliases (
    alias TEXT PRIMARY KEY,
    canonical TEXT NOT NULL
);

-- Prototypes (per-cat learned representations)
CREATE TABLE IF NOT EXISTS prototypes (
    canonical_label TEXT PRIMARY KEY,
    prototype_vector BLOB NOT NULL,
    sample_count INTEGER NOT NULL,
    last_updated TEXT NOT NULL,
    source TEXT NOT NULL  -- 'population' | 'adapted' | 'user_only'
);

-- Schema version
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_segments_timestamp ON segments(timestamp);
CREATE INDEX IF NOT EXISTS idx_segments_session ON segments(session_id);
CREATE INDEX IF NOT EXISTS idx_segments_label ON segments(canonical_label);
"""


class Storage:
    """SQLite-backed storage for a single cat's data."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()

    def _init_schema(self) -> None:
        """Initialize database schema, running migrations if needed."""
        self._conn.executescript(SCHEMA_SQL)

        cursor = self._conn.execute(
            "SELECT version FROM schema_version ORDER BY version DESC LIMIT 1"
        )
        row = cursor.fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,)
            )
        self._conn.commit()

    def save_cat(self, name: str, breed: str | None = None, birth_date: str | None = None) -> int:
        """Save or update cat profile. Returns cat ID."""
        cursor = self._conn.execute("SELECT id FROM cat LIMIT 1")
        row = cursor.fetchone()
        if row:
            self._conn.execute(
                "UPDATE cat SET name=?, breed=?, birth_date=? WHERE id=?",
                (name, breed, birth_date, row[0]),
            )
            self._conn.commit()
            return row[0]
        else:
            cursor = self._conn.execute(
                "INSERT INTO cat (name, breed, birth_date, created_at) VALUES (?, ?, ?, ?)",
                (name, breed, birth_date, datetime.now().isoformat()),
            )
            self._conn.commit()
            return cursor.lastrowid

    def save_segment(
        self,
        session_id: str,
        timestamp: datetime,
        duration_ms: int,
        cat_confidence: float,
        acoustic_features: dict | None = None,
        embedding: np.ndarray | None = None,
        context: dict | None = None,
        audio_path: str | None = None,
    ) -> int:
        """Save a meow segment. Returns segment ID."""
        embedding_blob = None
        if embedding is not None:
            embedding_blob = embedding.astype(np.float16).tobytes()

        cursor = self._conn.execute(
            """INSERT INTO segments
            (session_id, timestamp, duration_ms, cat_confidence,
             acoustic_features, embedding, context, audio_path)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                session_id,
                timestamp.isoformat(),
                duration_ms,
                cat_confidence,
                json.dumps(acoustic_features) if acoustic_features else None,
                embedding_blob,
                json.dumps(context) if context else None,
                audio_path,
            ),
        )
        self._conn.commit()
        return cursor.lastrowid

    def save_session(
        self,
        session_id: str,
        timestamp: datetime,
        segment_count: int,
        total_duration_ms: int,
        inter_segment_gaps: list[float] | None = None,
    ) -> None:
        """Save a session record."""
        self._conn.execute(
            """INSERT OR REPLACE INTO sessions
            (id, timestamp, segment_count, total_duration_ms, inter_segment_gaps)
            VALUES (?, ?, ?, ?, ?)""",
            (
                session_id,
                timestamp.isoformat(),
                segment_count,
                total_duration_ms,
                json.dumps(inter_segment_gaps) if inter_segment_gaps else None,
            ),
        )
        self._conn.commit()

    def label_segment(
        self,
        segment_id: int,
        canonical_label: str,
        user_label_raw: str,
        confidence: float = 1.0,
    ) -> None:
        """Attach a label to a segment."""
        self._conn.execute(
            """UPDATE segments
            SET canonical_label=?, user_label_raw=?, label_confidence=?, labeled_at=?
            WHERE id=?""",
            (canonical_label, user_label_raw, confidence, datetime.now().isoformat(), segment_id),
        )
        self._conn.commit()

    def get_embedding(self, segment_id: int) -> np.ndarray | None:
        """Retrieve embedding for a segment."""
        cursor = self._conn.execute(
            "SELECT embedding FROM segments WHERE id=?", (segment_id,)
        )
        row = cursor.fetchone()
        if row and row[0]:
            return np.frombuffer(row[0], dtype=np.float16).copy()
        return None

    def get_all_embeddings(self) -> tuple[list[int], np.ndarray]:
        """Retrieve all embeddings. Returns (ids, embeddings_matrix)."""
        cursor = self._conn.execute(
            "SELECT id, embedding FROM segments WHERE embedding IS NOT NULL ORDER BY id"
        )
        ids = []
        embeddings = []
        for row in cursor:
            ids.append(row[0])
            embeddings.append(np.frombuffer(row[1], dtype=np.float16).copy())

        if not embeddings:
            return [], np.array([])
        return ids, np.stack(embeddings)

    def get_segment_count(self) -> int:
        """Total number of stored segments."""
        cursor = self._conn.execute("SELECT COUNT(*) FROM segments")
        return cursor.fetchone()[0]

    def get_labeled_count(self) -> int:
        """Number of labeled segments."""
        cursor = self._conn.execute(
            "SELECT COUNT(*) FROM segments WHERE canonical_label IS NOT NULL"
        )
        return cursor.fetchone()[0]

    def get_label_counts(self) -> dict[str, int]:
        """Count of segments per canonical label."""
        cursor = self._conn.execute(
            """SELECT canonical_label, COUNT(*) FROM segments
            WHERE canonical_label IS NOT NULL
            GROUP BY canonical_label ORDER BY COUNT(*) DESC"""
        )
        return {row[0]: row[1] for row in cursor}

    def get_cat_info(self) -> dict | None:
        """Get cat profile info."""
        cursor = self._conn.execute("SELECT name, breed, birth_date, created_at FROM cat LIMIT 1")
        row = cursor.fetchone()
        if row:
            return {
                "name": row[0],
                "breed": row[1],
                "birth_date": row[2],
                "created_at": row[3],
            }
        return None

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
