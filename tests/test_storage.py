"""Tests for SQLite storage layer."""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from nekodb.storage import Storage


@pytest.fixture
def db(tmp_path):
    """Create a temporary storage instance."""
    db_path = tmp_path / "test.sqlite3"
    storage = Storage(db_path)
    yield storage
    storage.close()


class TestStorage:
    def test_create_db(self, db):
        """Database file should be created."""
        assert db.db_path.exists()

    def test_save_cat(self, db):
        cat_id = db.save_cat("Mochi", breed="Calico", birth_date="2024-06-15")
        assert cat_id == 1

        info = db.get_cat_info()
        assert info["name"] == "Mochi"
        assert info["breed"] == "Calico"

    def test_save_cat_update(self, db):
        db.save_cat("Mochi")
        db.save_cat("Mochi Updated", breed="Tabby")

        info = db.get_cat_info()
        assert info["name"] == "Mochi Updated"
        assert info["breed"] == "Tabby"

    def test_save_segment(self, db):
        embedding = np.random.randn(1536).astype(np.float32)
        features = {"f0_mean": 420.5, "duration": 0.3}

        seg_id = db.save_segment(
            session_id="abc123",
            timestamp=datetime.now(),
            duration_ms=300,
            cat_confidence=0.95,
            acoustic_features=features,
            embedding=embedding,
        )
        assert seg_id == 1
        assert db.get_segment_count() == 1

    def test_get_embedding(self, db):
        embedding = np.random.randn(1536).astype(np.float32)
        seg_id = db.save_segment(
            session_id="abc",
            timestamp=datetime.now(),
            duration_ms=300,
            cat_confidence=0.9,
            embedding=embedding,
        )

        retrieved = db.get_embedding(seg_id)
        assert retrieved is not None
        # float16 precision means approximate match
        np.testing.assert_allclose(retrieved, embedding.astype(np.float16), rtol=1e-2)

    def test_get_all_embeddings(self, db):
        for i in range(5):
            embedding = np.random.randn(1536).astype(np.float32)
            db.save_segment(
                session_id=f"session_{i}",
                timestamp=datetime.now(),
                duration_ms=300,
                cat_confidence=0.9,
                embedding=embedding,
            )

        ids, matrix = db.get_all_embeddings()
        assert len(ids) == 5
        assert matrix.shape == (5, 1536)

    def test_label_segment(self, db):
        embedding = np.random.randn(1536).astype(np.float32)
        seg_id = db.save_segment(
            session_id="abc",
            timestamp=datetime.now(),
            duration_ms=300,
            cat_confidence=0.9,
            embedding=embedding,
        )

        assert db.get_labeled_count() == 0

        db.label_segment(seg_id, "food_context", "hungry", confidence=0.9)

        assert db.get_labeled_count() == 1
        counts = db.get_label_counts()
        assert counts["food_context"] == 1

    def test_save_session(self, db):
        db.save_session(
            session_id="sess_001",
            timestamp=datetime.now(),
            segment_count=3,
            total_duration_ms=4400,
            inter_segment_gaps=[0.8, 1.2],
        )
        # No assertion needed — just verify no crash

    def test_empty_db(self, db):
        assert db.get_segment_count() == 0
        assert db.get_labeled_count() == 0
        assert db.get_label_counts() == {}
        ids, matrix = db.get_all_embeddings()
        assert len(ids) == 0

    def test_context_manager(self, tmp_path):
        db_path = tmp_path / "ctx.sqlite3"
        with Storage(db_path) as storage:
            storage.save_cat("Test")
            assert storage.get_cat_info()["name"] == "Test"
