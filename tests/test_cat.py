"""Tests for Cat object."""

from __future__ import annotations

import numpy as np
import pytest

from nekodb.cat import Cat


@pytest.fixture
def cat(tmp_path):
    """Create a cat with temporary storage."""
    c = Cat("TestCat", breed="Tabby", data_dir=tmp_path / "testcat")
    yield c
    c.close()


class TestCat:
    def test_create_cat(self, cat):
        assert cat.name == "TestCat"
        assert cat.breed == "Tabby"
        assert cat.data_dir.exists()

    def test_stats_empty(self, cat):
        stats = cat.stats()
        assert stats["total_meows"] == 0
        assert stats["labeled_meows"] == 0
        assert stats["label_counts"] == {}

    def test_find_similar_empty(self, cat):
        results = cat.find_similar(1)
        assert results == []

    def test_find_similar_with_data(self, cat):
        from datetime import datetime

        # Insert some embeddings
        for i in range(5):
            embedding = np.random.randn(1536).astype(np.float32)
            # Make one similar to #1
            if i == 3:
                embedding = cat.storage.get_embedding(1).astype(np.float32) + np.random.randn(1536).astype(np.float32) * 0.01 if cat.storage.get_embedding(1) is not None else embedding

            cat.storage.save_segment(
                session_id=f"s{i}",
                timestamp=datetime.now(),
                duration_ms=300,
                cat_confidence=0.9,
                embedding=embedding,
            )

        results = cat.find_similar(1, top_k=3)
        assert len(results) <= 3
        # Results should not include the query itself
        assert all(r["id"] != 1 for r in results)
        # Similarities should be sorted descending
        if len(results) >= 2:
            assert results[0]["similarity"] >= results[1]["similarity"]

    def test_context_manager(self, tmp_path):
        with Cat("TempCat", data_dir=tmp_path / "temp") as cat:
            assert cat.name == "TempCat"
            stats = cat.stats()
            assert stats["total_meows"] == 0

    def test_repr(self, cat):
        r = repr(cat)
        assert "TestCat" in r
