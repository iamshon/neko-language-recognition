"""Cat: the main user-facing object in NekoDB."""

from __future__ import annotations

from pathlib import Path

from nekodb.config import get_cat_audio_dir, get_cat_db_path, get_cat_dir
from nekodb.storage import Storage


class Cat:
    """
    Represents a single cat and its vocalization data.

    Usage:
        cat = Cat("Mochi")
        cat = Cat("Mochi", breed="Calico", birth_date="2024-06-15")
    """

    def __init__(
        self,
        name: str,
        breed: str | None = None,
        birth_date: str | None = None,
        data_dir: Path | str | None = None,
    ):
        self.name = name
        self.breed = breed
        self.birth_date = birth_date

        if data_dir is not None:
            self._data_dir = Path(data_dir)
        else:
            self._data_dir = get_cat_dir(name)

        self._data_dir.mkdir(parents=True, exist_ok=True)
        get_cat_audio_dir(name).mkdir(parents=True, exist_ok=True)

        # Initialize storage
        db_path = self._data_dir / "nekodb.sqlite3"
        self._storage = Storage(db_path)
        self._storage.save_cat(name, breed, birth_date)

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def storage(self) -> Storage:
        return self._storage

    def stats(self) -> dict:
        """Get summary statistics for this cat."""
        return {
            "name": self.name,
            "total_meows": self._storage.get_segment_count(),
            "labeled_meows": self._storage.get_labeled_count(),
            "label_counts": self._storage.get_label_counts(),
        }

    def find_similar(self, segment_id: int, top_k: int = 10) -> list[dict]:
        """Find meows most similar to the given segment."""
        import numpy as np

        query_embedding = self._storage.get_embedding(segment_id)
        if query_embedding is None:
            return []

        ids, all_embeddings = self._storage.get_all_embeddings()
        if len(ids) == 0:
            return []

        # Cosine similarity
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        all_norms = all_embeddings / (np.linalg.norm(all_embeddings, axis=1, keepdims=True) + 1e-8)
        similarities = all_norms @ query_norm

        # Sort and return top_k (excluding self)
        ranked = sorted(
            [(ids[i], float(similarities[i])) for i in range(len(ids)) if ids[i] != segment_id],
            key=lambda x: -x[1],
        )[:top_k]

        return [{"id": r[0], "similarity": r[1]} for r in ranked]

    def close(self) -> None:
        self._storage.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self) -> str:
        return f"Cat(name={self.name!r}, breed={self.breed!r})"
