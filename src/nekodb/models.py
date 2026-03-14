"""Core data models for NekoDB."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


@dataclass
class Segment:
    """A single cat vocalization segment (one meow)."""

    audio: np.ndarray  # int16, 16kHz mono
    start_time: float  # seconds from session start
    end_time: float
    duration: float
    cat_confidence: float  # 0-1, from Cat-VAD Stage B
    sample_rate: int = 16000

    @property
    def duration_ms(self) -> int:
        return int(self.duration * 1000)


@dataclass
class VocalEvent:
    """A session of one or more consecutive meow segments."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    segments: list[Segment] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)

    # Populated after feature extraction
    acoustic_features: dict | None = None
    embedding: np.ndarray | None = None

    # Populated after labeling
    canonical_label: str | None = None
    user_label_raw: str | None = None
    label_confidence: float | None = None

    # Populated after prediction
    guess: str | None = None
    guess_confidence: float | None = None

    @property
    def total_duration(self) -> float:
        return sum(s.duration for s in self.segments)

    @property
    def segment_count(self) -> int:
        return len(self.segments)

    @property
    def inter_segment_gaps(self) -> list[float]:
        if len(self.segments) < 2:
            return []
        return [
            self.segments[i + 1].start_time - self.segments[i].end_time
            for i in range(len(self.segments) - 1)
        ]

    def tag(self, label: str, confidence: float = 1.0) -> None:
        """Convenience method to label this event. Delegates to Cat.label()."""
        # This will be connected to the Cat instance via callback
        if self._label_callback:
            self._label_callback(self, label, confidence)

    _label_callback: object = field(default=None, repr=False)
