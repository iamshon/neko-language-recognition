"""Audio listener with Cat-VAD for detecting cat vocalizations."""

from __future__ import annotations

import numpy as np

from nekodb.cat import Cat
from nekodb.config import SAMPLE_RATE


class Listener:
    """
    Listens for cat vocalizations via microphone.

    Usage:
        with Listener(cat) as mic:
            for event in mic.stream():
                print(event)

    TODO (Week 2): Implement full Cat-VAD pipeline
    - Stage A: Energy-based candidate detection
    - Stage B: AVES classifier head for cat vs. not-cat
    - Segmentation and session grouping
    """

    def __init__(self, cat: Cat, device: int | None = None):
        self.cat = cat
        self.device = device
        self._running = False

    def stream(self):
        """
        Generator that yields VocalEvent objects as meows are detected.

        This is a stub — will be implemented in Week 2 with:
        - sounddevice audio capture
        - Energy-based VAD (Stage A)
        - AVES cat classifier (Stage B)
        - Feature extraction pipeline
        - Session grouping
        """
        raise NotImplementedError(
            "Listener.stream() is not yet implemented. "
            "This will be built in Week 2 with Cat-VAD pipeline. "
            "For now, use nekodb.vad for offline processing."
        )

    def start(self) -> None:
        """Start listening in the background."""
        self._running = True
        # TODO: implement background recording thread

    def stop(self) -> None:
        """Stop listening."""
        self._running = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stop()
