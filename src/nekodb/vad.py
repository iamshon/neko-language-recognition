"""Cat Voice Activity Detection (Cat-VAD).

Two-stage detection pipeline:
  Stage A: Energy-based candidate detection (lightweight, always running)
  Stage B: AVES classifier head for cat vs. not-cat (runs on candidates only)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nekodb.config import (
    SAMPLE_RATE,
    VAD_ENERGY_ALPHA,
    VAD_ENERGY_WINDOW_S,
    VAD_FRAME_LENGTH_MS,
    VAD_HOP_LENGTH_MS,
    VAD_MERGE_GAP_MS,
    VAD_MIN_SEGMENT_MS,
    VAD_PAD_AFTER_MS,
    VAD_PAD_BEFORE_MS,
)


@dataclass
class CandidateSegment:
    """A candidate audio segment that might be a cat vocalization."""

    start_sample: int
    end_sample: int
    audio: np.ndarray

    @property
    def start_time(self) -> float:
        return self.start_sample / SAMPLE_RATE

    @property
    def end_time(self) -> float:
        return self.end_sample / SAMPLE_RATE

    @property
    def duration(self) -> float:
        return (self.end_sample - self.start_sample) / SAMPLE_RATE

    @property
    def duration_ms(self) -> int:
        return int(self.duration * 1000)


def compute_rms_energy(
    audio: np.ndarray,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    """Compute RMS energy per frame."""
    # Ensure float
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0

    n_frames = 1 + (len(audio) - frame_length) // hop_length
    energy = np.zeros(n_frames)
    for i in range(n_frames):
        start = i * hop_length
        frame = audio[start : start + frame_length]
        energy[i] = np.sqrt(np.mean(frame**2))
    return energy


def stage_a_energy_detection(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> list[CandidateSegment]:
    """
    Stage A: Energy-based candidate detection.

    Finds audio segments where energy exceeds a dynamic threshold
    (rolling mean × alpha). Lightweight enough to run continuously.

    Args:
        audio: Audio signal (int16 or float32, mono)
        sample_rate: Sample rate in Hz

    Returns:
        List of candidate segments
    """
    frame_length = int(sample_rate * VAD_FRAME_LENGTH_MS / 1000)
    hop_length = int(sample_rate * VAD_HOP_LENGTH_MS / 1000)
    window_frames = int(VAD_ENERGY_WINDOW_S * 1000 / VAD_HOP_LENGTH_MS)

    energy = compute_rms_energy(audio, frame_length, hop_length)

    if len(energy) == 0:
        return []

    # Dynamic threshold: rolling mean × alpha
    # Use cumulative sum for efficient rolling mean
    active_frames = np.zeros(len(energy), dtype=bool)
    for i in range(len(energy)):
        window_start = max(0, i - window_frames)
        bg_energy = np.mean(energy[window_start:i + 1])
        threshold = bg_energy * VAD_ENERGY_ALPHA
        active_frames[i] = energy[i] > threshold

    # Convert active frames to sample-level segments
    segments = _frames_to_segments(active_frames, hop_length, len(audio))

    # Merge close segments
    merge_gap_samples = int(sample_rate * VAD_MERGE_GAP_MS / 1000)
    segments = _merge_segments(segments, merge_gap_samples)

    # Filter too-short segments
    min_samples = int(sample_rate * VAD_MIN_SEGMENT_MS / 1000)
    segments = [(s, e) for s, e in segments if (e - s) >= min_samples]

    # Add padding
    pad_before = int(sample_rate * VAD_PAD_BEFORE_MS / 1000)
    pad_after = int(sample_rate * VAD_PAD_AFTER_MS / 1000)
    segments = [
        (max(0, s - pad_before), min(len(audio), e + pad_after))
        for s, e in segments
    ]

    # Extract audio for each candidate
    candidates = [
        CandidateSegment(
            start_sample=s,
            end_sample=e,
            audio=audio[s:e].copy(),
        )
        for s, e in segments
    ]

    return candidates


def _frames_to_segments(
    active: np.ndarray, hop_length: int, audio_length: int
) -> list[tuple[int, int]]:
    """Convert boolean frame-level activity to sample-level segments."""
    segments = []
    in_segment = False
    start = 0

    for i, is_active in enumerate(active):
        if is_active and not in_segment:
            start = i * hop_length
            in_segment = True
        elif not is_active and in_segment:
            end = i * hop_length
            segments.append((start, min(end, audio_length)))
            in_segment = False

    if in_segment:
        segments.append((start, audio_length))

    return segments


def _merge_segments(
    segments: list[tuple[int, int]], max_gap: int
) -> list[tuple[int, int]]:
    """Merge segments that are closer than max_gap samples."""
    if not segments:
        return []

    merged = [segments[0]]
    for start, end in segments[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= max_gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))

    return merged
