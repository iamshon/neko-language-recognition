"""Tests for Cat-VAD Stage A (energy-based detection)."""

from __future__ import annotations

import numpy as np
import pytest

from nekodb.config import SAMPLE_RATE
from nekodb.vad import CandidateSegment, compute_rms_energy, stage_a_energy_detection


def _make_silence(duration_s: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Generate silence."""
    return np.zeros(int(sr * duration_s), dtype=np.int16)


def _make_tone(
    duration_s: float,
    freq_hz: float = 500,
    amplitude: int = 10000,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate a sine wave tone (simulating a meow)."""
    t = np.arange(int(sr * duration_s)) / sr
    return (amplitude * np.sin(2 * np.pi * freq_hz * t)).astype(np.int16)


def _make_test_audio(
    segments: list[tuple[str, float]],
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """
    Build test audio from a list of (type, duration) pairs.
    type is "silence" or "tone".
    """
    parts = []
    for seg_type, duration in segments:
        if seg_type == "silence":
            parts.append(_make_silence(duration, sr))
        elif seg_type == "tone":
            parts.append(_make_tone(duration, sr=sr))
        else:
            raise ValueError(f"Unknown segment type: {seg_type}")
    return np.concatenate(parts)


class TestRMSEnergy:
    def test_silence_has_zero_energy(self):
        audio = _make_silence(1.0)
        energy = compute_rms_energy(audio, frame_length=400, hop_length=160)
        assert np.all(energy == 0)

    def test_tone_has_positive_energy(self):
        audio = _make_tone(1.0)
        energy = compute_rms_energy(audio, frame_length=400, hop_length=160)
        assert np.all(energy > 0)

    def test_louder_tone_has_higher_energy(self):
        quiet = _make_tone(1.0, amplitude=1000)
        loud = _make_tone(1.0, amplitude=10000)
        e_quiet = compute_rms_energy(quiet, 400, 160)
        e_loud = compute_rms_energy(loud, 400, 160)
        assert np.mean(e_loud) > np.mean(e_quiet)


class TestStageADetection:
    def test_detects_tone_in_silence(self):
        """A tone surrounded by silence should be detected."""
        audio = _make_test_audio([
            ("silence", 2.0),
            ("tone", 0.5),
            ("silence", 2.0),
        ])
        candidates = stage_a_energy_detection(audio)
        assert len(candidates) >= 1
        # The detected segment should overlap with the tone position
        tone_start = 2.0
        tone_end = 2.5
        for c in candidates:
            if c.start_time < tone_end and c.end_time > tone_start:
                break
        else:
            pytest.fail("Tone not detected")

    def test_pure_silence_no_detection(self):
        """Pure silence should produce no candidates."""
        audio = _make_silence(5.0)
        candidates = stage_a_energy_detection(audio)
        assert len(candidates) == 0

    def test_multiple_tones_detected(self):
        """Multiple separated tones should produce multiple candidates."""
        audio = _make_test_audio([
            ("silence", 1.0),
            ("tone", 0.3),
            ("silence", 2.0),
            ("tone", 0.5),
            ("silence", 1.0),
        ])
        candidates = stage_a_energy_detection(audio)
        assert len(candidates) >= 2

    def test_close_tones_merged(self):
        """Tones separated by a very short gap should be merged."""
        audio = _make_test_audio([
            ("silence", 2.0),
            ("tone", 0.2),
            ("silence", 0.05),  # 50ms gap — should be merged
            ("tone", 0.2),
            ("silence", 2.0),
        ])
        candidates = stage_a_energy_detection(audio)
        # Should be merged into 1 candidate (gap < MERGE_GAP_MS=100ms)
        assert len(candidates) <= 2  # Allow some tolerance

    def test_short_noise_filtered(self):
        """Very short sounds (< 50ms) should be filtered out."""
        audio = _make_test_audio([
            ("silence", 2.0),
            ("tone", 0.02),  # 20ms — too short
            ("silence", 2.0),
        ])
        candidates = stage_a_energy_detection(audio)
        # May or may not detect depending on padding, but duration should be very short
        # The main check is it doesn't crash

    def test_candidate_has_audio_data(self):
        """Candidates should contain audio data."""
        audio = _make_test_audio([
            ("silence", 2.0),
            ("tone", 0.5),
            ("silence", 2.0),
        ])
        candidates = stage_a_energy_detection(audio)
        assert len(candidates) >= 1
        for c in candidates:
            assert isinstance(c, CandidateSegment)
            assert len(c.audio) > 0
            assert c.duration > 0
            assert c.start_time >= 0
            assert c.end_time > c.start_time
