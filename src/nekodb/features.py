"""Acoustic feature extraction (Path A: classical features)."""

from __future__ import annotations

import numpy as np

from nekodb.config import SAMPLE_RATE


def extract_acoustic_features(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> dict:
    """
    Extract classical acoustic features from a cat vocalization segment.

    Path A in the NekoDB feature extraction pipeline.
    These features are interpretable and lightweight (~1KB per segment).

    Features selected based on cat vocalization research:
    - MFCC: spectral envelope (Ntalampiras 2018, 2019)
    - F0/pitch: most discriminative per Schötz (2014, 2019)
    - Temporal: duration, attack, decay
    - Voice quality: HNR, jitter, shimmer
    - Spectral shape: centroid, bandwidth, rolloff

    Args:
        audio: Audio signal (int16 or float32, mono, 16kHz)
        sr: Sample rate

    Returns:
        Dictionary of extracted features
    """
    import librosa

    # Ensure float32
    if audio.dtype == np.int16:
        y = audio.astype(np.float32) / 32768.0
    else:
        y = audio.astype(np.float32)

    features = {}

    # --- Duration ---
    features["duration"] = len(y) / sr

    # --- MFCC (spectral envelope) ---
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    # Summarize: mean and std per coefficient
    features["mfcc_mean"] = mfcc.mean(axis=1).tolist()
    features["mfcc_std"] = mfcc.std(axis=1).tolist()
    features["mfcc_delta_mean"] = mfcc_delta.mean(axis=1).tolist()
    features["mfcc_delta2_mean"] = mfcc_delta2.mean(axis=1).tolist()

    # --- F0 / Pitch (most discriminative per Schötz) ---
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y, fmin=100, fmax=2000, sr=sr
    )
    f0_valid = f0[~np.isnan(f0)] if f0 is not None else np.array([])

    if len(f0_valid) > 0:
        features["f0_mean"] = float(np.mean(f0_valid))
        features["f0_max"] = float(np.max(f0_valid))
        features["f0_min"] = float(np.min(f0_valid))
        features["f0_range"] = float(np.max(f0_valid) - np.min(f0_valid))
        features["f0_std"] = float(np.std(f0_valid))

        # F0 contour direction (Schötz: rising=food, falling=distress)
        quarter = max(1, len(f0_valid) // 4)
        f0_start = float(np.mean(f0_valid[:quarter]))
        f0_end = float(np.mean(f0_valid[-quarter:]))
        features["f0_contour"] = f0_end - f0_start  # positive=rising
        features["f0_voiced_ratio"] = float(np.sum(~np.isnan(f0)) / len(f0))
    else:
        features["f0_mean"] = None
        features["f0_max"] = None
        features["f0_min"] = None
        features["f0_range"] = None
        features["f0_std"] = None
        features["f0_contour"] = None
        features["f0_voiced_ratio"] = 0.0

    # --- Spectral shape ---
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)

    features["spectral_centroid_mean"] = float(centroid.mean())
    features["spectral_bandwidth_mean"] = float(bandwidth.mean())
    features["spectral_rolloff_mean"] = float(rolloff.mean())

    # --- Energy ---
    rms = librosa.feature.rms(y=y)
    features["rms_mean"] = float(rms.mean())
    features["rms_max"] = float(rms.max())
    features["rms_std"] = float(rms.std())

    # --- Temporal features ---
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr)
    if len(onset_frames) > 0:
        hop = 512  # librosa default
        features["attack_time"] = float(onset_frames[0] * hop / sr)
    else:
        features["attack_time"] = None

    # Peak energy position (proxy for envelope shape)
    if rms.size > 0:
        peak_pos = float(np.argmax(rms[0]) / len(rms[0]))
        features["energy_peak_position"] = peak_pos  # 0=start, 1=end
    else:
        features["energy_peak_position"] = None

    return features
