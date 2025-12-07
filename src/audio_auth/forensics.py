"""
Simple audio forensic heuristics.
"""

from __future__ import annotations

from typing import Dict, Tuple

import librosa
import numpy as np


def compute_forensic_flags(path: str) -> Tuple[Dict[str, object], float]:
    """
    Compute basic forensic features: MFCC mean, spectral flatness mean, pitch stats.

    Returns:
        (feature_dict, anomaly_score)
    """
    y, sr = librosa.load(path, sr=16000)
    mfcc = librosa.feature.mfcc(y=y, sr=sr)
    flat = librosa.feature.spectral_flatness(y=y, sr=sr)

    try:
        pitch = librosa.yin(y, fmin=50, fmax=500)
        pm = float(np.nanmean(pitch))
        ps = float(np.nanstd(pitch))
    except Exception:
        pm, ps = None, None

    anomaly = float(np.mean(flat))

    flags = {
        "mfcc_mean": np.mean(mfcc, axis=1).tolist(),
        "spec_flatness_mean": float(np.mean(flat)),
        "pitch_mean": pm,
        "pitch_sd": ps,
    }

    return flags, anomaly
