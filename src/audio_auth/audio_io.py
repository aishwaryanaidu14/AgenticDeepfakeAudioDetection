"""
Audio I/O utilities: loading, conversions, and simple helpers.
"""

from __future__ import annotations
from pathlib import Path
from typing import Tuple

import numpy as np
import librosa


def load_audio(path: str | Path, sr: int = 16000) -> tuple[np.ndarray, int]:
    """
    Load audio file as mono float32 waveform.

    Args:
        path: Path to audio file.
        sr: Target sample rate.

    Returns:
        (waveform, sample_rate)
    """
    y, sr_out = librosa.load(str(path), sr=sr)
    return y, sr_out


def float_to_pcm16_bytes(y: np.ndarray) -> bytes:
    """
    Convert float32 mono audio [-1, 1] to 16-bit PCM bytes.

    Args:
        y: Waveform samples in [-1, 1].

    Returns:
        Bytes in 16-bit PCM format.
    """
    y16 = np.clip(y * 32767, -32768, 32767).astype(np.int16)
    return y16.tobytes()
