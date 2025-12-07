"""
Speaker embedding utilities for voice similarity comparison.
"""

from __future__ import annotations
from pathlib import Path
from typing import Union

import librosa
import numpy as np
from resemblyzer import VoiceEncoder


_encoder = VoiceEncoder()


def embed_audio_segment(
    wav_or_path: Union[str, Path, np.ndarray], sr: int = 16000
) -> np.ndarray:
    """
    Compute a speaker embedding for an audio clip.

    Args:
        wav_or_path: Either a path to an audio file or a waveform array.
        sr: Target sample rate if loading from file.

    Returns:
        Embedding vector (1D np.ndarray).
    """
    if isinstance(wav_or_path, (str, Path)):
        wav, _ = librosa.load(str(wav_or_path), sr=sr)
    else:
        wav = wav_or_path
    return _encoder.embed_utterance(wav)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.
    """
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)
