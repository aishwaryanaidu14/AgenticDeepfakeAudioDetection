"""
Global configuration and environment helpers for the audio_auth package.
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Optional

# -------- Paths / constants --------

# Default audio path u
DEFAULT_AUDIO_PATH = "sample_audio.wav"

# Default local LLaMA/Mistral model path (if you use llama.cpp locally)
DEFAULT_LLAMA_MODEL_PATH_LOCAL = "./mistral-7b-instruct.Q4_K_M.gguf"

# Speaker verification default threshold
DEFAULT_SPEAKER_SIM_THRESHOLD: float = 0.75


# -------- API keys / environment helpers --------

def get_groq_api_key() -> str:
    """
    Returns the GROQ_API_KEY from environment.

    Raises:
        RuntimeError: If GROQ_API_KEY is not set.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Please export it in your environment."
        )
    return api_key


def get_serpapi_api_key() -> Optional[str]:
    """Return SERPAPI_API_KEY if available, else None."""
    return os.environ.get("SERPAPI_API_KEY")


def is_colab() -> bool:
    """Detect if running inside Google Colab."""
    return "COLAB_GPU" in os.environ or "COLAB_RELEASE_TAG" in os.environ


def get_llama_model_path() -> Path:
    """
    Returns the path where the GGUF model should be located.
    Prefers Colab path if detected.
    """
    return Path(DEFAULT_LLAMA_MODEL_PATH_LOCAL)
