"""
Automatic Speech Recognition (ASR) using Groq's Whisper models.
"""

from __future__ import annotations
from pathlib import Path
from typing import Tuple, Any

from groq import Groq

from .config import get_groq_api_key


def get_groq_client() -> Groq:
    """Create and return a Groq client using GROQ_API_KEY from env."""
    api_key = get_groq_api_key()
    return Groq(api_key=api_key)


def run_asr(
    audio_path: str | Path,
    model: str = "whisper-large-v3",
    client: Groq | None = None,
) -> Tuple[str, Any]:
    """
    Run ASR on an audio file via Groq Whisper.

    Args:
        audio_path: Path to audio file.
        model: Groq Whisper model identifier.
        client: Optional pre-initialized Groq client.

    Returns:
        transcript_str, raw_response
    """
    if client is None:
        client = get_groq_client()

    audio_path = Path(audio_path)
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    # The Groq SDK expects (filename, bytes, mime_type)
    audio_file = (audio_path.name, audio_bytes, "audio/wav")

    response = client.audio.transcriptions.create(model=model, file=audio_file)

    # Try multiple ways to extract text
    transcript = getattr(response, "text", None)
    if transcript:
        return transcript, response

    transcript = getattr(response, "transcript", None)
    if transcript:
        return transcript, response

    for attr in ("data", "result", "response"):
        obj = getattr(response, attr, None)
        if isinstance(obj, dict):
            if "text" in obj:
                return obj["text"], response
            if "transcript" in obj:
                return obj["transcript"], response

    # Try dict-like
    try:
        as_dict = response.to_dict()
        if "text" in as_dict:
            return as_dict["text"], response
        if "transcript" in as_dict:
            return as_dict["transcript"], response
    except Exception:
        pass

    # Last resort
    print("Warning: could not find transcript attribute on Groq response object.")
    try:
        text_fallback = str(response)
    except Exception:
        text_fallback = ""

    return text_fallback, response
