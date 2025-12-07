"""
Diarization pipeline using WebRTC VAD + Resemblyzer embeddings +
Agglomerative clustering.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from itertools import groupby
from typing import List, Tuple

import librosa
import numpy as np
import webrtcvad
from sklearn.cluster import AgglomerativeClustering
from resemblyzer import VoiceEncoder

from .audio_io import float_to_pcm16_bytes


@dataclass
class SpeechSegment:
    start: float
    end: float
    speaker: str


Frame = collections.namedtuple("Frame", ["bytes", "timestamp", "duration"])


def frame_generator(
    frame_duration_ms: int, audio_bytes: bytes, sample_rate: int
) -> List[Frame]:
    """
    Generate audio frames of fixed duration from PCM bytes.
    """
    n = int(sample_rate * (frame_duration_ms / 1000.0) * 2)  # 2 bytes per sample
    offset = 0
    timestamp = 0.0
    duration = float(n) / (2 * sample_rate)

    frames: list[Frame] = []
    while offset + n <= len(audio_bytes):
        frames.append(Frame(audio_bytes[offset : offset + n], timestamp, duration))
        timestamp += duration
        offset += n

    return frames


def vad_collector(
    sample_rate: int,
    frame_duration_ms: int,
    padding_duration_ms: int,
    vad: webrtcvad.Vad,
    frames: list[Frame],
) -> List[Tuple[float, float]]:
    """
    Collect speech segments using WebRTC VAD, returning list of (start_s, end_s).

    Implementation follows the standard WebRTC VAD example approach.
    """
    num_padding_frames = int(padding_duration_ms / frame_duration_ms)
    ring_buffer = collections.deque(maxlen=num_padding_frames)
    triggered = False

    segments: list[Tuple[float, float]] = []
    start_time: float | None = None

    for frame in frames:
        is_speech = vad.is_speech(frame.bytes, sample_rate)

        if not triggered:
            ring_buffer.append((frame, is_speech))
            num_voiced = len([f for f, speech in ring_buffer if speech])
            if num_voiced > 0.9 * ring_buffer.maxlen:
                triggered = True
                start_time = ring_buffer[0][0].timestamp
                ring_buffer.clear()
        else:
            ring_buffer.append((frame, is_speech))
            num_unvoiced = len([f for f, speech in ring_buffer if not speech])
            if num_unvoiced > 0.9 * ring_buffer.maxlen:
                end_time = frame.timestamp + frame.duration
                if start_time is not None:
                    segments.append((start_time, end_time))
                triggered = False
                ring_buffer.clear()
                start_time = None

    if triggered and start_time is not None and frames:
        end_time = frames[-1].timestamp + frames[-1].duration
        segments.append((start_time, end_time))

    return segments


_encoder = VoiceEncoder()  # shared encoder instance


def vad_segments_webrtc(
    audio_path: str,
    sample_rate: int = 16000,
    frame_duration_ms: int = 30,
    padding_duration_ms: int = 300,
    vad_mode: int = 3,
) -> List[Tuple[float, float]]:
    """
    Compute VAD-based speech segments using WebRTC.

    Args:
        audio_path: Path to input audio.
        sample_rate: Target sample rate (Hz).
        frame_duration_ms: Frame size in ms.
        padding_duration_ms: Padding window size in ms used by VAD algorithm.
        vad_mode: 0 (permissive) .. 3 (aggressive).

    Returns:
        List of (start_s, end_s) segments.
    """
    y, sr = librosa.load(audio_path, sr=sample_rate, mono=True)
    if len(y) == 0:
        return []

    audio_bytes = float_to_pcm16_bytes(y)
    vad = webrtcvad.Vad(vad_mode)
    frames = frame_generator(frame_duration_ms, audio_bytes, sample_rate)
    raw_segments = vad_collector(
        sample_rate, frame_duration_ms, padding_duration_ms, vad, frames
    )

    # Merge segments with small gaps
    merged: list[Tuple[float, float]] = []
    if raw_segments:
        cur_s, cur_e = raw_segments[0]
        for s, e in raw_segments[1:]:
            if s - cur_e <= 0.2:  # merge <= 200ms gaps
                cur_e = e
            else:
                merged.append((cur_s, cur_e))
                cur_s, cur_e = s, e
        merged.append((cur_s, cur_e))
    return merged


def _load_segment_wave(
    audio_path: str, start_s: float, end_s: float, sr: int = 16000
) -> np.ndarray:
    y, _ = librosa.load(
        audio_path,
        sr=sr,
        mono=True,
        offset=float(start_s),
        duration=float(max(0.001, end_s - start_s)),
    )
    return y


def compute_segment_embeddings(
    audio_path: str, segments: List[Tuple[float, float]], sr: int = 16000
) -> tuple[np.ndarray, List[Tuple[float, float]]]:
    """
    Compute speaker embeddings for each VAD segment.

    Returns:
        (embeddings, times), where embeddings.shape == (num_segments, 512)
    """
    embeds: list[np.ndarray] = []
    times: list[Tuple[float, float]] = []

    for s, e in segments:
        y = _load_segment_wave(audio_path, s, e, sr=sr)
        if len(y) < 1600:  # ~0.1s
            pad_len = int(sr * 0.1) - len(y)
            if pad_len > 0:
                y = np.pad(y, (0, pad_len), mode="constant")

        emb = _encoder.embed_utterance(y)
        embeds.append(emb)
        times.append((s, e))

    if not embeds:
        return np.zeros((0, 512)), []
    return np.vstack(embeds), times


def cluster_and_make_diar(
    embs: np.ndarray, times: List[Tuple[float, float]], n_speakers: int | None = None
) -> List[SpeechSegment]:
    """
    Cluster embeddings into speakers and produce merged diarization segments.
    """
    if embs.shape[0] == 0:
        return []

    if n_speakers is None:
        # Simple heuristic: default to 2 speakers if unknown.
        n_speakers = 2

    model = AgglomerativeClustering(
        n_clusters=n_speakers, affinity="cosine", linkage="average"
    )
    labels = model.fit_predict(embs)

    merged: list[SpeechSegment] = []
    for label, group in groupby(zip(times, labels), key=lambda x: x[1]):
        group_list = list(group)
        start = group_list[0][0][0]
        end = group_list[-1][0][1]
        merged.append(
            SpeechSegment(start=float(start), end=float(end), speaker=f"spk{int(label)+1}")
        )

    merged.sort(key=lambda s: s.start)
    return merged


def run_diarization_webrtc_resemblyzer(
    audio_path: str, n_speakers: int | None = None
) -> List[SpeechSegment]:
    """
    High-level driver: VAD -> embeddings -> clustering -> diarization segments.
    """
    segs = vad_segments_webrtc(audio_path)
    if not segs:
        return []
    embs, times = compute_segment_embeddings(audio_path, segs)
    return cluster_and_make_diar(embs, times, n_speakers=n_speakers)
