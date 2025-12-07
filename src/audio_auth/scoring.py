"""
Fusion of evidence, speaker similarity and forensic anomaly into a fake score.
"""

from __future__ import annotations

import math
from typing import List, Dict, Any

import numpy as np


def fuse_scores(evidence_score: float, speaker_sim: float, anomaly: float) -> float:
    """
    Fuse evidence, speaker similarity and anomaly into a probability that the audio is fake.

    Args:
        evidence_score: Average credibility/evidence score (0..1).
        speaker_sim: Speaker similarity between enrolled reference and test (0..1).
        anomaly: Forensic anomaly metric (0..1 or unbounded, depending on feature).

    Returns:
        Probability in [0, 1] that the audio is fake.
    """
    w_e, w_s, w_a = 0.5, 0.3, 0.2
    raw = w_e * (1 - evidence_score) + w_s * (1 - speaker_sim) + w_a * anomaly
    return float(1 / (1 + math.exp(-8 * (raw - 0.5))))


def make_report(
    transcript: str,
    claims: List[Dict[str, Any]],
    evidence_results: List[List[Dict[str, Any]]],
    forensic_results: List[tuple[Dict[str, Any], float]],
    speaker_sim: float,
) -> Dict[str, Any]:
    """
    Build a structured report dictionary summarizing the analysis.

    Args:
        transcript: Transcript text.
        claims: List of claim dicts.
        evidence_results: List of evidence lists, one per claim.
        forensic_results: List of (flags, anomaly) per file.
        speaker_sim: Speaker similarity between enrolled and test audio.

    Returns:
        Dict with keys: transcript, claims, evidence, forensic, speaker_similarity, P_fake
    """
    if claims and evidence_results:
        avg_ev = float(
            np.mean([group[0]["score"] if group else 0.0 for group in evidence_results])
        )
    else:
        avg_ev = 0.0

    anomaly = max([a for _, a in forensic_results]) if forensic_results else 0.0
    p_fake = fuse_scores(avg_ev, speaker_sim, anomaly)

    return {
        "transcript": transcript,
        "claims": claims,
        "evidence": evidence_results,
        "forensic": forensic_results,
        "speaker_similarity": speaker_sim,
        "P_fake": p_fake,
    }
