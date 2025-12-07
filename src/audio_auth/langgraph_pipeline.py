"""
graph_pipeline.py

LangGraph-based multi-agent orchestrator for audio manipulation detection.

Agentic roles:
- Ingestion Agent:            Accepts an audio file path; loads basic metadata.
- Perception Agent:           Runs ASR to obtain transcript.
- Claim Extraction Agent:     Normalizes what the audio is "claiming".
- Evidence Retrieval Agent:   Queries the web for each claim; gathers evidence.
- Source Reliability Agent:   Applies simple heuristics about sources.
- Forensics Agent:            Lightweight audio forensics
- Consistency & Scoring Agent:Aggregates signals into P(manipulated) and an explanation.
"""

from __future__ import annotations

from typing import TypedDict, Any, List, Dict

from langgraph.graph import StateGraph, END

from .audio_io import load_audio
from .asr import run_asr
from .claims import extract_claims_with_llm
from .verification import retrieve_evidence, CLAIM_VERIFICATIONS
from .forensics import compute_forensic_flags
from .speaker import embed_audio_segment, cosine_similarity  # imported for future use
from .scoring import make_report
from .ui_report import render_report
from .diarization import run_diarization_webrtc_resemblyzer


# ---------------------------------------------------------------------------
# 1. Shared Agent State
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    """
    Shared blackboard for the multi-agent pipeline (audio-only version).
    """

    # INPUT
    audio_source: str          # Path to the input audio file
    context: str               # High-level narrative context: who/what/where/when

    # PERCEPTION
    audio_wav: Any             # For now, this is just the path; metadata stored separately
    transcript: str            # ASR transcript
    speakers: List[str]        # Placeholder for diarization / speaker tags
    diarization: List[Dict[str, Any]] 

    # SEMANTIC & EVIDENCE LAYER
    claims: List[Dict[str, Any]]                 # Normalized claims
    evidence: List[List[Dict[str, Any]]]         # Web evidence per claim
    source_reliability: Dict[str, Any]           # Heuristics about sources

    # FORENSICS
    biometrics: Dict[str, Any]                   # Forensic / biometric cues

    # FINAL OUTPUT
    final_score: float                           # P(manipulated / fake)
    explanation: str                             # Short rationale


# ---------------------------------------------------------------------------
# 2. Agent Nodes
# ---------------------------------------------------------------------------

def ingestion_agent(state: AgentState) -> Dict[str, Any]:
    """
    Ingestion Agent:
    - Takes an audio file path.
    - Uses `load_audio` to obtain waveform + sample rate.
    - Stores lightweight metadata in the state (duration, sample_rate),
    """
    print("--- [Ingestion Agent] ---")
    audio_source = state["audio_source"]
    try:
        y, sr = load_audio(audio_source)
        duration_sec = len(y) / float(sr) if sr > 0 else 0.0
        ingestion_metadata = {
            "sample_rate": sr,
            "duration_sec": duration_sec,
        }
    except Exception as exc:
        print(f"[Ingestion Agent] Failed to load audio: {exc}")
        ingestion_metadata = {
            "sample_rate": None,
            "duration_sec": None,
            "error": str(exc),
        }

    return {
        "audio_wav": audio_source,
        "ingestion_metadata": ingestion_metadata,
    }


def perception_agent(state: AgentState) -> Dict[str, Any]:
    """
    Perception Agent:
    - Runs ASR on the audio to get the transcript.
    - Runs speaker diarization to segment by speaker.

    This agent now fully represents "audio understanding".
    """
    print("--- [Perception Agent] ---")
    audio_wav = state["audio_wav"]

    # --- ASR ---
    transcript, _ = run_asr(audio_wav)

    # --- DIARIZATION (NEW, STORED IN STATE ONLY) ---
    try:
        diarization_segments = run_diarization_webrtc_resemblyzer(audio_wav)
        print("Diarization segments:", diarization_segments)
    except Exception as exc:
        print(f"[Perception Agent] Diarization failed: {exc}")
        diarization_segments = []

    speakers = [seg["speaker"] for seg in diarization_segments] if diarization_segments else ["Speaker_A"]

    return {
        "transcript": transcript,
        "speakers": speakers,
        "diarization": diarization_segments,   
    }


def forensics_agent(state: AgentState) -> Dict[str, Any]:
    """
    Forensics Agent:
    - Audio manipulation cues.
    - Currently uses `compute_forensic_flags` to compute simple features
      (MFCC stats, spectral flatness, pitch stats) and an anomaly score.
    """
    print("--- [Forensics Agent] ---")
    audio_wav = state["audio_wav"]

    flags, anomaly = compute_forensic_flags(audio_wav)

    biometrics = {
        "audio_forensics": flags,
        "anomaly_score": anomaly,
    }

    return {"biometrics": biometrics}


def claim_extraction_agent(state: AgentState) -> Dict[str, Any]:
    """
    Claim Extraction Agent:
    - Takes the transcript + context.
    - Produces normalized claims with 'search_query' fields where applicable.
    """
    print("--- [Claim Extraction Agent] ---")
    transcript = state["transcript"]
    context = state["context"]

    claims = extract_claims_with_llm(transcript, context)
    print("Extracted claims:", claims)

    return {"claims": claims}


def evidence_retrieval_agent(state: AgentState) -> Dict[str, Any]:
    """
    Evidence Retrieval Agent:
    - For each claim with a non-private 'search_query', retrieves web evidence.
    """
    print("--- [Evidence Retrieval Agent] ---")
    claims = state["claims"]

    evidence_results: List[List[Dict[str, Any]]] = []
    for claim in claims:
        search_query = (claim.get("search_query") or "").strip()
        if not search_query or search_query.lower() == "private":
            # Private or non-fact-checkable claims are skipped
            continue
        evidence_results.append(retrieve_evidence(search_query))

    print("Evidence results:", evidence_results)
    return {"evidence": evidence_results}


def source_reliability_agent(state: AgentState) -> Dict[str, Any]:
    """
    Source Reliability Agent:
    - Looks at accumulated claim verification info.
    - Calls an existing function to keep this agent non-empty.
    - Stores a lightweight reliability map and a debug snapshot.

    Note: The reliability info is currently not used to alter scoring,
    but is kept in the state for inspection and future extensions.
    """
    print("--- [Source Reliability Agent] ---")
    audio_wav = state["audio_wav"]

    try:
        flags_dbg, anomaly_dbg = compute_forensic_flags(audio_wav)
        diagnostic_forensics = {
            "flags_dbg": flags_dbg,
            "anomaly_dbg": anomaly_dbg,
        }
    except Exception as exc:
        diagnostic_forensics = {"error": str(exc)}

    # Very simple, static reliability heuristic (placeholder).
    reliability_map = {
        "wikipedia": "high_trust",
        "gov": "high_trust",
        "edu": "high_trust",
        "reddit.com": "low_trust",
    }

    source_reliability = {
        "reliability_map": reliability_map,
        "diagnostic_forensics": diagnostic_forensics,
        "raw_claim_verifications": CLAIM_VERIFICATIONS,
    }

    return {"source_reliability": source_reliability}


def scoring_agent(state: AgentState) -> Dict[str, Any]:
    """
    Consistency & Scoring Agent:
    - Has access to transcript, claims, evidence, and (audio) forensics.
    - Uses `make_report` to compute P(fake) and build a report dict.
    - Renders an HTML evidence report for interactive inspection.
    """
    print("--- [Consistency & Scoring Agent] ---")

    transcript = state["transcript"]
    claims = state.get("claims", [])
    evidence = state.get("evidence", [])
    audio_wav = state["audio_wav"]

    speaker_sim = 0.0

    flags, anomaly = compute_forensic_flags(audio_wav)
    forensic_results = [(flags, anomaly)]

    report = make_report(transcript, claims, evidence, forensic_results, speaker_sim)

    # Visual evidence view (if in a notebook / IPython env)
    render_report(transcript, evidence)

    final_score = float(report["P_fake"])
    explanation = (
        "Manipulation probability estimated from claim verification signals and "
        "lightweight audio forensic cues."
    )

    return {
        "final_score": final_score,
        "explanation": explanation,
    }


# ---------------------------------------------------------------------------
# 3. LangGraph Orchestrator
# ---------------------------------------------------------------------------

def build_workflow() -> StateGraph:
    """
    Construct the LangGraph StateGraph wiring agents in a linear pipeline:

    Ingestion → Perception → Forensics → Claims → Evidence → SourceReliability → Scoring
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("ingestion_agent", ingestion_agent)
    workflow.add_node("perception_agent", perception_agent)
    workflow.add_node("forensics_agent", forensics_agent)
    workflow.add_node("claim_extraction_agent", claim_extraction_agent)
    workflow.add_node("evidence_retrieval_agent", evidence_retrieval_agent)
    workflow.add_node("source_reliability_agent", source_reliability_agent)
    workflow.add_node("scoring_agent", scoring_agent)

    workflow.set_entry_point("ingestion_agent")
    workflow.add_edge("ingestion_agent", "perception_agent")
    workflow.add_edge("perception_agent", "forensics_agent")
    workflow.add_edge("forensics_agent", "claim_extraction_agent")
    workflow.add_edge("claim_extraction_agent", "evidence_retrieval_agent")
    workflow.add_edge("evidence_retrieval_agent", "source_reliability_agent")
    workflow.add_edge("source_reliability_agent", "scoring_agent")
    workflow.add_edge("scoring_agent", END)

    return workflow


def run_graph_pipeline(audio_source: str, context: str) -> AgentState:
    """
    High-level entrypoint for the agentic audio pipeline.

    Args:
        audio_source: Path to the input audio file.
        context: Description of what the audio is supposed to be
                 (speaker identity, event, etc.).

    Returns:
        Final AgentState, containing:
        - final_score: P(manipulated / fake)
        - explanation: textual rationale
    """
    workflow = build_workflow()
    app = workflow.compile()

    initial_state: AgentState = {
        "audio_source": audio_source,
        "context": context,
        "audio_wav": None,
        "transcript": "",
        "diarization": [],
        "speakers": [],
        "claims": [],
        "evidence": [],
        "source_reliability": {},
        "biometrics": {},
        "final_score": 0.0,
        "explanation": "",
    }

    print("=== Starting Agentic Audio Manipulation-Detection Pipeline ===")
    result: AgentState = app.invoke(initial_state)

    print("\n=== FINAL REPORT ===")
    print(f"Probability of manipulation (P(fake)): {result['final_score']:.3f}")
    print(f"Explanation: {result['explanation']}")
    print("Low-level claim verification cache (CLAIM_VERIFICATIONS):")
    print(CLAIM_VERIFICATIONS)

    return result


if __name__ == "__main__":
    # Example: run on a single audio file
    run_graph_pipeline(
        audio_source="deepfake-audio.mp3",
        context="This audio claims that XYZ is speaking.",
    )
