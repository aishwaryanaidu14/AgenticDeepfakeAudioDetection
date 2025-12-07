# Agentic Audio Manipulation Detection

**Agentic Audio Manipulation Detection** is a multi-agent AI system designed to detect fake or manipulated speech using a structured, auditable reasoning pipeline.

## Overview

Instead of relying on a single black-box model, this system decomposes the problem into specialized agents for ingestion, perception (ASR + diarization), forensic analysis, claim extraction, web-based verification, source reliability assessment, and final consistency scoring.

These agents communicate through a shared blackboard state and are orchestrated using **LangGraph**, enabling transparent decision-making and modular extensibility. The output is a probabilistic authenticity score (`P(fake)`) along with a human-interpretable explanation and visual forensic dashboard, making the system suitable for research, demonstrations, and explainable AI workflows.

## System Pipeline

The system processes audio through a sequential multi-agent workflow.

![Agentic Audio Pipeline Diagram](images/pipeline.png)

## Core Agents

The system is composed of the following specialized agents:

### 1. Ingestion Agent
Responsible for the initial loading and technical assessment of the file.
* Loads audio metadata.
* Extracts sample rate and duration.

### 2. Perception Agent
Handles the "listening" and transcription phase.
* Performs Automatic Speech Recognition (ASR).
* Executes Speaker Diarization to separate voices.
* Generates a transcript mapped to specific speakers.

### 3. Forensics Agent
Analyzes the raw audio signal for technical anomalies.
* Calculates MFCC statistics.
* Analyzes spectral flatness and pitch consistency.
* Generates an audio anomaly score.

### 4. Claim Extraction Agent
Parses the transcript to understand the semantic context.
* Identifies Who, What, and When.
* Extracts the claimed identity of the speaker.
* Formulates search queries for verification.

### 5. Evidence Retrieval Agent
Connects to external knowledge bases to verify claims.
* Performs web searches (via SerpAPI).
* Retrieves supporting sources.
* Retrieves contradicting sources.

### 6. Source Reliability Agent
Evaluates the quality of the external evidence found.
* Assigns domain trust levels.
* Performs cross-source checks.
* Manages the verification cache.

### 7. Consistency & Scoring Agent
The final decision-maker that synthesizes all data.
* Fuses signals from Forensics, Claims, and Reliability agents.
* Computes the final `P(fake)` probability.
* Generates a natural language explanation.
* Renders the final audit report.

## Output

The system generates a comprehensive report containing:
* **P(fake) Probability:** A numerical score indicating the likelihood of manipulation.
* **Human-readable Reason:** A text explanation of why the score was given.
* **Forensic Flags:** Specific technical anomalies detected in the audio.
* **Evidence Links:** URLs to external sources that support or contradict the speech content.