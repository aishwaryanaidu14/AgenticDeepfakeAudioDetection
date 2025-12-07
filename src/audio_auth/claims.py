"""
Claim extraction from transcript+context using a Groq-hosted LLM.
"""

from __future__ import annotations

import json
from typing import List, Dict, Any

from groq import Groq

from .config import get_groq_api_key


def get_groq_client() -> Groq:
    """Return a Groq client shared by this module."""
    api_key = get_groq_api_key()
    return Groq(api_key=api_key)


def extract_claims_with_llm(
    transcript: str,
    context: str,
    client: Groq | None = None,
    max_tokens: int = 512,
) -> List[Dict[str, Any]]:
    """
    Extract claims from a transcript using an LLM.

    The model is asked to return a JSON array of claims, with fields:
    - who
    - what
    - where
    - when
    - claimed_identity
    - original_sentence
    - search_query

    Args:
        transcript: Full speech transcript.
        context: Extra contextual information about the speaker/situation.
        client: Optional pre-initialized Groq client.
        max_tokens: Max tokens for the completion (not strictly enforced here).

    Returns:
        List of claim dicts. On failure, returns a single fallback claim.
    """
    if client is None:
        client = get_groq_client()

    prompt = f"""
You are a precise information extraction agent.
You are given the transcript of an audio and a context.
Using the context as needed, extract all explicit claims from the transcript.

For each claim, identify:
- who
- what
- where
- when
- claimed_identity
- original_sentence
- search_query

Rules for search_query:
- It should be a precise query to fact-check the claim (include speaker identity,
  location, timing, etc. if relevant).
- If the information is private, subjective, or not something to be fact checked
  online, set search_query to "Private".

If the context says a famous person is speaking, populate 'who' and
'claimed_identity' fields with that name where appropriate.

Return ONLY a JSON array.
Transcript:
{transcript}

Context:
{context}
"""

    completion = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
    )
    txt = completion.choices[0].message.content

    try:
        parsed = json.loads(txt)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass

    # Fallback: single generic claim
    return [{"id": "c1", "text": transcript, "search_query": "Private"}]
