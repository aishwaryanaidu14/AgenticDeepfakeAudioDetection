"""
Claim verification: combine web search + Groq-based verifier.
"""

from __future__ import annotations

import json
from typing import Dict, List, Any

import requests
from sentence_transformers import SentenceTransformer, util

from .config import get_groq_api_key
from .web_search import web_search_serpapi
from groq import Groq

# Public state for inspection
CLAIM_VERIFICATIONS: dict[str, Any] = {}

# Optional local corpus for semantic search (if you choose to use it)
corpus_embeddings = None
corpus_docs: list[dict[str, Any]] = []

# Sentence transformer for local retrieval (if corpus is configured)
_embed_model: SentenceTransformer | None = None


def get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        # You can change model name as needed
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embed_model


def get_groq_client() -> Groq:
    api_key = get_groq_api_key()
    return Groq(api_key=api_key)


def _call_groq_model(prompt: str, max_tokens: int = 512) -> Any:
    """
    Call Groq chat model.

    Returns:
        Parsed JSON (if possible) or raw text.
    """
    client = get_groq_client()
    completion = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
    )
    txt = completion.choices[0].message.content
    try:
        return json.loads(txt)
    except Exception:
        return txt


def verify_claim_with_groq(
    claim_text: str, snippets: List[Dict[str, str]], max_tokens: int = 512
) -> Dict[str, Any]:
    """
    Ask Groq LLM to evaluate a claim against web snippets.

    Returns:
        Dict with 'overall', 'items', and 'raw_model_text' or an 'error'.
    """
    s_lines: list[str] = []
    if not snippets:
        s_lines.append("No web snippets were retrieved for this claim.")
    else:
        for i, s in enumerate(snippets, 1):
            s_lines.append(
                f"{i}. URL: {s.get('url')} Title: {s.get('title')} Snippet: {s.get('snippet')}"
            )

    prompt = (
        "You are a careful verifier. For the CLAIM below, read the provided web snippets (excerpts) and for "
        "each snippet say whether it SUPPORTS the claim, CONTRADICTS it, or is UNRELATED. For each snippet "
        "give a short rationale and a confidence score between 0.0 and 1.0. "
        "Then provide an OVERALL verdict (SUPPORTED / CONTRADICTED / INSUFFICIENT), "
        "an overall confidence (0.0-1.0), and a one-sentence rationale.\n"
        "Also estimate source_reliability between 0.0 and 1.0, reflecting trustworthiness of the evidence. "
        "Use source_reliability when forming the overall verdict. For example, high-trust sources should carry "
        "more weight.\n"
        "In overall.source_details, write '<name of source>:<trust_level>' where trust_level is one of "
        "'high trust', 'medium trust', 'low trust'. This must be consistent with source_reliability.\n"
        "Return ONLY a JSON object with fields 'overall' and 'items'. Example:\n"
        '{"overall": {"verdict":"SUPPORTED", "confidence":0.85, "explain":"...", '
        '"source_reliability":0.7, "source_details":"Wikipedia:high trust"}, '
        '"items": [{"url":"...","verdict":"SUPPORT","confidence":0.9,"explain":"..."}]}\n\n'
        f"CLAIM: {claim_text}\n"
        "WEB SNIPPETS:\n" + "\n".join(s_lines) + "\n"
        "Respond with JSON only."
    )

    try:
        model_out = _call_groq_model(prompt, max_tokens=max_tokens)
    except Exception as exc:
        return {"error": f"Groq call failed: {exc}", "raw_model_text": ""}

    if isinstance(model_out, (dict, list)):
        text = json.dumps(model_out)
    else:
        text = str(model_out)

    parsed: Dict[str, Any] | None = None
    try:
        parsed = json.loads(text)
    except Exception:
        # attempt to strip to first JSON object/array
        s = text
        starts = [i for i in (s.find("{"), s.find("[")) if i != -1]
        if starts:
            start = min(starts)
            ends = [i for i in (s.rfind("}"), s.rfind("]")) if i != -1]
            end = max(ends) if ends else len(s) - 1
            candidate = s[start : end + 1]
            try:
                parsed = json.loads(candidate)
            except Exception:
                parsed = None

    if not parsed:
        return {"error": "Could not parse Groq JSON output", "raw_model_text": text}

    overall = parsed.get("overall", {})
    items = parsed.get("items", [])
    return {"overall": overall, "items": items, "raw_model_text": text}


def retrieve_evidence(
    claim_text: str, top_k: int = 3, prefer_local: bool = True
) -> List[Dict[str, Any]]:
    """
    Retrieve evidence for a claim, optionally from a local corpus, then from SerpAPI + Groq.

    Returns:
        List of evidence dicts: {'url','text','score','verdict','explain'}.
    """
    # 1) Local corpus (if configured)
    global corpus_embeddings, corpus_docs
    if prefer_local and corpus_embeddings is not None and corpus_docs:
        try:
            embed_model = get_embed_model()
            qvec = embed_model.encode(claim_text, convert_to_tensor=True)
            hits = util.semantic_search(qvec, corpus_embeddings, top_k=top_k)[0]
            results: list[Dict[str, Any]] = []
            for h in hits:
                idx = h["corpus_id"]
                score = float(h["score"])
                doc = corpus_docs[idx]
                results.append(
                    {
                        "url": doc.get("url"),
                        "text": doc.get("text", "")[:800],
                        "score": score,
                    }
                )
            CLAIM_VERIFICATIONS[claim_text] = {
                "method": "local_corpus",
                "evidence": results,
                "note": "Used local curated corpus.",
            }
            return results
        except Exception as exc:
            print("Local corpus retrieval failed:", repr(exc))

    # 2) Web search
    snippets = web_search_serpapi(claim_text, top_k=top_k)
    if not snippets:
        print("No SerpAPI results. Proceeding with Groq-only verification if possible.")
    else:
        print("Web snippets:", snippets)

    # 3) Groq verification
    verification = verify_claim_with_groq(claim_text, snippets)
    print("Verification:", verification)

    # 4) Convert verification items into evidence
    evidence_list: list[Dict[str, Any]] = []

    if isinstance(verification, dict) and "items" in verification:
        items = verification.get("items", [])
        for idx, it in enumerate(items):
            url = snippets[idx]["url"] if idx < len(snippets) else it.get("url")
            snippet_text = (
                snippets[idx]["snippet"] if idx < len(snippets) else it.get("snippet")
            ) or it.get("explain", "")
            verdict = (it.get("verdict") or it.get("verdict_type") or "").lower()
            conf = float(it.get("confidence", 0.0) or 0.0)

            if "support" in verdict:
                score = conf
            elif "contradict" in verdict:
                score = 0.0
            else:
                score = max(0.0, 0.1 * conf)

            evidence_list.append(
                {
                    "url": url,
                    "text": snippet_text[:800],
                    "score": float(score),
                    "verdict": verdict,
                    "explain": it.get("explain", ""),
                }
            )
    elif isinstance(verification, dict) and "error" in verification:
        CLAIM_VERIFICATIONS[claim_text] = verification
        return [{"url": None, "text": "", "score": 0.5}]
    else:
        for s in snippets:
            evidence_list.append(
                {
                    "url": s.get("url"),
                    "text": s.get("snippet", "")[:800],
                    "score": 0.5,
                }
            )

    CLAIM_VERIFICATIONS[claim_text] = {
        "method": "serpapi+groq" if snippets else "groq_only",
        "web_snippets": snippets,
        "verification": verification,
    }

    return evidence_list
