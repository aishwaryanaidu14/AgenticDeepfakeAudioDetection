"""
Web search and retrieval helpers (SerpAPI).
"""

from __future__ import annotations

from typing import List, Dict, Optional

import requests

from .config import get_serpapi_api_key


def web_search_serpapi(
    query: str, top_k: int = 3, timeout: int = 15
) -> List[Dict[str, str]]:
    """
    Perform a SerpAPI search, returning a list of {'url', 'title', 'snippet'} dicts.

    Args:
        query: Search text.
        top_k: Maximum number of results to return.
        timeout: HTTP timeout in seconds.

    Returns:
        List of search result dicts.
    """
    if not query:
        print("Warning: web_search_serpapi received an empty query.")
        return []

    api_key = get_serpapi_api_key()
    if not api_key:
        print("Error: SERPAPI_API_KEY not set. Skipping web search.")
        return []

    endpoint = "https://serpapi.com/search.json"
    params = {
        "q": query,
        "engine": "google",
        "api_key": api_key,
        "num": top_k,
        "google_domain": "google.com",
        "gl": "us",
        "hl": "en",
    }

    try:
        resp = requests.get(endpoint, params=params, timeout=timeout)
        if not resp.ok:
            print(f"SerpAPI HTTP {resp.status_code} error.")
            try:
                print("API message:", resp.json().get("error"))
            except Exception:
                print("Raw body:", resp.text)
            return []

        data = resp.json()
        organic = data.get("organic_results", [])
        results: list[Dict[str, str]] = []

        for result in organic[:top_k]:
            url = result.get("link") or result.get("url")
            if not url:
                continue
            results.append(
                {
                    "url": url,
                    "title": result.get("title") or "No Title",
                    "snippet": result.get("snippet") or result.get("description") or "",
                }
            )
        return results

    except Exception as exc:
        print(f"SerpAPI request failed: {exc}")
        return []
