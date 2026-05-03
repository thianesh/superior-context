import os
import httpx
from typing import Optional, List, Dict, Any

EXA_BASE_URL = "https://api.exa.ai"
PARALLEL_BASE_URL = "https://api.parallel.ai"


def _exa_key() -> str:
    return os.environ.get("EXA_API_KEY", "")


def _parallel_key() -> str:
    return os.environ.get("PARALLEL_API_KEY", "")


# ---------------------------------------------------------------------------
# Exa
# ---------------------------------------------------------------------------

async def exa_search(
    query: str,
    num_results: int = 10,
    search_type: str = "auto",
    category: Optional[str] = None,
    include_domains: Optional[List[str]] = None,
    exclude_domains: Optional[List[str]] = None,
    start_published_date: Optional[str] = None,
    end_published_date: Optional[str] = None,
    include_text_content: bool = False,
) -> Dict[str, Any]:
    """Search the web using Exa AI."""
    if not _exa_key():
        return {"error": "EXA_API_KEY is not set"}

    body: Dict[str, Any] = {
        "query": query,
        "type": search_type,
        "numResults": num_results,
    }
    if category:
        body["category"] = category
    if include_domains:
        body["includeDomains"] = include_domains
    if exclude_domains:
        body["excludeDomains"] = exclude_domains
    if start_published_date:
        body["startPublishedDate"] = start_published_date
    if end_published_date:
        body["endPublishedDate"] = end_published_date
    if include_text_content:
        body["contents"] = {"text": True}

    headers = {
        "x-api-key": _exa_key(),
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=30) as client:
        try:
            r = await client.post(f"{EXA_BASE_URL}/search", json=body, headers=headers)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError as e:
            return {"error": f"Exa API error {e.response.status_code}: {e.response.text}"}
        except httpx.RequestError as e:
            return {"error": f"Request failed: {e}"}


async def exa_get_contents(
    urls: List[str],
    text: bool = True,
    max_characters: Optional[int] = None,
    summary: bool = False,
    summary_query: Optional[str] = None,
    highlights: bool = False,
    highlights_query: Optional[str] = None,
    subpages: int = 0,
) -> Dict[str, Any]:
    """Fetch and extract clean content from URLs using Exa AI."""
    if not _exa_key():
        return {"error": "EXA_API_KEY is not set"}

    body: Dict[str, Any] = {"urls": urls}

    if text:
        text_opts: Dict[str, Any] = {"includeHtmlTags": False}
        if max_characters:
            text_opts["maxCharacters"] = max_characters
        body["text"] = text_opts

    if summary:
        summary_opts: Dict[str, Any] = {}
        if summary_query:
            summary_opts["query"] = summary_query
        body["summary"] = summary_opts

    if highlights:
        highlights_opts: Dict[str, Any] = {}
        if highlights_query:
            highlights_opts["query"] = highlights_query
        body["highlights"] = highlights_opts

    if subpages > 0:
        body["subpages"] = subpages

    headers = {
        "x-api-key": _exa_key(),
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=60) as client:
        try:
            r = await client.post(f"{EXA_BASE_URL}/contents", json=body, headers=headers)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError as e:
            return {"error": f"Exa API error {e.response.status_code}: {e.response.text}"}
        except httpx.RequestError as e:
            return {"error": f"Request failed: {e}"}


# ---------------------------------------------------------------------------
# Parallel
# ---------------------------------------------------------------------------

async def parallel_search(
    query: str,
    max_results: int = 10,
    search_queries: Optional[List[str]] = None,
    max_chars_per_result: int = 10000,
) -> Dict[str, Any]:
    """Search the web using Parallel AI."""
    if not _parallel_key():
        return {"error": "PARALLEL_API_KEY is not set"}

    body: Dict[str, Any] = {
        "objective": query,
        "search_queries": search_queries or [query],
        "max_results": max_results,
        "excerpts": {"max_chars_per_result": max_chars_per_result},
    }

    headers = {
        "x-api-key": _parallel_key(),
        "Content-Type": "application/json",
        "parallel-beta": "search-extract-2025-10-10",
    }

    async with httpx.AsyncClient(timeout=30) as client:
        try:
            r = await client.post(f"{PARALLEL_BASE_URL}/v1beta/search", json=body, headers=headers)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError as e:
            return {"error": f"Parallel API error {e.response.status_code}: {e.response.text}"}
        except httpx.RequestError as e:
            return {"error": f"Request failed: {e}"}


async def parallel_get_contents(
    urls: List[str],
    objective: Optional[str] = None,
    excerpts: bool = True,
    full_content: bool = False,
) -> Dict[str, Any]:
    """Fetch and extract content from URLs using Parallel AI."""
    if not _parallel_key():
        return {"error": "PARALLEL_API_KEY is not set"}

    body: Dict[str, Any] = {
        "urls": urls,
        "excerpts": excerpts,
        "full_content": full_content,
    }
    if objective:
        body["objective"] = objective

    headers = {
        "x-api-key": _parallel_key(),
        "Content-Type": "application/json",
        "parallel-beta": "search-extract-2025-10-10",
    }

    async with httpx.AsyncClient(timeout=60) as client:
        try:
            r = await client.post(f"{PARALLEL_BASE_URL}/v1beta/extract", json=body, headers=headers)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError as e:
            return {"error": f"Parallel API error {e.response.status_code}: {e.response.text}"}
        except httpx.RequestError as e:
            return {"error": f"Request failed: {e}"}
