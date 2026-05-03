"""
tools/context.py
----------------
Versioned key-value context store backed by Directus `project_contexts` collection.

Each save creates a new versioned row. Reads return the latest version.
Context travels with the database when switching projects.
"""

import os
import httpx
from tools.functions import evolve_auth_ctx


def _get_directus_url() -> str:
    return os.environ.get("DIRECTUS_BASE_URL", "http://localhost:8055").rstrip("/")


def _auth_headers() -> dict[str, str]:
    """Use the caller's evolve-auth token, fall back to admin token."""
    token = evolve_auth_ctx.get()
    if not token:
        admin_token = os.environ.get("DIRECTUS_PYTHON_ACCESS_TOKEN", "")
        token = f"Bearer {admin_token}" if admin_token else ""
    return {
        "Authorization": token,
        "Content-Type": "application/json",
    }


def save_context(key: str, content: str, summary: str = "") -> str:
    """
    Save a new version of a context document.
    Always creates a new row with an incremented version number.
    """
    base = _get_directus_url()
    headers = _auth_headers()

    # Get current latest version number for this key
    latest = _get_latest(key, headers, base)
    next_version = (latest["version"] + 1) if latest else 1

    r = httpx.post(
        f"{base}/items/project_contexts",
        json={
            "key": key,
            "content": content,
            "version": next_version,
            "summary": summary,
        },
        headers=headers,
        timeout=10.0,
    )
    r.raise_for_status()
    return f"Context '{key}' saved (v{next_version})."


def get_context(key: str) -> str:
    """
    Retrieve the latest version of a context document by key.
    Returns the content string, or a not-found message.
    """
    base = _get_directus_url()
    headers = _auth_headers()

    latest = _get_latest(key, headers, base)
    if latest and latest.get("content") is not None:
        return latest["content"]
    return f"Context for key '{key}' not found."


def list_contexts() -> str:
    """List all available context keys (unique, latest version only)."""
    base = _get_directus_url()
    headers = _auth_headers()

    r = httpx.get(
        f"{base}/items/project_contexts",
        params={
            "fields": "key,version",
            "sort": "-version",
            "limit": 500,
        },
        headers=headers,
        timeout=10.0,
    )
    r.raise_for_status()
    data = r.json().get("data", [])

    # Deduplicate — keep only the latest version per key
    seen: dict[str, int] = {}
    for item in data:
        k = item.get("key", "")
        v = item.get("version", 0)
        if k and (k not in seen or v > seen[k]):
            seen[k] = v

    if not seen:
        return "No contexts found."
    parts = [f"{k} (v{v})" for k, v in sorted(seen.items())]
    return f"Available contexts: {', '.join(parts)}"


def _get_latest(key: str, headers: dict, base: str) -> dict | None:
    """Fetch the latest version of a context by key, or None."""
    r = httpx.get(
        f"{base}/items/project_contexts",
        params={
            "filter[key][_eq]": key,
            "sort": "-version",
            "limit": 1,
        },
        headers=headers,
        timeout=10.0,
    )
    r.raise_for_status()
    data = r.json().get("data", [])
    return data[0] if data else None
