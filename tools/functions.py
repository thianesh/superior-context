"""
tools/functions.py
------------------
MCP tools for managing dynamic functions in the evolving_backend.

Dynamic functions are stored in Directus (middleware_functions collection)
and exposed via the evolving_backend management API at /api/_fn/*.

Auth: the caller must supply the `evolve-auth` header (value is the full
      "Bearer <token>" string). If absent, tools raise immediately.
      No admin-token fallback — no header = no access.
"""

import httpx
from contextvars import ContextVar
from typing import Optional, Dict, Any, List
import os

# ---------------------------------------------------------------------------
# ContextVar — set by the ASGI middleware in server.py from the
# incoming `evolve-auth` HTTP header. Tools read this automatically.
# ---------------------------------------------------------------------------
evolve_auth_ctx: ContextVar[Optional[str]] = ContextVar("evolve_auth", default=None)


def _get_backend_url() -> str:
    return os.environ.get("EVOLVING_BACKEND_URL", "http://localhost:8002")


def _auth_headers(evolve_auth: Optional[str]) -> Dict[str, str]:
    """
    Build request headers. `evolve_auth` is the full "Bearer <token>" value.
    Falls back to ContextVar set by middleware.
    Raises if neither is present.
    """
    token = evolve_auth or evolve_auth_ctx.get()
    if not token:
        raise ValueError(
            "evolve-auth is required. Pass the Directus Bearer token via the "
            "'evolve-auth' header or the evolve_auth parameter."
        )
    return {
        "Authorization": token,          # already "Bearer <token>"
        "Content-Type": "application/json",
    }


# ---------------------------------------------------------------------------
# CRUD + management
# ---------------------------------------------------------------------------

def fn_list(evolve_auth: Optional[str] = None) -> List[Dict[str, Any]]:
    """List all dynamic functions."""
    with httpx.Client(timeout=15.0) as c:
        r = c.get(f"{_get_backend_url()}/api/_fn", headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return r.json()


def fn_get(fn_id: str, evolve_auth: Optional[str] = None) -> Dict[str, Any]:
    """Get a single dynamic function by its ID."""
    with httpx.Client(timeout=15.0) as c:
        r = c.get(f"{_get_backend_url()}/api/_fn/{fn_id}", headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return r.json()


def fn_create(
    name: str,
    code: str,
    description: Optional[str] = None,
    imports: Optional[List[str]] = None,
    deps: Optional[List[str]] = None,
    is_endpoint: bool = False,
    endpoint_method: Optional[str] = None,
    endpoint_path: Optional[str] = None,
    status: str = "published",
    evolve_auth: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a new dynamic function in the evolving backend."""
    payload: Dict[str, Any] = {
        "name": name,
        "code": code,
        "imports": imports or [],
        "deps": deps or [],
        "is_endpoint": is_endpoint,
        "status": status,
    }
    if description is not None:
        payload["description"] = description
    if endpoint_method is not None:
        payload["endpoint_method"] = endpoint_method
    if endpoint_path is not None:
        payload["endpoint_path"] = endpoint_path

    with httpx.Client(timeout=15.0) as c:
        r = c.post(f"{_get_backend_url()}/api/_fn", json=payload, headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return r.json()


def fn_update(
    fn_id: str,
    name: Optional[str] = None,
    code: Optional[str] = None,
    description: Optional[str] = None,
    imports: Optional[List[str]] = None,
    deps: Optional[List[str]] = None,
    is_endpoint: Optional[bool] = None,
    endpoint_method: Optional[str] = None,
    endpoint_path: Optional[str] = None,
    status: Optional[str] = None,
    evolve_auth: Optional[str] = None,
) -> Dict[str, Any]:
    """Update an existing dynamic function. Only provided values are changed."""
    payload: Dict[str, Any] = {}
    for field, value in [
        ("name", name), ("code", code), ("description", description),
        ("imports", imports), ("deps", deps), ("is_endpoint", is_endpoint),
        ("endpoint_method", endpoint_method), ("endpoint_path", endpoint_path),
        ("status", status),
    ]:
        if value is not None:
            payload[field] = value

    if not payload:
        return {"error": "No fields provided to update."}

    with httpx.Client(timeout=15.0) as c:
        r = c.patch(f"{_get_backend_url()}/api/_fn/{fn_id}", json=payload, headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return r.json()


def fn_delete(fn_id: str, evolve_auth: Optional[str] = None) -> Dict[str, Any]:
    """Delete a dynamic function by its ID."""
    with httpx.Client(timeout=15.0) as c:
        r = c.delete(f"{_get_backend_url()}/api/_fn/{fn_id}", headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return {"success": True, "deleted_id": fn_id}


def fn_test(
    fn_id: str,
    params: Optional[Dict[str, str]] = None,
    query: Optional[Dict[str, str]] = None,
    body: Optional[Any] = None,
    evolve_auth: Optional[str] = None,
) -> Dict[str, Any]:
    """Test-run a compiled dynamic function with sample input."""
    payload = {"params": params or {}, "query": query or {}, "body": body}
    with httpx.Client(timeout=30.0) as c:
        r = c.post(f"{_get_backend_url()}/api/_fn/{fn_id}/test", json=payload, headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return r.json()


def fn_reload(evolve_auth: Optional[str] = None) -> Dict[str, Any]:
    """Force the backend to recompile and reload all dynamic functions."""
    with httpx.Client(timeout=30.0) as c:
        r = c.post(f"{_get_backend_url()}/api/_fn/reload", headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return r.json()


def fn_routes(evolve_auth: Optional[str] = None) -> List[Dict[str, Any]]:
    """List all currently registered dynamic HTTP routes."""
    with httpx.Client(timeout=15.0) as c:
        r = c.get(f"{_get_backend_url()}/api/_fn/routes", headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return r.json()


# ---------------------------------------------------------------------------
# Directus passthrough
# ---------------------------------------------------------------------------

def _get_directus_url() -> str:
    return os.environ.get("DIRECTUS_BASE_URL", "http://localhost:8055").rstrip("/")


# ---------------------------------------------------------------------------
# UI Definition management  (/api/ui-definition on evolving_backend)
# ---------------------------------------------------------------------------

def ui_definition_get(evolve_auth: Optional[str] = None) -> Dict[str, Any]:
    """Fetch the latest UI definition YAML for the current user."""
    with httpx.Client(timeout=15.0) as c:
        r = c.get(f"{_get_backend_url()}/api/ui-definition", headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return r.json()


def ui_definition_save(
    yaml_content: str,
    summary: str = "",
    evolve_auth: Optional[str] = None,
) -> Dict[str, Any]:
    """Save a new version of the UI definition YAML. Returns the saved version record."""
    with httpx.Client(timeout=15.0) as c:
        r = c.post(
            f"{_get_backend_url()}/api/ui-definition",
            json={"yaml_content": yaml_content, "summary": summary},
            headers=_auth_headers(evolve_auth),
        )
        r.raise_for_status()
        return r.json()


def ui_definition_versions(evolve_auth: Optional[str] = None) -> List[Dict[str, Any]]:
    """List all saved UI definition versions (id, version number, summary, date)."""
    with httpx.Client(timeout=15.0) as c:
        r = c.get(f"{_get_backend_url()}/api/ui-definition/versions", headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return r.json()


def ui_definition_get_version(version_id: str, evolve_auth: Optional[str] = None) -> Dict[str, Any]:
    """Load a specific UI definition version by its ID."""
    with httpx.Client(timeout=15.0) as c:
        r = c.get(f"{_get_backend_url()}/api/ui-definition/version/{version_id}", headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return r.json()


def ui_definition_restore(version_id: str, evolve_auth: Optional[str] = None) -> Dict[str, Any]:
    """Restore a previous UI definition version (creates a new version copy of it)."""
    with httpx.Client(timeout=15.0) as c:
        r = c.post(f"{_get_backend_url()}/api/ui-definition/restore/{version_id}", headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return r.json()


def directus_request(
    path: str,
    method: str = "GET",
    body: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, Any]] = None,
    evolve_auth: Optional[str] = None,
) -> Any:
    """
    Make an arbitrary request to the Directus API.
    path is relative to the Directus base, e.g. '/collections' or '/items/products'.
    The evolve-auth token is forwarded as Authorization.
    Raises immediately if no auth is present.
    """
    headers = _auth_headers(evolve_auth)
    url = f"{_get_directus_url()}{path}"
    with httpx.Client(timeout=30.0) as c:
        r = c.request(method.upper(), url, headers=headers, json=body, params=params)
        r.raise_for_status()
        if r.status_code == 204 or not r.content:
            return {"success": True}
        return r.json()
