"""
tools/schema.py
---------------
Schema management — create/read/modify Directus collections and fields.

Uses the caller's evolve-auth token forwarded to Directus.
Directus RBAC enforces what the token can actually do:
  - Read (list, get, snapshot): any valid token with schema read access
  - Write (create, add_field, update_field): admin token
  - Delete (delete_field, delete_collection): admin token
"""

import httpx
from typing import Optional, Any, Dict, List
from tools.functions import _get_directus_url, _auth_headers


# ---------------------------------------------------------------------------
# Read operations
# ---------------------------------------------------------------------------

def schema_snapshot(evolve_auth: Optional[str] = None) -> Dict[str, Any]:
    """Full schema snapshot — all collections, fields, and relations in one call."""
    with httpx.Client(timeout=30.0) as c:
        r = c.get(f"{_get_directus_url()}/schema/snapshot", headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        return r.json()


def schema_list_collections(evolve_auth: Optional[str] = None) -> List[Dict[str, Any]]:
    """List all non-system user collections."""
    with httpx.Client(timeout=15.0) as c:
        r = c.get(f"{_get_directus_url()}/collections", headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        data = r.json().get("data", [])

    return [
        {
            "name": col["collection"],
            "note": (col.get("meta") or {}).get("note") or "",
            "icon": (col.get("meta") or {}).get("icon") or "",
        }
        for col in data
        if not col["collection"].startswith("directus_")
    ]


def schema_get_collection(collection: str, evolve_auth: Optional[str] = None) -> Dict[str, Any]:
    """Full field definitions and relations for one collection."""
    headers = _auth_headers(evolve_auth)
    base = _get_directus_url()

    with httpx.Client(timeout=15.0) as c:
        fields_r = c.get(f"{base}/fields/{collection}", headers=headers)
        fields_r.raise_for_status()
        fields = fields_r.json().get("data", [])

        rels_r = c.get(f"{base}/relations/{collection}", headers=headers)
        relations = rels_r.json().get("data", []) if rels_r.is_success else []

    return {
        "collection": collection,
        "fields": [
            {
                "field": f["field"],
                "type": f.get("type"),
                "required": not (f.get("schema") or {}).get("is_nullable", True),
                "default": (f.get("schema") or {}).get("default_value"),
                "note": (f.get("meta") or {}).get("note") or "",
            }
            for f in fields
        ],
        "relations": [
            {
                "field": rel.get("field"),
                "related_collection": rel.get("related_collection"),
                "junction_field": (rel.get("meta") or {}).get("junction_field"),
            }
            for rel in relations
        ],
    }


def schema_list_relations(evolve_auth: Optional[str] = None) -> List[Dict[str, Any]]:
    """All relationships across all non-system collections."""
    with httpx.Client(timeout=15.0) as c:
        r = c.get(f"{_get_directus_url()}/relations", headers=_auth_headers(evolve_auth))
        r.raise_for_status()
        data = r.json().get("data", [])

    return [
        {
            "collection": rel.get("collection"),
            "field": rel.get("field"),
            "related_collection": rel.get("related_collection"),
        }
        for rel in data
        if not (
            (rel.get("collection") or "").startswith("directus_")
            or (rel.get("related_collection") or "").startswith("directus_")
        )
    ]


# ---------------------------------------------------------------------------
# Write operations
# ---------------------------------------------------------------------------

def schema_create_collection(
    name: str,
    note: str = "",
    fields: Optional[List[Dict[str, Any]]] = None,
    evolve_auth: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Create a new collection with optional fields.
    Auto-adds a UUID primary key `id` if none is provided.

    Each field dict: {field, type, required?, default?, note?}
    Common types: string, text, integer, float, boolean, timestamp, date, uuid, json
    """
    user_fields = fields or []
    has_id = any(f.get("field") == "id" for f in user_fields)

    built: List[Dict[str, Any]] = []

    if not has_id:
        built.append({
            "field": "id",
            "type": "uuid",
            "meta": {"hidden": True, "readonly": True},
            "schema": {"is_primary_key": True, "has_auto_increment": False},
        })

    for f in user_fields:
        built.append(_build_field_spec(f))

    payload: Dict[str, Any] = {
        "collection": name,
        "meta": {"note": note},
        "schema": {},
        "fields": built,
    }

    with httpx.Client(timeout=30.0) as c:
        r = c.post(
            f"{_get_directus_url()}/collections",
            json=payload,
            headers=_auth_headers(evolve_auth),
        )
        r.raise_for_status()
        return r.json().get("data", {})


def schema_add_field(
    collection: str,
    field: str,
    type: str,
    required: bool = False,
    default: Optional[Any] = None,
    note: str = "",
    evolve_auth: Optional[str] = None,
) -> Dict[str, Any]:
    """Add a new field to an existing collection."""
    spec = _build_field_spec(
        {"field": field, "type": type, "required": required, "default": default, "note": note}
    )
    with httpx.Client(timeout=15.0) as c:
        r = c.post(
            f"{_get_directus_url()}/fields/{collection}",
            json=spec,
            headers=_auth_headers(evolve_auth),
        )
        r.raise_for_status()
        return r.json().get("data", {})


def schema_update_field(
    collection: str,
    field: str,
    note: Optional[str] = None,
    required: Optional[bool] = None,
    default: Optional[Any] = None,
    evolve_auth: Optional[str] = None,
) -> Dict[str, Any]:
    """Update metadata on an existing field (note, required, default_value)."""
    payload: Dict[str, Any] = {"meta": {}, "schema": {}}

    if note is not None:
        payload["meta"]["note"] = note
    if required is not None:
        payload["schema"]["is_nullable"] = not required
    if default is not None:
        payload["schema"]["default_value"] = default

    with httpx.Client(timeout=15.0) as c:
        r = c.patch(
            f"{_get_directus_url()}/fields/{collection}/{field}",
            json=payload,
            headers=_auth_headers(evolve_auth),
        )
        r.raise_for_status()
        return r.json().get("data", {})


# ---------------------------------------------------------------------------
# Delete operations (irreversible — agent must confirm before calling)
# ---------------------------------------------------------------------------

def schema_delete_field(
    collection: str,
    field: str,
    evolve_auth: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Delete a field from a collection. IRREVERSIBLE — all data in this field is lost.
    Agent must confirm with the user before calling.
    """
    with httpx.Client(timeout=15.0) as c:
        r = c.delete(
            f"{_get_directus_url()}/fields/{collection}/{field}",
            headers=_auth_headers(evolve_auth),
        )
        r.raise_for_status()
        return {"success": True, "deleted": f"{collection}.{field}"}


def schema_delete_collection(
    collection: str,
    evolve_auth: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Delete an entire collection and all its data. IRREVERSIBLE.
    Agent must confirm with the user before calling.
    """
    with httpx.Client(timeout=15.0) as c:
        r = c.delete(
            f"{_get_directus_url()}/collections/{collection}",
            headers=_auth_headers(evolve_auth),
        )
        r.raise_for_status()
        return {"success": True, "deleted_collection": collection}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_field_spec(f: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a simplified field dict to a Directus field spec."""
    spec: Dict[str, Any] = {
        "field": f["field"],
        "type": f.get("type", "string"),
        "meta": {},
        "schema": {"is_nullable": not f.get("required", False)},
    }
    if f.get("note"):
        spec["meta"]["note"] = f["note"]
    if f.get("default") is not None:
        spec["schema"]["default_value"] = f["default"]
    return spec
