import os
import httpx
from typing import Optional, Dict, Any, List

COLLECTION = "Prompts"

_BASE_FIELDS = (
    "id,name,description,prompt,status,date_created,date_updated,user_created,user_updated"
)

def _get_client_params() -> tuple[str, dict]:
    """Return (base_url, headers) for Directus API calls."""
    base_url = os.environ.get("DIRECTUS_BASE_URL", "http://localhost:8055/").rstrip("/")
    token = os.environ.get("DIRECTUS_PYTHON_ACCESS_TOKEN", "")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    return base_url, headers


def create_prompt(
    name: str,
    prompt: str,
    description: Optional[str] = None,
    status: str = "published",
) -> Dict[str, Any]:
    """
    Save a new prompt to Directus.

    Args:
        name: Short name for the prompt.
        prompt: The actual prompt text.
        description: Describe the purpose of the prompt.
        status: The status of the prompt (e.g. published).

    Returns:
        The created prompt record as a dict.
    """
    base_url, headers = _get_client_params()

    payload: Dict[str, Any] = {
        "name": name,
        "prompt": prompt,
        "status": status,
    }

    if description is not None:
        payload["description"] = description

    with httpx.Client() as client:
        response = client.post(
            f"{base_url}/items/{COLLECTION}",
            json=payload,
            headers=headers,
        )
        response.raise_for_status()
        return response.json().get("data", response.json())


def list_prompts(limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    """
    List all saved prompts with pagination.

    Args:
        limit: Maximum number of records to return.
        offset: Number of records to skip.

    Returns:
        List of prompt records.
    """
    base_url, headers = _get_client_params()
    params: Dict[str, Any] = {
        "fields": _BASE_FIELDS,
        "sort": "-date_created",
        "limit": limit,
        "offset": offset,
    }

    with httpx.Client() as client:
        response = client.get(
            f"{base_url}/items/{COLLECTION}",
            params=params,
            headers=headers,
        )
        response.raise_for_status()
        return response.json().get("data", [])


def get_prompt(prompt_id: str) -> Dict[str, Any]:
    """
    Retrieve a specific prompt by its ID.

    Args:
        prompt_id: The UUID of the prompt to retrieve.

    Returns:
        The prompt record dict.
    """
    base_url, headers = _get_client_params()

    with httpx.Client() as client:
        response = client.get(
            f"{base_url}/items/{COLLECTION}/{prompt_id}",
            params={"fields": _BASE_FIELDS},
            headers=headers,
        )
        response.raise_for_status()
        return response.json().get("data", response.json())


def update_prompt(
    prompt_id: str,
    name: Optional[str] = None,
    prompt: Optional[str] = None,
    description: Optional[str] = None,
    status: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Update an existing prompt. Only provided (non-None) fields are changed.

    Returns:
        The updated prompt record.
    """
    base_url, headers = _get_client_params()

    payload: Dict[str, Any] = {}
    if name is not None:
        payload["name"] = name
    if prompt is not None:
        payload["prompt"] = prompt
    if description is not None:
        payload["description"] = description
    if status is not None:
        payload["status"] = status

    if not payload:
        return {"error": "No fields provided to update."}

    with httpx.Client() as client:
        response = client.patch(
            f"{base_url}/items/{COLLECTION}/{prompt_id}",
            json=payload,
            headers=headers,
        )
        response.raise_for_status()
        return response.json().get("data", response.json())


def delete_prompt(prompt_id: str) -> Dict[str, Any]:
    """
    Delete a prompt by its ID.

    Returns:
        A dict with a success message.
    """
    base_url, headers = _get_client_params()

    with httpx.Client() as client:
        response = client.delete(
            f"{base_url}/items/{COLLECTION}/{prompt_id}",
            headers=headers,
        )
        response.raise_for_status()
        return {"success": True, "message": f"Prompt {prompt_id} deleted successfully."}
