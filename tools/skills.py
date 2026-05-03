import os
import re
import httpx
from typing import Optional, Dict, Any
from tools.js_sandbox import run_javascript_code

# Constant UUIDs for user and company (replace later with real auth context)
DEFAULT_USER_ID = "00000000-0000-0000-0000-000000000001"
DEFAULT_COMPANY_ID = "00000000-0000-0000-0000-000000000002"

COLLECTION = "Skills"

# Fields returned by list/get (excludes heavy fields like code/api_body_template)
_BASE_FIELDS = (
    "id,name,description,skill_type,function_call_instructions,"
    "api_url,api_method,api_headers,status,date_created,date_updated"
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


def _fill_template(template: str, args: dict) -> str:
    """
    Replace {{key}} placeholders in a template string with values from args.

    Example:
        template = '{"city": "{{city}}", "units": "{{units}}"}'
        args     = {"city": "London", "units": "metric"}
        ->  '{"city": "London", "units": "metric"}'
    """
    def replacer(match):
        key = match.group(1).strip()
        return str(args.get(key, match.group(0)))  # keep original if key missing

    return re.sub(r"\{\{(.+?)\}\}", replacer, template)


# ---------------------------------------------------------------------------
# CRUD
# ---------------------------------------------------------------------------

def save_skill(
    name: str,
    description: str,
    skill_type: str = "code",
    code: Optional[str] = None,
    function_call_instructions: Optional[str] = None,
    # API skill fields
    api_url: Optional[str] = None,
    api_method: Optional[str] = "GET",
    api_headers: Optional[Dict[str, str]] = None,
    api_body_template: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Save a new reusable skill to Directus.

    skill_type controls which execution path is used:
      - "code": JavaScript code executed in the Deno sandbox.
      - "api":  HTTP call built from api_url / api_method / api_headers /
                api_body_template (with {{placeholder}} substitution).

    Args:
        name: Short name for the skill.
        description: What the skill does and when to use it.
        skill_type: "code" (default) or "api".
        code: JavaScript code (required when skill_type == "code").
        function_call_instructions: Instructions for the LLM on how to invoke
            this skill — for code skills: function name + args; for API skills:
            which {{placeholders}} to fill and their types.
        api_url: Endpoint URL (required when skill_type == "api").
        api_method: HTTP verb, e.g. "GET", "POST" (default "GET").
        api_headers: Static headers dict (e.g. auth tokens, content-type).
        api_body_template: JSON body template with {{placeholder}} slots.

    Returns:
        The created skill record as a dict.
    """
    base_url, headers = _get_client_params()

    payload: Dict[str, Any] = {
        "name": name,
        "description": description,
        "skill_type": skill_type,
        "user_id": DEFAULT_USER_ID,
        "company_id": DEFAULT_COMPANY_ID,
        "status": "published",
    }

    if function_call_instructions is not None:
        payload["function_call_instructions"] = function_call_instructions

    if skill_type == "code":
        if code is not None:
            payload["code"] = code
    elif skill_type == "api":
        if api_url is not None:
            payload["api_url"] = api_url
        if api_method is not None:
            payload["api_method"] = api_method
        if api_headers is not None:
            payload["api_headers"] = api_headers
        if api_body_template is not None:
            payload["api_body_template"] = api_body_template

    with httpx.Client() as client:
        response = client.post(
            f"{base_url}/items/{COLLECTION}",
            json=payload,
            headers=headers,
        )
        response.raise_for_status()
        return response.json().get("data", response.json())


def list_skills() -> list[Dict[str, Any]]:
    """
    List all saved skills for the default user/company.

    Returns lightweight records (no code / api_body_template).
    Use get_skill(id, include_full=True) to fetch those.
    """
    base_url, headers = _get_client_params()
    params = {
        "filter[user_id][_eq]": DEFAULT_USER_ID,
        "filter[company_id][_eq]": DEFAULT_COMPANY_ID,
        "fields": _BASE_FIELDS,
        "sort": "-date_created",
    }

    with httpx.Client() as client:
        response = client.get(
            f"{base_url}/items/{COLLECTION}",
            params=params,
            headers=headers,
        )
        response.raise_for_status()
        return response.json().get("data", [])


def get_skill(skill_id: str, include_full: bool = False) -> Dict[str, Any]:
    """
    Retrieve a specific skill by its ID.

    Args:
        skill_id: The UUID of the skill to retrieve.
        include_full: If True, include code (for code skills) and
                      api_body_template (for api skills).
                      Defaults to False — useful for the LLM to decide how
                      to call the skill without loading heavy fields.

    Returns:
        The skill record dict.
    """
    base_url, headers = _get_client_params()

    fields = _BASE_FIELDS
    if include_full:
        fields += ",code,api_body_template"

    with httpx.Client() as client:
        response = client.get(
            f"{base_url}/items/{COLLECTION}/{skill_id}",
            params={"fields": fields},
            headers=headers,
        )
        response.raise_for_status()
        return response.json().get("data", response.json())


def update_skill(
    skill_id: str,
    name: Optional[str] = None,
    description: Optional[str] = None,
    skill_type: Optional[str] = None,
    code: Optional[str] = None,
    function_call_instructions: Optional[str] = None,
    # API skill fields
    api_url: Optional[str] = None,
    api_method: Optional[str] = None,
    api_headers: Optional[Dict[str, str]] = None,
    api_body_template: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Update an existing skill. Only provided (non-None) fields are changed.

    Returns:
        The updated skill record.
    """
    base_url, headers = _get_client_params()

    payload: Dict[str, Any] = {}
    for field, value in [
        ("name", name),
        ("description", description),
        ("skill_type", skill_type),
        ("code", code),
        ("function_call_instructions", function_call_instructions),
        ("api_url", api_url),
        ("api_method", api_method),
        ("api_headers", api_headers),
        ("api_body_template", api_body_template),
    ]:
        if value is not None:
            payload[field] = value

    if not payload:
        return {"error": "No fields provided to update."}

    with httpx.Client() as client:
        response = client.patch(
            f"{base_url}/items/{COLLECTION}/{skill_id}",
            json=payload,
            headers=headers,
        )
        response.raise_for_status()
        return response.json().get("data", response.json())


def delete_skill(skill_id: str) -> Dict[str, Any]:
    """
    Delete a skill by its ID.

    Returns:
        A dict with a success message.
    """
    base_url, headers = _get_client_params()

    with httpx.Client() as client:
        response = client.delete(
            f"{base_url}/items/{COLLECTION}/{skill_id}",
            headers=headers,
        )
        response.raise_for_status()
        return {"success": True, "message": f"Skill {skill_id} deleted successfully."}


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

async def _execute_api_skill(skill: Dict[str, Any], args: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Execute an API-type skill by making an HTTP request.

    Args:
        skill: Full skill record (must include api_url, api_method, and
               optionally api_headers, api_body_template).
        args: Dict of placeholder values to substitute into the URL and body
              template, e.g. {"city": "London", "units": "metric"}.

    Returns:
        Dict with keys: success, status_code, headers, body.
    """
    api_url: str = skill.get("api_url", "")
    api_method: str = (skill.get("api_method") or "GET").upper()
    static_headers: Dict[str, str] = skill.get("api_headers") or {}
    body_template: Optional[str] = skill.get("api_body_template")

    if not api_url:
        return {"success": False, "error": "Skill has no api_url configured."}

    args = args or {}

    # Substitute placeholders in the URL itself (e.g. .../weather/{{city}})
    filled_url = _fill_template(api_url, args)

    # Build request body from template
    body_str: Optional[str] = None
    if body_template:
        body_str = _fill_template(body_template, args)

    # Merge static headers from the skill record
    request_headers = dict(static_headers)
    if body_str and "Content-Type" not in request_headers:
        request_headers["Content-Type"] = "application/json"

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            request_kwargs: Dict[str, Any] = {
                "url": filled_url,
                "headers": request_headers,
            }
            if body_str and api_method in ("POST", "PUT", "PATCH"):
                request_kwargs["content"] = body_str

            response = await client.request(api_method, **request_kwargs)

        # Try to parse response as JSON, fall back to text
        try:
            body = response.json()
        except Exception:
            body = response.text

        return {
            "success": response.is_success,
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "body": body,
        }

    except httpx.RequestError as exc:
        return {"success": False, "error": f"HTTP request failed: {exc}"}


async def execute_skill(
    skill_id: str,
    # --- Code skill args ---
    function_name: Optional[str] = None,
    args: Optional[list] = None,
    memory_limit_mb: int = 64,
    max_run_time_ms: int = 2000,
    allow_internet: bool = False,
    # --- API skill args ---
    api_args: Optional[Dict[str, Any]] = None,
    call_stack: Optional[list] = None,
) -> Dict[str, Any]:
    """
    Execute a saved skill by its ID.

    Automatically routes to the correct execution path based on skill_type:

    • skill_type == "code":
        Fetches the JavaScript code from Directus and runs it in the Deno
        sandbox. Use function_name / args as documented in the skill's
        function_call_instructions.

    • skill_type == "api":
        Makes an HTTP request to the configured api_url, substituting
        {{placeholder}} tokens in the URL and body template with values
        from api_args.

    Args:
        skill_id: UUID of the saved skill to run.
        function_name: (code skills) Name of the JS function to invoke.
        args: (code skills) Positional arguments list for the function.
        memory_limit_mb: (code skills) Sandbox RAM limit in MB.
        max_run_time_ms: (code skills) Sandbox time limit in ms.
        allow_internet: (code skills) Allow network access in sandbox.
        api_args: (api skills) Dict of placeholder → value mappings used
                  to fill the URL and body template, e.g.
                  {"city": "London", "units": "metric"}.

    Returns:
        For code skills: sandbox result (stdout, stderr, exitCode, success).
        For API skills:  {success, status_code, headers, body}.
    """
    # Always fetch full skill details including code / api_body_template
    skill = get_skill(skill_id, include_full=True)

    skill_type = skill.get("skill_type", "code")

    if skill_type == "api":
        return await _execute_api_skill(skill, api_args)

    # --- code path (default) ---
    code = skill.get("code")
    if not code:
        return {
            "success": False,
            "exitCode": -1,
            "stdout": "",
            "stderr": f"Skill '{skill_id}' has no code stored.",
        }
        
    call_stack = call_stack or []
    if skill_id in call_stack:
        return {
            "success": False,
            "exitCode": -1,
            "stdout": "",
            "stderr": f"Recursive execution blocked: Skill '{skill_id}' is already in the call stack."
        }
    current_stack = call_stack + [skill_id]

    return await run_javascript_code(
        code=code,
        memory_limit_mb=memory_limit_mb,
        max_run_time_ms=max_run_time_ms,
        allow_internet=allow_internet,
        function_name=function_name,
        args=args,
        call_stack=current_stack
    )
