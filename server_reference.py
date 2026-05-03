from tools.functions import (
    evolve_auth_ctx,
    fn_list, fn_get, fn_create, fn_update, fn_delete,
    fn_test, fn_reload, fn_routes,
    ui_definition_get, ui_definition_save, ui_definition_versions,
    ui_definition_get_version, ui_definition_restore,
    directus_request,
)
from tools.schema import (
    schema_snapshot as _schema_snapshot,
    schema_list_collections as _schema_list_collections,
    schema_get_collection as _schema_get_collection,
    schema_list_relations as _schema_list_relations,
    schema_create_collection as _schema_create_collection,
    schema_add_field as _schema_add_field,
    schema_update_field as _schema_update_field,
    schema_delete_field as _schema_delete_field,
    schema_delete_collection as _schema_delete_collection,
)
from tools.project_context import (
    project_context_get as _project_context_get,
    project_context_update as _project_context_update,
    project_context_refresh_schema as _project_context_refresh_schema,
)

from tools.weaviate_tools import (
    list_weaviate_collections,
    create_weaviate_collection,
    delete_weaviate_collection,
    add_weaviate_data,
    delete_weaviate_data,
    update_weaviate_data,
    search_weaviate_data,
    search_weaviate_keyword,
    search_weaviate_hybrid,
    list_weaviate_data,
    get_weaviate_object_count
)
from typing import Dict
from tools.prompts import create_prompt, list_prompts, get_prompt, update_prompt, delete_prompt
from tools.skills import save_skill, list_skills, get_skill, update_skill, delete_skill, execute_skill
from typing import Optional
from pydantic import Field
from mcp.server.transport_security import TransportSecuritySettings
import inspect
from starlette.responses import JSONResponse
from starlette.routing import Route
from utils.auth import check_access
from tools.js_sandbox import run_javascript_code
from tools.scheduler import schedule_api_call, start_scheduler
from tools.context import save_context, get_context, list_contexts
from tools.api import api_call
from tools.web_search import exa_search, exa_get_contents, parallel_search, parallel_get_contents
from pathlib import Path
import asyncio
from mcp.server.fastmcp import FastMCP, Context
import os
from dotenv import load_dotenv
load_dotenv()


# Initialize FastMCP server
# Disable DNS rebinding protection to allow any host (tunneling)
transport_security = TransportSecuritySettings(
    enable_dns_rebinding_protection=False)
mcp = FastMCP("Agent Essentials", host="0.0.0.0", port=8787,
              transport_security=transport_security)


async def verify_api_key(context: Context):
    """Wait for API Key or simple access check."""
    # This is where you would validate a token
    # For now, we will just log the request
    # If using OAuth, you'd verify the Bearer token here
    token = context.meta.get("headers", {}).get("authorization")
    if token:
        # Placeholder verification
        await check_access(token)
    # If strict auth is needed, raise ValueError if invalid


# Register tools

@mcp.tool(
    meta={
        "ui": {
            "resourceUri": "ui://api-call-interface"
        }
    }
)
async def call_api(
    url: str = Field(description="The URL to make the API call to"),
    method: str = Field(
        "GET", description="HTTP method to use (GET, POST, etc.)"),
    timeout: float = Field(
        10.0, description="Timeout in seconds for the request"),
    payload: Optional[dict] = Field(
        None, description="JSON payload for POST/PUT requests"),
    headers: Optional[dict] = Field(
        None, description="HTTP headers to include in the request")
) -> dict:
    """Make an API call to a specified URL."""
    return await api_call(url, method, timeout, payload, headers)


@mcp.tool()
async def save_global_context(
    key: str = Field(description="The key to save the context under"),
    content: str = Field(description="The markdown content to save"),
    summary: str = Field("", description="Short description of what changed in this version")
) -> str:
    """Save a new version of a context document. Each save is versioned — previous versions are preserved."""
    return save_context(key, content, summary)


@mcp.tool()
async def get_global_context(
    key: str = Field(description="The key of the context to retrieve")
) -> str:
    """Retrieve context from global storage by key."""
    return get_context(key)


@mcp.tool()
async def list_global_contexts(
    dummy: Optional[str] = Field(None, description="Dummy argument, leave empty")
) -> str:
    """List all available global context keys."""
    return list_contexts()


@mcp.tool()
async def schedule_api(
    url: str = Field(description="The URL to make the API call to"),
    run_date: str = Field(
        description="Date/time to run the task (ISO 8601 format)"),
    method: str = Field("GET", description="HTTP method to use"),
    timeout: float = Field(10.0, description="Timeout in seconds"),
    payload: Optional[dict] = Field(None, description="JSON payload"),
    headers: Optional[dict] = Field(
        None, description="HTTP headers to include in the request"),
    timezone: str = Field("UTC", description="Timezone for the scheduled time")
) -> str:
    """Schedule an API call for a future time."""
    return schedule_api_call(url, run_date, method, timeout, payload, headers, timezone)


@mcp.tool()
async def execute_javascript(
    code: str = Field(description="The JavaScript code string to execute"),
    memory_limit_mb: int = Field(
        64, description="Max RAM (Heap) in Megabytes"),
    max_run_time_ms: int = Field(
        2000, description="Max execution time in milliseconds before SIGKILL"),
    allow_internet: bool = Field(
        False, description="Whether the code can use fetch and network resources"),
    fs_access_folder: Optional[str] = Field(
        None, description="Absolute path to the allowed directory"),
    fs_read: bool = Field(
        False, description="Allow read access to the folder"),
    fs_write: bool = Field(
        False, description="Allow write access to the folder"),
    function_name: Optional[str] = Field(
        None, description="Optional name of the function to call"),
    args: Optional[list] = Field(
        None, description="Optional list of arguments to pass to the function")
) -> dict:
    """Execute JavaScript code in the secure Deno sandbox.

    The sandbox has access to the following built-in async functions:
    - weaviate_search(query_text, limit=10, offset=0)
    - skill_execute(skill_id, args)
    - api_call(url, method='GET', timeout=10.0, payload=null, headers=null)
    - get_global_context(key)
    - save_global_context(key, content)

    Remember to use `await` when calling these functions!
    """
    return await run_javascript_code(
        code=code,
        memory_limit_mb=memory_limit_mb,
        max_run_time_ms=max_run_time_ms,
        allow_internet=allow_internet,
        fs_access_folder=fs_access_folder,
        fs_read=fs_read,
        fs_write=fs_write,
        function_name=function_name,
        args=args
    )


@mcp.tool()
async def weaviate_list_collections(
    dummy: Optional[str] = Field(None, description="Dummy argument, leave empty")
) -> list[str]:
    """List all available collections in Weaviate."""
    return list_weaviate_collections()


@mcp.tool()
async def weaviate_create_collection(
    collection_name: str = Field(
        description="Name of the collection to create"),
    vector_dim: int = Field(1024, description="Expected embedding dimension")
) -> str:
    """Create a new collection in Weaviate if it does not already exist."""
    return create_weaviate_collection(collection_name, vector_dim)


@mcp.tool()
async def weaviate_delete_collection(
    collection_name: str = Field(
        description="Name of the collection to delete")
) -> str:
    """Delete an entire collection and all its objects from Weaviate."""
    return delete_weaviate_collection(collection_name)


@mcp.tool()
async def weaviate_add_data(
    collection_name: str = Field(description="Name of the collection"),
    text: str = Field(
        description="The text content to ingest. Will be automatically chunked and embedded."),
    metadata: Optional[dict] = Field(
        None, description="Optional metadata key-value pairs attached to every inserted chunk"),
    chunking_method: str = Field(
        "token", description="Chunking strategy: 'token' (BPE token-level, recommended) or 'char' (character-level)"),
    chunk_size: int = Field(
        512, description="Max tokens per chunk for 'token' method, or max characters for 'char' method"),
    overlap: int = Field(
        64, description="Number of tokens/characters overlapping between consecutive chunks"),
    vector: Optional[list[float]] = Field(
        None, description="Pre-computed embedding vector. If supplied, chunking and auto-embedding are skipped and the text is inserted as a single object.")
) -> dict:
    """Chunk text, embed each chunk automatically, and insert all chunks into Weaviate.

    By default uses token-level chunking (TokenChunker, chunk_size=512, overlap=64) and
    the local Ollama qwen3-embedding:0.6b model to generate vectors. Each chunk is stored
    as a separate Weaviate object with chunk_index / total_chunks metadata appended.

    If a pre-computed *vector* is supplied the chunking/embedding step is skipped and the
    text is inserted as a single object (backwards-compatible mode).
    """
    return add_weaviate_data(
        collection_name,
        text,
        metadata=metadata,
        chunking_method=chunking_method,
        chunk_size=chunk_size,
        overlap=overlap,
        vector=vector,
    )


@mcp.tool()
async def weaviate_update_data(
    collection_name: str = Field(description="Name of the collection"),
    object_id: str = Field(description="UUID of the object to update"),
    text: Optional[str] = Field(None, description="New text value"),
    vector: Optional[list[float]] = Field(
        None, description="New embedding vector"),
    metadata: Optional[dict] = Field(
        None, description="New metadata dictionary")
) -> str:
    """Update an existing object's properties or vector in Weaviate."""
    return update_weaviate_data(collection_name, object_id, text, vector, metadata)


@mcp.tool()
async def weaviate_delete_data(
    collection_name: str = Field(description="Name of the collection"),
    object_id: str = Field(description="UUID of the object to delete")
) -> str:
    """Delete an object by its UUID from Weaviate."""
    return delete_weaviate_data(collection_name, object_id)


@mcp.tool()
async def weaviate_search_data(
    collection_name: str = Field(description="Name of the collection"),
    query_text: str = Field(
        description="Plain-text query — automatically embedded before the vector search"),
    limit: int = Field(10, description="Maximum number of results to return"),
    offset: int = Field(
        0, description="Number of results to skip (pagination)")
) -> list[dict]:
    """Embed a plain-text query and perform a vector similarity search in Weaviate."""
    return search_weaviate_data(collection_name, query_text, limit, offset)


@mcp.tool()
async def weaviate_search_keyword(
    collection_name: str = Field(description="Name of the collection"),
    query_text: str = Field(description="The keyword text to search for"),
    limit: int = Field(10, description="Maximum number of results to return"),
    offset: int = Field(
        0, description="Number of results to skip (pagination)")
) -> list[dict]:
    """Perform a keyword (BM25) search in a Weaviate collection."""
    return search_weaviate_keyword(collection_name, query_text, limit, offset)


@mcp.tool()
async def weaviate_search_hybrid(
    collection_name: str = Field(description="Name of the collection"),
    query_text: str = Field(
        description="Plain-text query — automatically embedded for the vector component of the hybrid search"),
    alpha: float = Field(
        0.5, description="Weighting between vector and keyword search (0=BM25 only, 1=vector only, 0.5=equal)"),
    limit: int = Field(10, description="Maximum number of results to return"),
    offset: int = Field(
        0, description="Number of results to skip (pagination)")
) -> list[dict]:
    """Embed a plain-text query and perform a hybrid (keyword + vector) search in Weaviate."""
    return search_weaviate_hybrid(collection_name, query_text, alpha, limit, offset)


@mcp.tool()
async def weaviate_list_data(
    collection_name: str = Field(description="Name of the collection"),
    limit: int = Field(
        50, description="Maximum number of results to return per page"),
    offset: int = Field(
        0, description="Number of results to skip (pagination)")
) -> list[dict]:
    """List items in a Weaviate collection with pagination."""
    return list_weaviate_data(collection_name, limit, offset)


@mcp.tool()
async def weaviate_count_objects(
    collection_name: str = Field(description="Name of the collection")
) -> int:
    """Count total objects in a Weaviate collection."""
    return get_weaviate_object_count(collection_name)


@mcp.tool()
async def skill_save(
    name: str = Field(description="Short name for the skill"),
    description: str = Field(
        description="What the skill does and when to use it"),
    skill_type: str = Field(
        "code", description="Execution type: 'code' (runs JS in Deno sandbox) or 'api' (makes an HTTP request)"),
    code: Optional[str] = Field(
        None, description="(code skills) The JavaScript code to save as a reusable skill"),
    function_call_instructions: Optional[str] = Field(
        None, description="Instructions for the agent on how to call this skill — for code skills: function name + args; for api skills: which {{placeholders}} to fill and their types"),
    api_url: Optional[str] = Field(
        None, description="(api skills) The endpoint URL, may contain {{placeholder}} tokens"),
    api_method: Optional[str] = Field(
        "GET", description="(api skills) HTTP method: GET, POST, PUT, PATCH, DELETE"),
    api_headers: Optional[dict] = Field(
        None, description="(api skills) Static headers dict, e.g. auth tokens or content-type overrides"),
    api_body_template: Optional[str] = Field(
        None, description="(api skills) JSON body template with {{placeholder}} tokens that are filled from api_args at execution time")
) -> dict:
    """Save a reusable skill. Use skill_type='code' for JS/Deno sandbox skills or skill_type='api' for HTTP API-calling skills.

    For code skills, the sandbox has access to built-in async functions:
    - weaviate_search(query_text, limit=10, offset=0)
    - skill_execute(skill_id, args_dict)
    - api_call(url, method='GET', timeout=10.0, payload=null, headers=null)
    - get_global_context(key)
    - save_global_context(key, content)

    Remember to use `await` when calling these functions!
    """
    return save_skill(
        name=name,
        description=description,
        skill_type=skill_type,
        code=code,
        function_call_instructions=function_call_instructions,
        api_url=api_url,
        api_method=api_method,
        api_headers=api_headers,
        api_body_template=api_body_template,
    )


@mcp.tool()
async def skill_list(
    dummy: Optional[str] = Field(None, description="Dummy argument, leave empty")
) -> list:
    """List all saved skills (id, name, description, skill_type, api_url, function_call_instructions, etc.). Use skill_get to retrieve full code or body template."""
    return list_skills()


@mcp.tool()
async def skill_get(
    skill_id: str = Field(description="The UUID of the skill to retrieve"),
    include_full: bool = Field(
        False, description="Set to True to include the full code (code skills) or api_body_template (api skills). Default is False — useful for reading the skill's intent before executing.")
) -> dict:
    """Get a saved skill by ID. By default returns lightweight info; set include_full=True to also get the code or API body template."""
    return get_skill(skill_id, include_full=include_full)


@mcp.tool()
async def skill_update(
    skill_id: str = Field(description="The UUID of the skill to update"),
    name: Optional[str] = Field(None, description="New name for the skill"),
    description: Optional[str] = Field(None, description="New description"),
    skill_type: Optional[str] = Field(
        None, description="Change execution type: 'code' or 'api'"),
    code: Optional[str] = Field(
        None, description="New JavaScript code (code skills)"),
    function_call_instructions: Optional[str] = Field(
        None, description="New function call / placeholder instructions"),
    api_url: Optional[str] = Field(
        None, description="New endpoint URL (api skills)"),
    api_method: Optional[str] = Field(
        None, description="New HTTP method (api skills)"),
    api_headers: Optional[dict] = Field(
        None, description="New static headers dict (api skills)"),
    api_body_template: Optional[str] = Field(
        None, description="New body template with {{placeholders}} (api skills)")
) -> dict:
    """Edit an existing skill's fields. Only provided values are changed."""
    return update_skill(
        skill_id,
        name=name,
        description=description,
        skill_type=skill_type,
        code=code,
        function_call_instructions=function_call_instructions,
        api_url=api_url,
        api_method=api_method,
        api_headers=api_headers,
        api_body_template=api_body_template,
    )


@mcp.tool()
async def skill_delete(
    skill_id: str = Field(description="The UUID of the skill to delete")
) -> dict:
    """Delete a saved skill by its ID."""
    return delete_skill(skill_id)


@mcp.tool()
async def skill_execute(
    skill_id: str = Field(description="The UUID of the saved skill to run"),
    # ---- code skill args ----
    function_name: Optional[str] = Field(
        None, description="(code skills) Name of the JS function to call. Check function_call_instructions on the skill."),
    args: Optional[list] = Field(
        None, description="(code skills) Positional arguments list for the function."),
    memory_limit_mb: int = Field(
        64, description="(code skills) Max RAM in MB for the Deno sandbox"),
    max_run_time_ms: int = Field(
        2000, description="(code skills) Max execution time in milliseconds"),
    allow_internet: bool = Field(
        False, description="(code skills) Whether the sandbox code can make network requests"),
    # ---- api skill args ----
    api_args: Optional[dict] = Field(
        None, description="(api skills) Key-value pairs to substitute into the URL and body template {{placeholders}}, e.g. {\"city\": \"London\", \"units\": \"metric\"}")
) -> dict:
    """Execute a saved skill by its ID. Automatically routes to code execution (Deno sandbox) or API call based on the skill's skill_type. Read skill_get first to understand what arguments are needed."""
    return await execute_skill(
        skill_id,
        function_name=function_name,
        args=args,
        memory_limit_mb=memory_limit_mb,
        max_run_time_ms=max_run_time_ms,
        allow_internet=allow_internet,
        api_args=api_args,
    )


@mcp.tool()
async def prompt_create(
    name: str = Field(description="Short name for the prompt"),
    prompt: str = Field(description="The actual prompt text"),
    description: Optional[str] = Field(
        None, description="Describe the purpose of the prompt"),
    status: str = Field(
        "published", description="The status of the prompt (e.g. published)")
) -> dict:
    """Save a new prompt to Directus."""
    return create_prompt(
        name=name,
        prompt=prompt,
        description=description,
        status=status,
    )


@mcp.tool()
async def prompt_list(
    limit: int = Field(50, description="Maximum number of prompts to return"),
    offset: int = Field(
        0, description="Number of results to skip (pagination)")
) -> list:
    """List saved prompts (id, name, description, prompt, status, etc.) with pagination."""
    return list_prompts(limit, offset)


@mcp.tool()
async def prompt_get(
    prompt_id: str = Field(description="The UUID of the prompt to retrieve")
) -> dict:
    """Get a saved prompt by ID."""
    return get_prompt(prompt_id)


@mcp.tool()
async def prompt_update(
    prompt_id: str = Field(description="The UUID of the prompt to update"),
    name: Optional[str] = Field(None, description="New name for the prompt"),
    prompt: Optional[str] = Field(None, description="New prompt text"),
    description: Optional[str] = Field(None, description="New description"),
    status: Optional[str] = Field(None, description="New status")
) -> dict:
    """Edit an existing prompt's fields. Only provided values are changed."""
    return update_prompt(
        prompt_id,
        name=name,
        prompt=prompt,
        description=description,
        status=status,
    )


@mcp.tool()
async def prompt_delete(
    prompt_id: str = Field(description="The UUID of the prompt to delete")
) -> dict:
    """Delete a saved prompt by its ID."""
    return delete_prompt(prompt_id)

# ---------------------------------------------------------------------------
# Dynamic Function Management Tools  (evolving_backend /api/_fn/*)
# ---------------------------------------------------------------------------

@mcp.tool()
async def fn_list_all(
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token (e.g. 'Bearer xyz'). Auto-injected from evolve-auth header when present.")
) -> list:
    """List all dynamic functions registered in the evolving backend."""
    return fn_list(evolve_auth)


@mcp.tool()
async def fn_get_one(
    fn_id: str = Field(description="ID of the function to retrieve"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Get a single dynamic function by its ID."""
    return fn_get(fn_id, evolve_auth)


@mcp.tool()
async def fn_create_new(
    name: str = Field(description="Unique function name (used as identifier and in ctx.call())"),
    code: str = Field(description="JavaScript function body. Must be named `async function <name>(ctx) { ... }`. ctx has: ctx.directus, ctx.req.{params,query,body}, ctx.call(name), ctx.env"),
    description: Optional[str] = Field(None, description="What this function does"),
    imports: Optional[list] = Field(None, description="ESM import statements as strings, e.g. ['import _ from \"https://cdn.skypack.dev/lodash\"']"),
    deps: Optional[list] = Field(None, description="Names of other registered functions this one depends on (resolved at compile time)"),
    is_endpoint: bool = Field(False, description="Expose as an HTTP endpoint at /api/d/<endpoint_path>"),
    endpoint_method: Optional[str] = Field(None, description="HTTP method: GET, POST, PUT, PATCH, DELETE"),
    endpoint_path: Optional[str] = Field(None, description="URL path, e.g. /products or /products/:id"),
    status: str = Field("published", description="'published' to activate immediately, 'draft' to save without activating"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Create a new dynamic function in the evolving backend. If is_endpoint=true the function is immediately available at GET/POST /api/d/<endpoint_path>."""
    return fn_create(
        name=name, code=code, description=description,
        imports=imports, deps=deps, is_endpoint=is_endpoint,
        endpoint_method=endpoint_method, endpoint_path=endpoint_path,
        status=status, evolve_auth=evolve_auth,
    )


@mcp.tool()
async def fn_update_existing(
    fn_id: str = Field(description="ID of the function to update"),
    name: Optional[str] = Field(None, description="New name"),
    code: Optional[str] = Field(None, description="New JavaScript function body"),
    description: Optional[str] = Field(None, description="New description"),
    imports: Optional[list] = Field(None, description="New ESM import list"),
    deps: Optional[list] = Field(None, description="New dependency names list"),
    is_endpoint: Optional[bool] = Field(None, description="Toggle endpoint exposure"),
    endpoint_method: Optional[str] = Field(None, description="New HTTP method"),
    endpoint_path: Optional[str] = Field(None, description="New URL path"),
    status: Optional[str] = Field(None, description="New status: published or draft"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Update fields on an existing dynamic function. Only provided values are changed. Triggers recompile automatically."""
    return fn_update(
        fn_id=fn_id, name=name, code=code, description=description,
        imports=imports, deps=deps, is_endpoint=is_endpoint,
        endpoint_method=endpoint_method, endpoint_path=endpoint_path,
        status=status, evolve_auth=evolve_auth,
    )


@mcp.tool()
async def fn_delete_one(
    fn_id: str = Field(description="ID of the function to delete"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Delete a dynamic function by its ID."""
    return fn_delete(fn_id, evolve_auth)


@mcp.tool()
async def fn_test_run(
    fn_id: str = Field(description="ID of the function to test"),
    params: Optional[dict] = Field(None, description="URL path params, e.g. {'id': '123'}"),
    query: Optional[dict] = Field(None, description="Query string params, e.g. {'category': 'shoes'}"),
    body: Optional[dict] = Field(None, description="Request body for POST/PUT functions"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Test-run a compiled dynamic function with sample input without hitting the public endpoint."""
    return fn_test(fn_id, params, query, body, evolve_auth)


@mcp.tool()
async def fn_reload_all(
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Force the evolving backend to recompile and reload all dynamic functions from Directus."""
    return fn_reload(evolve_auth)


@mcp.tool()
async def fn_list_routes(
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> list:
    """List all currently active dynamic HTTP routes (method + path) in the evolving backend."""
    return fn_routes(evolve_auth)


@mcp.tool()
async def directus_api(
    path: str = Field(description="Directus API path relative to base URL. Examples: '/collections', '/items/products', '/fields/products', '/users', '/roles', '/permissions'"),
    method: str = Field("GET", description="HTTP method: GET, POST, PATCH, DELETE"),
    body: Optional[dict] = Field(None, description="Request body for POST/PATCH. For creating a collection pass the full Directus collection schema."),
    params: Optional[dict] = Field(None, description="Query parameters, e.g. {'filter[status][_eq]': 'published', 'limit': 10}"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Full passthrough to the Directus REST API. Use this to create/modify collections (tables), manage fields, insert or query items, handle users/roles/permissions, or do anything else the Directus API supports. Refer to https://docs.directus.io/reference/introduction.html for available endpoints."""
    return directus_request(path=path, method=method, body=body, params=params, evolve_auth=evolve_auth)


# ---------------------------------------------------------------------------
# Schema Management Tools
# ---------------------------------------------------------------------------

@mcp.tool()
async def schema_snapshot(
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Full schema snapshot — all user collections, fields, and relations in one call. Use this to orient yourself at the start of a build session."""
    return _schema_snapshot(evolve_auth)


@mcp.tool()
async def schema_list_collections(
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> list:
    """List all non-system collections with their name and note. Faster than schema_snapshot when you only need collection names."""
    return _schema_list_collections(evolve_auth)


@mcp.tool()
async def schema_get_collection(
    collection: str = Field(description="Collection name to inspect"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Get full field definitions and relations for a single collection. Use before writing functions that query this collection."""
    return _schema_get_collection(collection, evolve_auth)


@mcp.tool()
async def schema_list_relations(
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> list:
    """List all foreign key / M2O / O2M relationships across all user collections."""
    return _schema_list_relations(evolve_auth)


@mcp.tool()
async def schema_create_collection(
    collection: str = Field(description="Collection name (snake_case, e.g. 'support_tickets')"),
    note: str = Field("", description="Short description of what this collection stores"),
    fields: Optional[list] = Field(
        None,
        description=(
            "List of field dicts: [{field, type, required?, default?, note?}]. "
            "Common types: string, text, integer, float, boolean, timestamp, date, uuid, json. "
            "A UUID primary key `id` is auto-added if not included."
        )
    ),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Create a new Directus collection with optional fields. Requires admin token. Always confirm with the user before calling."""
    return _schema_create_collection(collection, note, fields, evolve_auth)


@mcp.tool()
async def schema_add_field(
    collection: str = Field(description="Collection to add the field to"),
    field: str = Field(description="Field name (snake_case)"),
    type: str = Field(description="Field type: string | text | integer | float | boolean | timestamp | date | uuid | json"),
    required: bool = Field(False, description="Whether the field is required (non-nullable)"),
    default: Optional[str] = Field(None, description="Default value for the field"),
    note: str = Field("", description="Short description of this field"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Add a new field to an existing Directus collection. Requires admin token."""
    return _schema_add_field(collection, field, type, required, default, note, evolve_auth)


@mcp.tool()
async def schema_update_field(
    collection: str = Field(description="Collection name"),
    field: str = Field(description="Field name to update"),
    note: Optional[str] = Field(None, description="New description for the field"),
    required: Optional[bool] = Field(None, description="Change required/nullable setting"),
    default: Optional[str] = Field(None, description="New default value"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Update metadata on an existing field (note, required, default). Requires admin token."""
    return _schema_update_field(collection, field, note, required, default, evolve_auth)


@mcp.tool()
async def schema_delete_field(
    collection: str = Field(description="Collection name"),
    field: str = Field(description="Field name to delete"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """
    Delete a field from a collection. IRREVERSIBLE — all data in this field is permanently lost.
    ALWAYS confirm with the user before calling this tool.
    """
    return _schema_delete_field(collection, field, evolve_auth)


@mcp.tool()
async def schema_delete_collection(
    collection: str = Field(description="Collection name to delete"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """
    Delete an entire collection and all its data. IRREVERSIBLE.
    ALWAYS confirm with the user before calling this tool.
    """
    return _schema_delete_collection(collection, evolve_auth)


# ---------------------------------------------------------------------------
# Project Context Tools
# ---------------------------------------------------------------------------

@mcp.tool()
async def project_context_get(
    dummy: Optional[str] = Field(None, description="Leave empty")
) -> str:
    """
    Read the full project context document — data model, built features, decisions, access config.
    Call this at the start of any build or feature conversation to orient yourself without
    making multiple discovery API calls.
    """
    return _project_context_get()


@mcp.tool()
async def project_context_update(
    section: str = Field(
        description=(
            "Which section to update. One of: 'Project', 'Data Model', "
            "'Dynamic Functions & Endpoints', 'UI Pages Built', "
            "'Decisions & Notes', 'Access & Environment'"
        )
    ),
    content: str = Field(description="New markdown content for this section (no ## header needed)")
) -> str:
    """
    Update a section of the project context document.
    Call this after building a new feature, adding schema, or recording a decision
    so the context stays accurate for future sessions.
    """
    return _project_context_update(section, content)


@mcp.tool()
async def project_context_refresh_schema(
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> str:
    """
    Fetch the live Directus schema and regenerate the 'Data Model' section of the project context.
    Call this manually after a batch of schema changes (create_collection, add_field, etc.).
    """
    return _project_context_refresh_schema(evolve_auth)




# ---------------------------------------------------------------------------
# UI Definition Tools  (YAML-driven declarative UI stored in Directus)
# ---------------------------------------------------------------------------

@mcp.tool()
async def ui_definition_load(
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Load the current (latest) UI definition YAML. Returns {id, version, yaml_content, summary}. Read this before making edits so you can patch only what's needed."""
    return ui_definition_get(evolve_auth)


@mcp.tool()
async def ui_definition_update(
    yaml_content: str = Field(description="The complete updated YAML string. Must be valid YAML conforming to the UI definition schema: global_store, layout, pages, data_sources, mutations."),
    summary: str = Field("", description="Short changelog summary, e.g. 'Added products table to inventory page'"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Save a new version of the UI definition YAML. The UI hot-reloads within ~10 seconds automatically. Always call ui_definition_load first to get the current YAML before editing."""
    return ui_definition_save(yaml_content=yaml_content, summary=summary, evolve_auth=evolve_auth)


@mcp.tool()
async def ui_definition_list_versions(
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> list:
    """List all saved UI definition versions with id, version number, summary, and date_created."""
    return ui_definition_versions(evolve_auth)


@mcp.tool()
async def ui_definition_load_version(
    version_id: str = Field(description="UUID of the version to load"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Load a specific historical UI definition version by its ID."""
    return ui_definition_get_version(version_id, evolve_auth)


@mcp.tool()
async def ui_definition_rollback(
    version_id: str = Field(description="UUID of the version to restore"),
    evolve_auth: Optional[str] = Field(None, description="Directus Bearer token. Auto-injected from evolve-auth header when present.")
) -> dict:
    """Restore a previous UI definition version. Creates a new version copy so history is preserved."""
    return ui_definition_restore(version_id, evolve_auth)


# ---------------------------------------------------------------------------
# Web Search & Content Extraction Tools
# ---------------------------------------------------------------------------

@mcp.tool()
async def search_exa(
    query: str = Field(description="The search query"),
    num_results: int = Field(10, description="Number of results to return (max 100)"),
    search_type: str = Field("auto", description="Search type: auto, neural, fast, deep, or instant"),
    category: Optional[str] = Field(None, description="Filter by category: company, research paper, news, tweet, personal site, financial report, people"),
    include_domains: Optional[list] = Field(None, description="Only include results from these domains"),
    exclude_domains: Optional[list] = Field(None, description="Exclude results from these domains"),
    start_published_date: Optional[str] = Field(None, description="Filter results published after this date (ISO 8601)"),
    end_published_date: Optional[str] = Field(None, description="Filter results published before this date (ISO 8601)"),
    include_text_content: bool = Field(False, description="Include full text content in search results"),
) -> dict:
    """Search the web using Exa AI. Returns relevant web pages with titles, URLs, and optionally text content."""
    return await exa_search(
        query=query,
        num_results=num_results,
        search_type=search_type,
        category=category,
        include_domains=include_domains,
        exclude_domains=exclude_domains,
        start_published_date=start_published_date,
        end_published_date=end_published_date,
        include_text_content=include_text_content,
    )


@mcp.tool()
async def fetch_exa(
    urls: list = Field(description="List of URLs to fetch content from"),
    text: bool = Field(True, description="Extract clean text content"),
    max_characters: Optional[int] = Field(None, description="Max characters of text to return per URL"),
    summary: bool = Field(False, description="Generate a summary of each page"),
    summary_query: Optional[str] = Field(None, description="Focus the summary on this query"),
    highlights: bool = Field(False, description="Extract relevant highlights from each page"),
    highlights_query: Optional[str] = Field(None, description="Focus highlights on this query"),
    subpages: int = Field(0, description="Number of subpages to also crawl per URL"),
) -> dict:
    """Fetch and extract clean content from URLs using Exa AI. Supports text extraction, summaries, and highlights."""
    return await exa_get_contents(
        urls=urls,
        text=text,
        max_characters=max_characters,
        summary=summary,
        summary_query=summary_query,
        highlights=highlights,
        highlights_query=highlights_query,
        subpages=subpages,
    )


@mcp.tool()
async def search_parallel(
    query: str = Field(description="The search objective / query"),
    max_results: int = Field(10, description="Maximum number of results to return"),
    search_queries: Optional[list] = Field(None, description="Optional list of specific search queries to run (defaults to the main query)"),
    max_chars_per_result: int = Field(10000, description="Max characters of excerpts per result"),
) -> dict:
    """Search the web using Parallel AI. Returns web pages with excerpts relevant to your objective."""
    return await parallel_search(
        query=query,
        max_results=max_results,
        search_queries=search_queries,
        max_chars_per_result=max_chars_per_result,
    )


@mcp.tool()
async def fetch_parallel(
    urls: list = Field(description="List of URLs to extract content from"),
    objective: Optional[str] = Field(None, description="Focus the extraction on this objective/question"),
    excerpts: bool = Field(True, description="Return concise excerpts from the pages"),
    full_content: bool = Field(False, description="Return full page content instead of just excerpts"),
) -> dict:
    """Fetch and extract content from URLs using Parallel AI. Supports objective-focused extraction."""
    return await parallel_get_contents(
        urls=urls,
        objective=objective,
        excerpts=excerpts,
        full_content=full_content,
    )


# Register resources


@mcp.resource("context://global/list")
def list_contexts_resource() -> str:
    """Get a list of all available global contexts."""
    return list_contexts()


@mcp.resource(
    "ui://api-call-interface",
    mime_type="text/html;profile=mcp-app",
    meta={
        "ui": {
            "domain": "localhost",
            "csp": {
                "connectDomains": [],
                "resourceDomains": [],
                "frameDomains": []
            }
        }
    }
)
def api_call_ui() -> str:
    """UI widget for making API calls."""
    ui_path = Path(__file__).parent / "ui_apps" / "api_call.html"
    return ui_path.read_text()


# ---------------------------------------------------------------------------
# Sandbox -> Host Tool Calling RPC
# ---------------------------------------------------------------------------
SANDBOX_ALLOWED_TOOLS = {
    "weaviate_search": search_weaviate_data,
    "weaviate_search_keyword": search_weaviate_keyword,
    "weaviate_search_hybrid": search_weaviate_hybrid,
    "weaviate_add_data": add_weaviate_data,
    "skill_execute": execute_skill,
    "api_call": api_call,
    "get_global_context": get_context,
    "save_global_context": save_context,
}


async def sandbox_execute_tool(request):
    """Internal endpoint strictly for Deno sandbox to invoke host tools over loopback."""
    try:
        data = await request.json()
        tool_name = data.get("toolName")
        args = data.get("args", {})
        call_stack = data.get("callStack", [])

        if tool_name not in SANDBOX_ALLOWED_TOOLS:
            return JSONResponse({"error": f"Tool '{tool_name}' not allowed in sandbox"}, status_code=403)

        if tool_name == "skill_execute":
            args["call_stack"] = call_stack

        func = SANDBOX_ALLOWED_TOOLS[tool_name]
        if inspect.iscoroutinefunction(func):
            result = await func(**args)
        else:
            result = func(**args)

        return JSONResponse({"result": result})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


if __name__ == "__main__":
    async def main():
        import uvicorn
        from starlette.middleware.cors import CORSMiddleware
        from starlette.applications import Starlette
        from starlette.routing import Mount, Route

        # Start the scheduler
        start_scheduler()

        # Get the underlying Starlette app
        # We need to pass the mount path if we want to mount it at a specific path,
        # but here we are running it at the root/default paths configured in FastMCP
        sse = mcp.sse_app()
        http = mcp.streamable_http_app()

        starlette_app = Starlette(routes=[
            Mount("/mcp", app=http),   # Streamable HTTP at /mcp
            Mount("/", app=sse),       # SSE handles /sse and /messages
        ])

        # Mount the sandbox IPC endpoint
        starlette_app.routes.append(Route("/sandbox/execute-tool",
                                    sandbox_execute_tool, methods=["POST"]))

        # Add CORS middleware to the Starlette app
        starlette_app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # ---------------------------------------------------------------------------
        # evolve-auth ASGI middleware — outermost layer.
        # Captures the `evolve-auth` request header (already "Bearer <token>")
        # and stores it in evolve_auth_ctx so fn_* tools read it transparently.
        # Works for both the initial SSE GET and each /messages POST.
        # ---------------------------------------------------------------------------
        class EvolveAuthMiddleware:
            def __init__(self, inner_app):
                self._app = inner_app

            async def __call__(self, scope, receive, send):
                if scope["type"] == "http":
                    headers = dict(scope.get("headers", []))
                    token = headers.get(b"evolve-auth", b"").decode() or None
                    if not token:
                        import json as _json
                        body = _json.dumps({"error": "evolve-auth header is required"}).encode()
                        await send({"type": "http.response.start", "status": 401, "headers": [
                            [b"content-type", b"application/json"],
                            [b"content-length", str(len(body)).encode()],
                        ]})
                        await send({"type": "http.response.body", "body": body})
                        return
                    token_var = evolve_auth_ctx.set(token)
                    try:
                        await self._app(scope, receive, send)
                    finally:
                        evolve_auth_ctx.reset(token_var)
                else:
                    await self._app(scope, receive, send)

        app = EvolveAuthMiddleware(starlette_app)

        # Run the server
        config = uvicorn.Config(app, host="0.0.0.0", port=8787)
        server = uvicorn.Server(config)
        await server.serve()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
