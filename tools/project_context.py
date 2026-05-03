"""
tools/project_context.py
------------------------
Project context document — persistent knowledge base across sessions.

Stored in context_store/project_context.md with fixed sections:
  ## Project
  ## Data Model
  ## Dynamic Functions & Endpoints
  ## UI Pages Built
  ## Decisions & Notes
  ## Access & Environment

The agent reads this at conversation start to avoid re-discovering the
project state. It updates sections after building features or schema changes.
"""

import re
from datetime import datetime, timezone
from typing import Optional
from tools.context import get_context, save_context
from tools.functions import evolve_auth_ctx

CONTEXT_KEY = "project_context"

_DEFAULT_TEMPLATE = """\
## Project
(Not yet configured — update this section with the project name, domain, and purpose.)

## Data Model
(Not yet populated — call project_context_refresh_schema() to generate from live Directus schema.)

## Dynamic Functions & Endpoints
(No functions built yet.)

## UI Pages Built
(No pages built yet.)

## Decisions & Notes
(No decisions recorded yet.)

## Access & Environment
(No access or environment notes yet.)
"""


def project_context_get() -> str:
    """Read the full project context document. Seeds default template on first call."""
    content = get_context(CONTEXT_KEY)
    if content.startswith("Context for key"):
        save_context(CONTEXT_KEY, _DEFAULT_TEMPLATE)
        return _DEFAULT_TEMPLATE
    return content


def project_context_update(section: str, content: str) -> str:
    """
    Replace the content of a named section in the project context document.

    section: one of "Project", "Data Model", "Dynamic Functions & Endpoints",
             "UI Pages Built", "Decisions & Notes", "Access & Environment"
    content: new markdown content for that section (plain text, no ## header needed)
    """
    current = project_context_get()
    section = section.strip()

    # Match "## <section>\n<content>" up to the next "## " or end of string
    pattern = rf"(## {re.escape(section)}\n)(.*?)(?=\n## |\Z)"
    replacement = rf"\g<1>{content.strip()}"

    updated, n = re.subn(pattern, replacement, current, flags=re.DOTALL)

    if n == 0:
        # Section not found — append it
        updated = current.rstrip() + f"\n\n## {section}\n{content.strip()}\n"

    save_context(CONTEXT_KEY, updated, summary=f"Updated section: {section}")
    return f"Section '{section}' updated in project context."


def project_context_refresh_schema(evolve_auth: Optional[str] = None) -> str:
    """
    Fetch live schema from Directus and regenerate the Data Model section.
    Call this manually after a batch of schema changes.
    Requires builder or admin access to Directus.
    """
    from tools.schema import schema_list_collections, schema_get_collection

    auth = evolve_auth or evolve_auth_ctx.get()
    if not auth:
        raise ValueError("evolve-auth required to refresh schema.")

    collections = schema_list_collections(auth)

    if not collections:
        project_context_update("Data Model", "(No user collections found.)")
        return "Data Model section updated — no collections found."

    lines: list[str] = []
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines.append(f"_Last refreshed: {ts}_\n")

    for col in collections:
        name = col["name"]
        note = col.get("note", "")
        header = f"### {name}" + (f"  _{note}_" if note else "")
        lines.append(header)

        try:
            detail = schema_get_collection(name, auth)
            for f in detail.get("fields", []):
                req = " *(required)*" if f.get("required") else ""
                fnote = f" — {f['note']}" if f.get("note") else ""
                lines.append(f"  - `{f['field']}` {f.get('type', '?')}{req}{fnote}")
            for rel in detail.get("relations", []):
                lines.append(
                    f"  - `{rel['field']}` → `{rel['related_collection']}`"
                )
            if not detail.get("fields"):
                lines.append("  *(no fields)*")
        except Exception as e:
            lines.append(f"  *(could not fetch fields: {e})*")

        lines.append("")

    section_content = "\n".join(lines)
    project_context_update("Data Model", section_content)
    return f"Data Model section refreshed — {len(collections)} collections documented."
