"""
LangGraph agent with explicit graph definition and MemorySaver checkpointer.

Connects to the MCP server on port 8787 (SSE), loads all tools,
and uses ChatOpenAI pointed at the LiteLLM proxy.
"""

import os
from dotenv import load_dotenv

load_dotenv()

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph

from agent.state import AgentState

# ---------------------------------------------------------------------------
# LLM — defaults to ChatOllama (direct, handles <think> tags natively).
# Set USE_LITELLM=true in .env to route through the LiteLLM proxy instead.
# ---------------------------------------------------------------------------

_model = os.environ["MODEL"]
_use_litellm = os.environ.get("USE_LITELLM", "false").lower() == "true"

if _use_litellm:
    llm = ChatOpenAI(
        model=_model,
        openai_api_base=os.environ["LITELLM_URL"],
        openai_api_key=os.environ["LITELLM_KEY"],
    )
else:
    llm = ChatOllama(
        model=_model,
        base_url=os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
    )

# ---------------------------------------------------------------------------
# MCP server configs + auth-forwarding config
# ---------------------------------------------------------------------------

# Base MCP server configurations (no auth headers)
mcp_port = os.environ.get("MCP_PORT", "8787")
MCP_SERVERS: dict = {
    "agent_essentials": {
        "url": f"http://localhost:{mcp_port}/sse",
        "transport": "sse",
    }
}

# Which servers should receive the evolve-auth header (forwarded Directus token).
# Remove a server name from this set to stop forwarding the token to it.
MCP_EVOLVE_AUTH_SERVERS: set[str] = {"agent_essentials"}


def _build_mcp_config(evolve_auth: str | None) -> dict:
    """Inject evolve-auth header into the configured MCP servers."""
    config = {}
    for name, server_cfg in MCP_SERVERS.items():
        entry = dict(server_cfg)
        if evolve_auth and name in MCP_EVOLVE_AUTH_SERVERS:
            entry["headers"] = {**entry.get("headers", {}), "evolve-auth": evolve_auth}
        config[name] = entry
    return config


# Shared checkpointer — persists conversation memory across per-request graph instances
_checkpointer = MemorySaver()

# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

def should_continue(state: AgentState) -> str:
    """Route to tools if the last message has tool calls, else end."""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


import httpx

def get_project_context() -> str:
    return ""

def get_system_prompt() -> str:
    return "You are a helpful Superior RAG Optimizer assistant with access to tools."


def _normalize_messages(messages: list) -> list:
    """Flatten ToolMessage content blocks to a JSON array string.

    langchain-mcp-adapters converts MCP list results to content blocks:
        ["Thinking"]  →  [{"type": "text", "text": "Thinking", "id": "lc_..."}]

    Models (especially extended-thinking ones) loop when they receive this
    as raw list content.  We normalize to an unambiguous JSON array string
    so the model clearly reads it as a tool result list, not as reasoning text.
    """
    import json as _json
    from langchain_core.messages import ToolMessage
    normalized = []
    for msg in messages:
        if isinstance(msg, ToolMessage) and isinstance(msg.content, list):
            texts = []
            for block in msg.content:
                if isinstance(block, dict) and block.get("type") == "text":
                    texts.append(block.get("text", ""))
                elif isinstance(block, str):
                    texts.append(block)
            # Format as JSON array → model sees '["Thinking"]' not just 'Thinking'
            if texts:
                flat = _json.dumps(texts, ensure_ascii=False)
            else:
                flat = str(msg.content)
            msg = ToolMessage(content=flat, tool_call_id=msg.tool_call_id, name=msg.name)
        normalized.append(msg)
    return normalized


async def call_model(state: AgentState) -> AgentState:
    """Call the LLM with the current messages."""
    messages = list(state["messages"])
    
    # Check if a SystemMessage already exists in the state
    sys_msg = next((msg for msg in messages if isinstance(msg, SystemMessage)), None)
    updates = []
    
    if not sys_msg:
        # First time: fetch system prompt + project context and merge them
        system_prompt = get_system_prompt()
        project_ctx = get_project_context()
        if project_ctx:
            full_content = f"{system_prompt}\n\n---\n## Current Project Context\n{project_ctx}"
        else:
            full_content = system_prompt
        sys_msg = SystemMessage(content=full_content, id="system_message")
        updates.append(sys_msg)
        # Prepend to the local list for the current LLM call
        messages.insert(0, sys_msg)
    else:
        # Move the existing SystemMessage to the front for the LLM call
        messages.remove(sys_msg)
        messages.insert(0, sys_msg)
        
    normalized_messages = _normalize_messages(messages)
    response = await llm_with_tools.ainvoke(normalized_messages)
    
    updates.append(response)
    return {"messages": updates}


# ---------------------------------------------------------------------------
# Graph factory
# ---------------------------------------------------------------------------

async def make_graph(evolve_auth: str | None = None) -> CompiledStateGraph:
    """Build and return the compiled agent graph.

    evolve_auth: the raw 'evolve-auth' header value (e.g. 'Bearer <token>').
    Forwarded to MCP servers listed in MCP_EVOLVE_AUTH_SERVERS at transport level.
    """
    mcp_config = _build_mcp_config(evolve_auth)
    mcp_client = MultiServerMCPClient(mcp_config)
    tools = await mcp_client.get_tools()
    print(tools)

    # Bind tools to the LLM
    global llm_with_tools
    llm_with_tools = llm.bind_tools(tools)

    tool_node = ToolNode(
        tools,
        handle_tool_errors=lambda e: f"Tool call failed: {type(e).__name__}: {e}. Please check the tool's parameter names and types, then retry.",
    )

    builder = StateGraph(AgentState)

    # Nodes
    builder.add_node("agent", call_model)
    builder.add_node("tools", tool_node)

    # Edges
    builder.set_entry_point("agent")
    builder.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=_checkpointer)


# LangGraph CLI expects a callable or compiled graph at module level
graph = make_graph
