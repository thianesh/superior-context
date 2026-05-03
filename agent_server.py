"""
agent_server.py
---------------
Exposes the LangGraph agent (agent/agent.py) via two APIs:

  /v1/responses          – OpenAI Responses API (via langgraph-responses-gateway)
  /v1/chat/completions   – OpenAI Chat Completions API (LiteLLM / OpenAI SDK compat)
  /v1/models             – model list

Usage:
    uv run python agent_server.py

LiteLLM config.yaml:
    model_list:
      - model_name: agent-essentials
        litellm_params:
          model: openai/agent-essentials
          api_base: http://localhost:8777/v1
          api_key: dummy
"""

import asyncio
import json
import logging
import os
import time
import uuid

from dotenv import load_dotenv

load_dotenv()

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from agent.agent import make_graph

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_NAME = "agent-essentials"

# ---------------------------------------------------------------------------
# Build the graph once at startup
# ---------------------------------------------------------------------------

logger.info("Agent server starting. Graph will be built per-request with auth context.")

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Agent Essentials Gateway",
    description="LangGraph agent — OpenAI Responses API + Chat Completions API.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# Helper: convert OpenAI chat messages → LangChain messages
# ---------------------------------------------------------------------------

def _to_lc_messages(messages: list[dict]) -> list[BaseMessage]:
    lc = []
    for m in messages:
        role, content = m.get("role", "user"), m.get("content", "")
        if role == "system":
            lc.append(SystemMessage(content=content))
        elif role == "assistant":
            lc.append(AIMessage(content=content))
        else:
            lc.append(HumanMessage(content=content))
    return lc


def _chat_chunk(text: str, finish: str | None = None) -> str:
    """Format a single streaming SSE chunk in OpenAI chat format."""
    chunk = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "delta": {"content": text} if text else {},
                "finish_reason": finish,
            }
        ],
    }
    return f"data: {json.dumps(chunk)}\n\n"


def _extract_text(content) -> str:
    """Extract plain text from a message content that may be a string or a
    list of content blocks (extended-thinking models return structured blocks).
    Skips 'thinking'/'redacted_thinking' blocks; joins 'text' blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
                # skip thinking / redacted_thinking blocks
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p)
    return str(content)


# ---------------------------------------------------------------------------
# /v1/chat/completions  (Chat Completions API — LiteLLM compatible)
# ---------------------------------------------------------------------------

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        body = await request.json()
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": str(e)})

    messages = body.get("messages", [])
    stream = body.get("stream", False)
    thread_id = body.get("thread_id") or f"cc-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    lc_messages = _to_lc_messages(messages)

    # Pass dummy auth since we removed Directus dependency
    evolve_auth = "dummy"
    compiled_graph = await make_graph(evolve_auth)

    graph_input = {"messages": lc_messages}

    if stream:
        show_thinking = os.environ.get("STREAM_TOOLS_AS_THINKING", "false").lower() == "true"

        async def event_stream():
            from langchain_core.messages import AIMessageChunk, ToolMessage as LCToolMessage

            last_usage: dict | None = None  # populated from the final AIMessageChunk

            # Send role delta first
            role_chunk = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": MODEL_NAME,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(role_chunk)}\n\n"

            think_open    = False
            tool_call_open = False  # inside an open ```json block for a tool call

            # stream_mode="messages" yields (chunk, metadata) tuples — token by token.
            # This lets thinking/reasoning stream live instead of being buffered.
            async for chunk, metadata in compiled_graph.astream(
                graph_input, config=config, stream_mode="messages"
            ):
                # ── Tool results (ToolMessage from tools node) ────────────────
                if isinstance(chunk, LCToolMessage) and show_thinking:
                    if tool_call_open:
                        yield _chat_chunk("\n```\n\n")
                        tool_call_open = False
                    if not think_open:
                        yield _chat_chunk("<think>\n")
                        think_open = True
                    raw = _extract_text(chunk.content)
                    try:
                        parsed = json.loads(raw)
                        result_json = json.dumps(parsed, indent=2, ensure_ascii=False)
                    except Exception:
                        result_json = raw
                    yield _chat_chunk(f"**Output:**\n```json\n{result_json}\n```\n\n")
                    continue

                if not isinstance(chunk, AIMessageChunk):
                    continue

                # Track usage — accumulated by LangChain across chunks
                if getattr(chunk, "usage_metadata", None):
                    last_usage = chunk.usage_metadata

                # ── Thinking: Ollama / reasoning_content style ────────────────
                reasoning = (chunk.additional_kwargs or {}).get("reasoning_content", "")
                if reasoning:
                    if not think_open:
                        yield _chat_chunk("<think>\n")
                        think_open = True
                    yield _chat_chunk(reasoning)

                # ── Thinking: Anthropic extended-thinking style ───────────────
                if isinstance(chunk.content, list):
                    for block in chunk.content:
                        if isinstance(block, dict) and block.get("type") == "thinking":
                            text = block.get("thinking", "")
                            if text:
                                if not think_open:
                                    yield _chat_chunk("<think>\n")
                                    think_open = True
                                yield _chat_chunk(text)

                # ── Tool call chunks (show as thinking) ───────────────────────
                if show_thinking and getattr(chunk, "tool_call_chunks", None):
                    for tc in chunk.tool_call_chunks:
                        name = tc.get("name")
                        args = tc.get("args", "")
                        if name:  # first chunk of a new tool call
                            if tool_call_open:
                                yield _chat_chunk("\n```\n\n")
                            if not think_open:
                                yield _chat_chunk("<think>\n")
                                think_open = True
                            yield _chat_chunk(f"### 🔧 `{name}`\n**Input:**\n```json\n")
                            tool_call_open = True
                        if args and tool_call_open:
                            yield _chat_chunk(args)

                # ── Regular text content (final answer) ───────────────────────
                text = ""
                if isinstance(chunk.content, str):
                    text = chunk.content
                elif isinstance(chunk.content, list):
                    for block in chunk.content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            text += block.get("text", "")

                if text:
                    if tool_call_open:
                        yield _chat_chunk("\n```\n\n")
                        tool_call_open = False
                    if think_open:
                        yield _chat_chunk("</think>\n")
                        think_open = False
                    yield _chat_chunk(text)

            # Safety closes
            if tool_call_open:
                yield _chat_chunk("\n```\n\n")
            if think_open:
                yield _chat_chunk("</think>\n")

            yield _chat_chunk("", finish="stop")

            # Emit usage so the UI can track context consumption
            if last_usage:
                usage_chunk = {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": MODEL_NAME,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": last_usage.get("input_tokens", 0),
                        "completion_tokens": last_usage.get("output_tokens", 0),
                        "total_tokens": last_usage.get("total_tokens", 0),
                    },
                }
                yield f"data: {json.dumps(usage_chunk)}\n\n"

            yield "data: [DONE]\n\n"


        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    else:
        result = await compiled_graph.ainvoke(graph_input, config=config)
        ai_msg = result["messages"][-1]
        content = _extract_text(ai_msg.content) if hasattr(ai_msg, "content") else str(ai_msg)

        usage_meta = getattr(ai_msg, "usage_metadata", None) or {}
        return JSONResponse({
            "id": f"chatcmpl-{uuid.uuid4().hex[:8]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_NAME,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": usage_meta.get("input_tokens", 0),
                "completion_tokens": usage_meta.get("output_tokens", 0),
                "total_tokens": usage_meta.get("total_tokens", 0),
            },
        })


# ---------------------------------------------------------------------------
# Context info — lets the UI know the model's context window size
# ---------------------------------------------------------------------------

# Common context limits; used as fallback when LiteLLM doesn't return model info.
_CONTEXT_LIMITS: dict[str, int] = {
    "qwen2.5-coder:14b": 32768,
    "qwen3": 32768,
    "claude-3-5-sonnet": 200000,
    "claude-3-7-sonnet": 200000,
    "claude-sonnet-4": 200000,
    "gpt-4o": 128000,
    "gpt-4-turbo": 128000,
}

def _lookup_context_limit(model: str) -> int:
    for key, limit in _CONTEXT_LIMITS.items():
        if key in model.lower():
            return limit
    return 32768  # safe default


@app.get("/v1/context-info")
async def context_info():
    model = os.environ.get("MODEL", "unknown")
    litellm_url = os.environ.get("LITELLM_URL", "")
    limit = _lookup_context_limit(model)

    # Try to get accurate limit from LiteLLM model info
    if litellm_url:
        try:
            import httpx as _httpx
            async with _httpx.AsyncClient(timeout=3.0) as c:
                r = await c.get(
                    f"{litellm_url}/model/info",
                    params={"model": model},
                    headers={"Authorization": f"Bearer {os.environ.get('LITELLM_KEY', '')}"},
                )
                if r.is_success:
                    data = r.json()
                    # LiteLLM returns max_input_tokens or max_tokens
                    info = data.get("data", {}).get("model_info", {})
                    limit = info.get("max_input_tokens") or info.get("max_tokens") or limit
        except Exception:
            pass  # fall through to the lookup result

    return {"model": model, "context_limit": limit}


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    return {
        "service": "Agent Essentials Gateway",
        "endpoints": {
            "chat_completions": "/v1/chat/completions",
            "responses": "/v1/responses",
            "models": "/v1/models",
        },
    }


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    host = os.environ.get("AGENT_SERVER_HOST", "0.0.0.0")
    port = int(os.environ.get("AGENT_SERVER_PORT", "8777"))
    logger.info(f"Starting Agent Gateway on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, reload=False, log_level="info")
