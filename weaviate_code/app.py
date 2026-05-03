"""
app.py — Streamlit UI for Weaviate Vector Store

Run from inside the weaviate_code/ folder:
    streamlit run app.py

Pages:
  📋 List & Manage — browse, update, delete
  🔍 Search        — semantic similarity search
  ➕ Add Data      — single text or auto-chunked insert
"""

from __future__ import annotations
from tokenizer import TokenLimitExceededError
import ui_helpers as h

import sys
import os

import streamlit as st

# ---------------------------------------------------------------------------
# Path fix: ensure sibling modules are importable when run from weaviate_code/
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Weaviate Explorer",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Dark sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #12121f 100%);
        border-right: 1px solid #2a2a3e;
    }
    [data-testid="stSidebar"] * { color: #c8c8e8 !important; }
    [data-testid="stSidebar"] .stButton > button {
        color: #c8c8e8 !important;
    }

    /* Main background */
    .main { background: #0b0b16; }
    .block-container { padding-top: 3rem; }

    /* Cards */
    .card {
        background: #13131f;
        border: 1px solid #222236;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 0.8rem;
        transition: border-color 0.2s;
    }
    .card:hover { border-color: #5c5cff; }
    .card-id   { font-size: 0.7rem; color: #5555aa; font-family: monospace; margin-bottom: 0.3rem; }
    .card-text { font-size: 0.92rem; color: #dde; line-height: 1.55; }
    .card-meta { font-size: 0.75rem; color: #666688; margin-top: 0.5rem; }
    .badge {
        display: inline-block; padding: 2px 10px; border-radius: 99px;
        font-size: 0.72rem; font-weight: 600; margin-right: 6px;
    }
    .badge-source { background: #1a1a3a; color: #8888cc; border: 1px solid #333366; }
    .badge-chunk  { background: #0a1f0a; color: #55aa55; border: 1px solid #1a3a1a; }
    .badge-dist   { background: #1f0a0a; color: #cc5555; border: 1px solid #3a1a1a; }

    /* Search result similarity bar */
    .sim-bar-wrap { height: 4px; background: #222236; border-radius: 2px; margin-top: 6px; }
    .sim-bar { height: 4px; border-radius: 2px; background: linear-gradient(90deg, #5c5cff, #9b59ff); }

    /* Page header */
    .page-header {
        font-size: 1.35rem; font-weight: 700; color: #e8e8ff;
        margin-bottom: 1.2rem; letter-spacing: -0.02em;
        padding-top: 0.2rem;
    }
    .page-sub { font-size: 0.88rem; color: #666688; margin-top: 0; margin-bottom: 1.4rem; }

    /* Stat chips */
    .stat-row { display: flex; gap: 12px; margin-bottom: 1.4rem; flex-wrap: wrap; }
    .stat-chip {
        background: #13131f; border: 1px solid #222236; border-radius: 8px;
        padding: 8px 16px; font-size: 0.82rem; color: #9999cc;
    }
    .stat-chip span { font-size: 1.2rem; font-weight: 700; color: #dde; display: block; }

    /* Inputs */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stSelectbox > div > div {
        background: #13131f !important;
        border: 1px solid #2a2a3e !important;
        border-radius: 8px !important;
        color: #dde !important;
    }
    .stButton > button {
        border-radius: 8px; font-weight: 500; transition: all 0.15s;
    }
    div[data-testid="stAlert"] { border-radius: 10px; }
    hr { border-color: #1e1e30; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Sidebar — connection + navigation
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🔷 Weaviate Explorer")
    st.markdown("---")

    st.markdown("**Connection**")
    host = st.text_input("Weaviate host", value="localhost", key="host")
    http_port = st.number_input(
        "HTTP port",  value=8080, step=1, key="http_port")
    grpc_port = st.number_input(
        "gRPC port",  value=50051, step=1, key="grpc_port")
    ollama_url = st.text_input(
        "Ollama URL", value="http://localhost:11434", key="ollama_url")
    model = st.text_input(
        "Embedding model", value="qwen3-embedding:0.6b", key="model")

    st.markdown("---")
    st.markdown("**Collection**")

    # Fetch existing collections for the picker
    if st.button("🔄 Refresh collections", use_container_width=True):
        h.fetch_collection_names.clear()  # clear only the collection-names cache
        st.rerun()

    existing = h.fetch_collection_names(host, int(http_port), int(grpc_port))
    custom_col = st.text_input("New / type a name", value="", key="custom_col")
    if existing:
        picked = st.selectbox(
            "Existing", ["— select —"] + existing, key="picked_col")
    else:
        st.caption("ℹ️ No collections found — type a new name above.")
        picked = "— select —"

    # Resolve active collection name
    if custom_col.strip():
        collection_name = custom_col.strip()
    elif picked != "— select —":
        collection_name = picked
    else:
        collection_name = ""

    if collection_name:
        st.success(f"Active: **{collection_name}**")
    else:
        st.warning("Pick or type a collection name.")

    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["📋  List & Manage", "🔍  Search", "➕  Add Data"],
        key="page",
    )

# ---------------------------------------------------------------------------
# Guard: must have a collection name
# ---------------------------------------------------------------------------

if not collection_name:
    st.markdown(
        "<br><div class='page-header'>👋 Welcome to Weaviate Explorer</div>"
        "<div class='page-sub'>Select or create a collection in the sidebar to get started.</div>",
        unsafe_allow_html=True,
    )
    st.stop()

# Shared store (cached)
store = h.get_store(
    collection_name=collection_name,
    host=host,
    http_port=int(http_port),
    grpc_port=int(grpc_port),
    ollama_url=ollama_url,
    model=model,
)


# ===========================================================================
# PAGE: List & Manage
# ===========================================================================

def page_list_manage() -> None:
    st.markdown(f"<div class='page-header'>📋 List & Manage</div>",
                unsafe_allow_html=True)

    total = h.fetch_total_count(store)
    PAGE_SIZE = 20

    col_s, col_p = st.columns([3, 1])
    with col_s:
        st.markdown(
            f"<div class='stat-row'>"
            f"<div class='stat-chip'><span>{total}</span>total objects</div>"
            f"<div class='stat-chip'><span>{collection_name}</span>collection</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with col_p:
        page_num = st.number_input("Page", min_value=1,
                                   max_value=max(1, -(-total // PAGE_SIZE)),
                                   value=1, step=1, key="list_page")

    if st.button("🔄 Refresh list", key="refresh_list"):
        st.rerun()

    offset = (page_num - 1) * PAGE_SIZE
    objects = h.fetch_objects(store, limit=PAGE_SIZE, offset=offset)

    if not objects:
        st.info("No objects found. Add some data from the **➕ Add Data** page.")
        return

    st.markdown(f"Showing **{len(objects)}** objects (page {page_num}).")
    st.markdown("---")

    for obj in objects:
        uid = obj.get("_id", "")
        text = obj.get("text", "")
        source = obj.get("source", "")
        cidx = obj.get("chunk_index", 0)

        with st.container():
            st.markdown(
                f"<div class='card'>"
                f"<div class='card-id'>🔑 {uid}</div>"
                f"<div class='card-text'>{text[:400]}{'…' if len(text) > 400 else ''}</div>"
                f"<div class='card-meta'>"
                f"<span class='badge badge-source'>📁 {source or '—'}</span>"
                f"<span class='badge badge-chunk'>chunk {cidx}</span>"
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            btn_col, exp_col = st.columns([1, 6])
            with btn_col:
                if st.button("🗑 Delete", key=f"del_{uid}", type="secondary"):
                    try:
                        h.delete_object(store, uid)
                        st.success("Deleted.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Delete failed: {e}")

            with exp_col:
                with st.expander("✏️ Edit this object"):
                    new_text = st.text_area(
                        "Text", value=text,    key=f"upd_text_{uid}", height=120)
                    new_source = st.text_input(
                        "Source", value=source, key=f"upd_src_{uid}")
                    tok_count, within = h.token_info(new_text)
                    st.caption(
                        f"~{tok_count:,} tokens {'✅' if within else '❌ exceeds 32K limit'}")
                    if st.button("💾 Save changes", key=f"save_{uid}"):
                        try:
                            h.update_object(store, uid, new_text, new_source)
                            st.success("Updated and re-embedded.")
                            st.rerun()
                        except TokenLimitExceededError as e:
                            st.error(str(e))
                        except Exception as e:
                            st.error(f"Update failed: {e}")


# ===========================================================================
# PAGE: Search
# ===========================================================================

def page_search() -> None:
    st.markdown("<div class='page-header'>🔍 Semantic Search</div>",
                unsafe_allow_html=True)
    st.markdown("<div class='page-sub'>Enter a query — it's embedded and compared to all stored vectors.</div>",
                unsafe_allow_html=True)

    query = st.text_input(
        "Search query", placeholder="e.g. What is Weaviate used for?", key="search_query")
    limit = st.slider("Max results", 1, 50, 10, key="search_limit")

    if st.button("🔍 Search", type="primary", use_container_width=True, key="do_search"):
        if not query.strip():
            st.warning("Please enter a query.")
            return
        with st.spinner("Embedding query and searching…"):
            try:
                results = h.semantic_search(store, query.strip(), limit=limit)
            except Exception as e:
                st.error(f"Search failed: {e}")
                return

        if not results:
            st.info("No results found.")
            return

        st.success(f"Found **{len(results)}** results.")
        st.markdown("---")

        for i, r in enumerate(results):
            uid = r.get("_id", "")
            text = r.get("text", "")
            source = r.get("source", "")
            cidx = r.get("chunk_index", 0)
            dist = r.get("_distance", 1.0)
            sim_pct = max(0.0, (1 - dist) * 100)
            bar_w = int(sim_pct)

            st.markdown(
                f"<div class='card'>"
                f"<div class='card-id'>#{i+1} &nbsp;·&nbsp; 🔑 {uid}</div>"
                f"<div class='card-text'>{text[:500]}{'…' if len(text) > 500 else ''}</div>"
                f"<div class='card-meta'>"
                f"<span class='badge badge-source'>📁 {source or '—'}</span>"
                f"<span class='badge badge-chunk'>chunk {cidx}</span>"
                f"<span class='badge badge-dist'>dist {dist:.4f}</span>"
                f"</div>"
                f"<div class='sim-bar-wrap'><div class='sim-bar' style='width:{bar_w}%'></div></div>"
                f"</div>",
                unsafe_allow_html=True,
            )


# ===========================================================================
# PAGE: Add Data
# ===========================================================================

def page_add_data() -> None:
    st.markdown("<div class='page-header'>➕ Add Data</div>",
                unsafe_allow_html=True)
    st.markdown("<div class='page-sub'>Insert text directly or split into overlapping chunks automatically.</div>", unsafe_allow_html=True)

    tab_single, tab_chunked = st.tabs(["Single Insert", "Chunked Insert"])

    # ── Single Insert ─────────────────────────────────────────────────────
    with tab_single:
        st.markdown("Embed and store a piece of text as **one object**.")
        text = st.text_area("Text", height=200, key="single_text",
                            placeholder="Paste your text here…")
        source = st.text_input("Source (optional)", key="single_source",
                               placeholder="e.g. document name, URL")

        if text:
            tok, ok = h.token_info(text)
            if ok:
                st.caption(f"~{tok:,} tokens — within limit ✅")
            else:
                st.error(
                    f"~{tok:,} tokens — exceeds the 32,768 token limit. Use Chunked Insert instead.")

        if st.button("⚡ Embed & Insert", type="primary", key="do_single"):
            if not text.strip():
                st.warning("Please enter some text.")
            else:
                with st.spinner("Embedding and inserting…"):
                    try:
                        h.ensure_collection(store)
                        uid = h.add_single_text(
                            store, text.strip(), source=source)
                        st.success(f"✅ Inserted! UUID: `{uid}`")
                    except TokenLimitExceededError as e:
                        st.error(str(e))
                    except Exception as e:
                        st.error(f"Insert failed: {e}")

    # ── Chunked Insert ────────────────────────────────────────────────────
    with tab_chunked:
        st.markdown(
            "Automatically split long text into overlapping chunks and embed each one.")

        text_c = st.text_area("Text", height=200, key="chunk_text",
                              placeholder="Paste your long document here…")
        source_c = st.text_input("Source (optional)", key="chunk_source",
                                 placeholder="e.g. article title, filename")

        col1, col2, col3 = st.columns(3)
        with col1:
            strategy = st.selectbox("Strategy", ["token", "character"], key="chunk_strategy",
                                    help="Token-level is recommended for embeddings.")
        with col2:
            chunk_size = st.number_input(
                "Chunk size (tokens / chars)", min_value=64, max_value=8192,
                value=512 if st.session_state.get(
                    "chunk_strategy", "token") == "token" else 1500,
                step=64, key="chunk_size",
            )
        with col3:
            overlap = st.number_input(
                "Overlap (tokens / chars)", min_value=0, max_value=2048,
                value=64 if st.session_state.get(
                    "chunk_strategy", "token") == "token" else 150,
                step=16, key="chunk_overlap",
            )

        if overlap >= chunk_size:
            st.warning("⚠️ Overlap must be less than chunk size.")

        if text_c:
            tok, _ = h.token_info(text_c)
            from chunking import TokenChunker, CharChunker
            if strategy == "token":
                preview_chunks = TokenChunker(chunk_size=int(
                    chunk_size), overlap=int(overlap)).chunk(text_c)
            else:
                preview_chunks = CharChunker(chunk_size=int(
                    chunk_size), overlap=int(overlap)).chunk(text_c)
            st.caption(
                f"~{tok:,} total tokens · will produce **{len(preview_chunks)} chunks**")

        if st.button("⚡ Chunk, Embed & Insert All", type="primary", key="do_chunk"):
            if not text_c.strip():
                st.warning("Please enter some text.")
            elif overlap >= chunk_size:
                st.error("Fix overlap / chunk size first.")
            else:
                with st.spinner(f"Splitting into chunks and embedding each one…"):
                    try:
                        h.ensure_collection(store)
                        uids = h.add_chunked_text(
                            store,
                            text=text_c.strip(),
                            source=source_c,
                            strategy=strategy,
                            chunk_size=int(chunk_size),
                            overlap=int(overlap),
                        )
                        st.success(
                            f"✅ Inserted **{len(uids)} chunks** into `{collection_name}`.")
                        with st.expander("View UUIDs"):
                            for u in uids:
                                st.code(u)
                    except Exception as e:
                        st.error(f"Insert failed: {e}")


# ===========================================================================
# Router
# ===========================================================================

if page == "📋  List & Manage":
    page_list_manage()
elif page == "🔍  Search":
    page_search()
elif page == "➕  Add Data":
    page_add_data()
