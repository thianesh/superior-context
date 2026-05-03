"""
ui.py — Streamlit dashboard for RAG benchmark visualization.

Pages:
  1. Single Model  — baseline vs post-tune for one model
  2. Model Compare — Qwen3 vs PubMedBERT side-by-side

Portable: copy results/*.json to any machine, run `streamlit run ui.py`

Run: streamlit run ui.py
"""
import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Strategy config (color / label by role, not collection name)
# ---------------------------------------------------------------------------

METRICS = ["recall@1", "recall@3", "mrr", "ndcg@3"]
METRIC_LABELS = {
    "recall@1": "Recall@1",
    "recall@3": "Recall@3",
    "mrr": "MRR",
    "ndcg@3": "NDCG@3",
}

STRATEGY_COLORS = {
    "plain":        "#6c757d",
    "anthropic":    "#0d6efd",
    "centroid":     "#fd7e14",
    "combined_001": "#198754",
    "combined_005": "#dc3545",
}
STRATEGY_LABELS = {
    "plain":        "Plain (baseline)",
    "anthropic":    "Anthropic Context",
    "centroid":     "Centroid α=0.01",
    "combined_001": "Combined α=0.01",
    "combined_005": "Combined α=0.05",
}

# Map collection name → strategy key (covers both models)
COLL_TO_STRATEGY = {
    # Qwen3
    "Plain_embedding":           "plain",
    "Anthropic_context":         "anthropic",
    "Centroid_pulling":          "centroid",
    "Combined_context_centroid": "combined_001",
    "Combined_005":              "combined_005",
    # PubMedBERT
    "PubmedBERT_plain":          "plain",
    "PubmedBERT_anthropic":      "anthropic",
    "PubmedBERT_centroid":       "centroid",
    "PubmedBERT_combined_001":   "combined_001",
    "PubmedBERT_combined_005":   "combined_005",
}

MODEL_LABELS = {
    "qwen3":      "Qwen3-Embedding-0.6B",
    "pubmedbert": "PubMedBERT-109M",
}

MODEL_FILES = {
    "qwen3": {
        "baseline": ["results/qwen3_baseline.json", "results/baseline.json"],
        "post":     ["results/qwen3_post_tune.json", "results/post_tune.json"],
    },
    "pubmedbert": {
        "baseline": ["results/pubmedbert_baseline.json"],
        "post":     ["results/pubmedbert_post_tune.json"],
    },
}

STRATEGY_ORDER = ["plain", "anthropic", "centroid", "combined_001", "combined_005"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_json(paths: list[str]) -> dict | None:
    for p in paths:
        if Path(p).exists():
            with open(p) as f:
                return json.load(f)
    return None


def strategy(coll: str) -> str:
    return COLL_TO_STRATEGY.get(coll, "plain")


def color(coll: str) -> str:
    return STRATEGY_COLORS.get(strategy(coll), "#adb5bd")


def label(coll: str) -> str:
    return STRATEGY_LABELS.get(strategy(coll), coll)


def rgba(hex_color: str, alpha: float = 0.4) -> str:
    r, g, b = int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)
    return f"rgba({r},{g},{b},{alpha})"


def extract_avgs(data: dict) -> dict:
    return {k: v["avg"] for k, v in data.get("collections", {}).items()}


def extract_per_query(data: dict) -> dict:
    return {k: v["per_query"] for k, v in data.get("collections", {}).items()}


def sort_by_strategy(colls: list[str]) -> list[str]:
    return sorted(colls, key=lambda c: STRATEGY_ORDER.index(strategy(c)) if strategy(c) in STRATEGY_ORDER else 99)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def bar_chart(avgs_base: dict, avgs_post: dict | None, metric: str, title: str) -> go.Figure:
    colls = sort_by_strategy(list(avgs_base.keys()))
    labels = [label(c) for c in colls]
    colors = [color(c) for c in colls]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Baseline",
        x=labels,
        y=[avgs_base[c].get(metric, 0) for c in colls],
        marker_color=[rgba(c) for c in colors],
        marker_line_color=colors,
        marker_line_width=2,
        text=[f"{avgs_base[c].get(metric,0):.3f}" for c in colls],
        textposition="outside",
    ))
    if avgs_post:
        fig.add_trace(go.Bar(
            name="Post-Tune",
            x=labels,
            y=[avgs_post.get(c, {}).get(metric, 0) for c in colls],
            marker_color=colors,
            text=[f"{avgs_post.get(c,{}).get(metric,0):.3f}" for c in colls],
            textposition="outside",
        ))
    fig.update_layout(
        barmode="group", title=title,
        yaxis=dict(title=METRIC_LABELS[metric], range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=430, margin=dict(t=80, b=40),
    )
    return fig


def radar_chart(avgs: dict, title: str) -> go.Figure:
    fig = go.Figure()
    for coll, vals in sort_by_strategy(list(avgs.items()) if isinstance(avgs, dict) else avgs):
        values = [vals.get(m, 0) for m in METRICS] + [vals.get(METRICS[0], 0)]
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=[METRIC_LABELS[m] for m in METRICS] + [METRIC_LABELS[METRICS[0]]],
            fill="toself", name=label(coll),
            line_color=color(coll), opacity=0.7,
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title=title, height=430,
    )
    return fig


def delta_heatmap(avgs_base: dict, avgs_post: dict, title: str = "Δ Metrics (Post − Baseline)") -> go.Figure:
    colls = sort_by_strategy([c for c in avgs_post if c in avgs_base])
    labels = [label(c) for c in colls]
    z = [[avgs_post[c].get(m, 0) - avgs_base[c].get(m, 0) for m in METRICS] for c in colls]
    fig = go.Figure(go.Heatmap(
        z=z, x=[METRIC_LABELS[m] for m in METRICS], y=labels,
        text=[[f"{v:+.3f}" for v in row] for row in z],
        texttemplate="%{text}", colorscale="RdYlGn", zmid=0, showscale=True,
    ))
    fig.update_layout(title=title, height=320, margin=dict(t=60, b=40))
    return fig


def per_query_scatter(pq_base: dict, pq_post: dict | None, coll: str, metric: str) -> go.Figure:
    base = pq_base.get(coll, {})
    qids = sorted(base.keys())
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(qids))), y=[base[q].get(metric, 0) for q in qids],
        mode="markers", name="Baseline",
        marker=dict(color="#6c757d", size=6),
        hovertext=qids, hoverinfo="text+y",
    ))
    if pq_post and coll in pq_post:
        post = pq_post[coll]
        fig.add_trace(go.Scatter(
            x=list(range(len(qids))), y=[post.get(q, {}).get(metric, 0) for q in qids],
            mode="markers", name="Post-Tune",
            marker=dict(color=color(coll), size=6),
            hovertext=qids, hoverinfo="text+y",
        ))
    fig.update_layout(
        title=f"{METRIC_LABELS[metric]} per query — {label(coll)}",
        xaxis_title="Query index",
        yaxis=dict(title=METRIC_LABELS[metric], range=[-0.05, 1.05]),
        height=360, margin=dict(t=60, b=40),
    )
    return fig


def summary_table(avgs_base: dict, avgs_post: dict | None) -> None:
    rows = []
    for coll in sort_by_strategy(list(avgs_base.keys())):
        b = avgs_base[coll]
        row = {"Strategy": label(coll), "Collection": coll}
        for m in METRICS:
            row[f"Base {METRIC_LABELS[m]}"] = f"{b.get(m,0):.3f}"
        if avgs_post and coll in avgs_post:
            p = avgs_post[coll]
            for m in METRICS:
                d = p.get(m, 0) - b.get(m, 0)
                row[f"Post {METRIC_LABELS[m]}"] = f"{p.get(m,0):.3f} ({'+'if d>=0 else ''}{d:.3f})"
        rows.append(row)
    st.dataframe(rows, use_container_width=True)


# ---------------------------------------------------------------------------
# Compare chart helpers
# ---------------------------------------------------------------------------

def compare_delta_bar(avgs_base_a: dict, avgs_post_a: dict,
                      avgs_base_b: dict, avgs_post_b: dict,
                      label_a: str, label_b: str, metric: str) -> go.Figure:
    """Side-by-side delta bars for two models, grouped by strategy."""
    strategies = STRATEGY_ORDER[1:]  # skip plain (delta=0)
    strat_labels = [STRATEGY_LABELS[s] for s in strategies]

    def delta_for(avgs_base, avgs_post, strat):
        for coll, s in COLL_TO_STRATEGY.items():
            if s == strat and coll in avgs_base and coll in avgs_post:
                return avgs_post[coll].get(metric, 0) - avgs_base[coll].get(metric, 0)
        return 0.0

    deltas_a = [delta_for(avgs_base_a, avgs_post_a, s) for s in strategies]
    deltas_b = [delta_for(avgs_base_b, avgs_post_b, s) for s in strategies]

    colors_strat = [STRATEGY_COLORS[s] for s in strategies]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name=label_a, x=strat_labels, y=deltas_a,
        marker_color=[rgba(c, 0.85) for c in colors_strat],
        marker_line_color=colors_strat, marker_line_width=2,
        text=[f"{v:+.3f}" for v in deltas_a], textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name=label_b, x=strat_labels, y=deltas_b,
        marker_color=[rgba(c, 0.4) for c in colors_strat],
        marker_line_color=colors_strat, marker_line_width=2,
        text=[f"{v:+.3f}" for v in deltas_b], textposition="outside",
        marker_pattern_shape="x",
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="black", line_width=1)
    fig.update_layout(
        barmode="group",
        title=f"Δ{METRIC_LABELS[metric]} — {label_a} vs {label_b}",
        yaxis=dict(title=f"Δ{METRIC_LABELS[metric]}"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=420, margin=dict(t=80, b=40),
    )
    return fig


def compare_absolute_bar(avgs_post_a: dict, avgs_post_b: dict,
                         label_a: str, label_b: str, metric: str) -> go.Figure:
    """Absolute post-tune scores side-by-side by strategy."""
    strategies = STRATEGY_ORDER
    strat_labels = [STRATEGY_LABELS[s] for s in strategies]
    colors_strat = [STRATEGY_COLORS[s] for s in strategies]

    def val_for(avgs, strat):
        for coll, s in COLL_TO_STRATEGY.items():
            if s == strat and coll in avgs:
                return avgs[coll].get(metric, 0)
        return 0.0

    vals_a = [val_for(avgs_post_a, s) for s in strategies]
    vals_b = [val_for(avgs_post_b, s) for s in strategies]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name=label_a, x=strat_labels, y=vals_a,
        marker_color=[rgba(c, 0.85) for c in colors_strat],
        marker_line_color=colors_strat, marker_line_width=2,
        text=[f"{v:.3f}" for v in vals_a], textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name=label_b, x=strat_labels, y=vals_b,
        marker_color=[rgba(c, 0.4) for c in colors_strat],
        marker_line_color=colors_strat, marker_line_width=2,
        text=[f"{v:.3f}" for v in vals_b], textposition="outside",
        marker_pattern_shape="x",
    ))
    fig.update_layout(
        barmode="group",
        title=f"{METRIC_LABELS[metric]} Post-Tune — {label_a} vs {label_b}",
        yaxis=dict(title=METRIC_LABELS[metric], range=[0, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=420, margin=dict(t=80, b=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_single_model() -> None:
    with st.sidebar:
        st.header("Controls")
        selected_model = st.selectbox(
            "Model", list(MODEL_FILES.keys()),
            format_func=lambda m: MODEL_LABELS.get(m, m),
        )
        selected_metric = st.selectbox("Metric", METRICS, format_func=lambda m: METRIC_LABELS[m])

    cfg = MODEL_FILES[selected_model]
    baseline_raw = load_json(cfg["baseline"])
    post_raw = load_json(cfg["post"])

    if baseline_raw is None:
        st.error(f"No baseline results for {selected_model}. Run: `python benchmark.py --model {selected_model}`")
        return

    avgs_base = extract_avgs(baseline_raw)
    avgs_post = extract_avgs(post_raw) if post_raw else None
    pq_base = extract_per_query(baseline_raw)
    pq_post = extract_per_query(post_raw) if post_raw else None
    has_post = avgs_post is not None

    with st.sidebar:
        st.divider()
        if has_post:
            st.success("Post-tune loaded ✓")
        else:
            st.info("No post-tune yet")
        selected_coll = st.selectbox(
            "Collection (per-query)",
            sort_by_strategy(list(avgs_base.keys())),
            format_func=label,
        )
        st.caption(f"Baseline: {baseline_raw.get('timestamp','')[:19]}")
        if post_raw:
            st.caption(f"Post-tune: {post_raw.get('timestamp','')[:19]}")

    st.subheader(f"{MODEL_LABELS.get(selected_model, selected_model)}")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            bar_chart(avgs_base, avgs_post, selected_metric,
                      f"{METRIC_LABELS[selected_metric]} — All Strategies"),
            use_container_width=True,
        )
    with col2:
        radar_data = avgs_post if has_post else avgs_base
        radar_title = "Post-Tune" if has_post else "Baseline"
        # convert dict to iterable of (coll, vals) for radar
        fig = go.Figure()
        for coll in sort_by_strategy(list(radar_data.keys())):
            vals = radar_data[coll]
            values = [vals.get(m, 0) for m in METRICS] + [vals.get(METRICS[0], 0)]
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=[METRIC_LABELS[m] for m in METRICS] + [METRIC_LABELS[METRICS[0]]],
                fill="toself", name=label(coll),
                line_color=color(coll), opacity=0.7,
            ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title=f"{radar_title} — All Metrics", height=430,
        )
        st.plotly_chart(fig, use_container_width=True)

    if has_post:
        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(delta_heatmap(avgs_base, avgs_post), use_container_width=True)
        with col4:
            st.plotly_chart(per_query_scatter(pq_base, pq_post, selected_coll, selected_metric),
                            use_container_width=True)
    else:
        st.plotly_chart(per_query_scatter(pq_base, None, selected_coll, selected_metric),
                        use_container_width=True)

    st.subheader("Summary Table")
    summary_table(avgs_base, avgs_post)


def page_compare() -> None:
    with st.sidebar:
        st.header("Controls")
        selected_metric = st.selectbox("Metric", METRICS, format_func=lambda m: METRIC_LABELS[m])

    st.subheader("Qwen3-Embedding-0.6B  vs  PubMedBERT-109M")

    qwen_base_raw  = load_json(MODEL_FILES["qwen3"]["baseline"])
    qwen_post_raw  = load_json(MODEL_FILES["qwen3"]["post"])
    pub_base_raw   = load_json(MODEL_FILES["pubmedbert"]["baseline"])
    pub_post_raw   = load_json(MODEL_FILES["pubmedbert"]["post"])

    missing = []
    if not qwen_base_raw:  missing.append("Qwen3 baseline")
    if not qwen_post_raw:  missing.append("Qwen3 post-tune")
    if not pub_base_raw:   missing.append("PubMedBERT baseline")
    if not pub_post_raw:   missing.append("PubMedBERT post-tune")
    if missing:
        st.warning(f"Missing: {', '.join(missing)}")
        if not qwen_base_raw or not pub_base_raw:
            return

    qwen_base  = extract_avgs(qwen_base_raw)
    qwen_post  = extract_avgs(qwen_post_raw) if qwen_post_raw else {}
    pub_base   = extract_avgs(pub_base_raw)
    pub_post   = extract_avgs(pub_post_raw) if pub_post_raw else {}

    la, lb = MODEL_LABELS["qwen3"], MODEL_LABELS["pubmedbert"]

    # Row 1: delta comparison + absolute post-tune
    col1, col2 = st.columns(2)
    with col1:
        if qwen_post and pub_post:
            st.plotly_chart(
                compare_delta_bar(qwen_base, qwen_post, pub_base, pub_post, la, lb, selected_metric),
                use_container_width=True,
            )
        else:
            st.info("Post-tune results needed for delta view")
    with col2:
        post_a = qwen_post if qwen_post else qwen_base
        post_b = pub_post if pub_post else pub_base
        st.plotly_chart(
            compare_absolute_bar(post_a, post_b, la, lb, selected_metric),
            use_container_width=True,
        )

    # Row 2: delta heatmaps side by side
    if qwen_post and pub_post:
        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(delta_heatmap(qwen_base, qwen_post, f"Δ Metrics — {la}"),
                            use_container_width=True)
        with col4:
            st.plotly_chart(delta_heatmap(pub_base, pub_post, f"Δ Metrics — {lb}"),
                            use_container_width=True)

    # Row 3: baseline comparison table
    st.subheader("Baseline Comparison")
    rows = []
    for s in STRATEGY_ORDER:
        row = {"Strategy": STRATEGY_LABELS[s]}
        for model_key, avgs_base in [("qwen3", qwen_base), ("pubmedbert", pub_base)]:
            ml = MODEL_LABELS[model_key]
            for coll, strat in COLL_TO_STRATEGY.items():
                if strat == s and coll in avgs_base:
                    for m in METRICS:
                        row[f"{ml} {METRIC_LABELS[m]}"] = f"{avgs_base[coll].get(m,0):.3f}"
                    break
        rows.append(row)
    st.dataframe(rows, use_container_width=True)

    if qwen_post and pub_post:
        st.subheader("Post-Tune Comparison")
        rows2 = []
        for s in STRATEGY_ORDER:
            row = {"Strategy": STRATEGY_LABELS[s]}
            for model_key, avgs_b, avgs_p in [
                ("qwen3", qwen_base, qwen_post),
                ("pubmedbert", pub_base, pub_post),
            ]:
                ml = MODEL_LABELS[model_key]
                for coll, strat in COLL_TO_STRATEGY.items():
                    if strat == s and coll in avgs_p:
                        for m in METRICS:
                            v = avgs_p[coll].get(m, 0)
                            d = v - avgs_b.get(coll, {}).get(m, 0)
                            row[f"{ml} {METRIC_LABELS[m]}"] = f"{v:.3f} ({'+'if d>=0 else''}{d:.3f})"
                        break
            rows2.append(row)
        st.dataframe(rows2, use_container_width=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="RAG Benchmark", layout="wide")
    st.title("Superior Context — RAG Benchmark")

    page = st.sidebar.radio("Page", ["Single Model", "Model Comparison"], label_visibility="collapsed")

    if page == "Single Model":
        page_single_model()
    else:
        page_compare()


if __name__ == "__main__":
    main()
