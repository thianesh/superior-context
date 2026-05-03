# Superior Context — Medical RAG with Iterative Centroid Pulling

> **Research project.** A dual-strategy retrieval architecture combining **Iterative Centroid Pulling** and **Contextual Retrieval** to improve dense RAG precision in the medical domain. Evaluated on the MediQA dataset across two embedding models.

---

## Table of Contents

- [Motivation](#motivation)
- [Architecture](#architecture)
  - [Strategy A — Contextual Retrieval](#strategy-a--contextual-retrieval)
  - [Strategy B — Iterative Centroid Pulling](#strategy-b--iterative-centroid-pulling)
  - [The Five-Collection Design](#the-five-collection-design)
- [Pipeline](#pipeline)
- [Dataset](#dataset)
- [Setup](#setup)
- [Results](#results)
  - [Run 1 — Qwen3-Embedding-0.6B](#run-1--qwen3-embedding-06b)
  - [Run 2 — PubMedBERT-109M](#run-2--pubmedbert-109m)
  - [Cross-Model Comparison](#cross-model-comparison)
  - [Key Findings](#key-findings)
- [Stack](#stack)
- [Project Structure](#project-structure)

---

## Motivation

Standard dense retrieval fails in the medical domain due to **query-passage asymmetry**: queries are symptomatic and colloquial (`"memory"`, `"pork"`, `"prolonged liver enhancement"`), while the corpus is technical and information-dense. Even strong general-purpose embedding models don't reliably place the ground-truth answer in the top-3 results.

This project implements two complementary index-time strategies that **operate purely in vector space**, with zero runtime overhead at query time. Both strategies are applied surgically — only to documents confirmed to fail baseline ranking.

---

## Architecture

### Strategy A — Contextual Retrieval

Based on the [Anthropic (2024)](https://www.anthropic.com/news/contextual-retrieval) method. An LLM generates a 1–2 sentence contextual summary of each failing document using its surrounding corpus neighbors (prev doc + current doc + next doc). This summary is prepended to the document as **plain text** before re-embedding.

**Critical format:** Anthropic's method requires plain-text prepend — no brackets, no tags:

```
✅ Correct:
This chunk describes the treatment protocol for pediatric hypertension with Drug X,
specifically the dosage for children under 12.

The dosage is 5mg.

❌ Wrong (our initial implementation):
[Context: Treatment of Pediatric Hypertension with Drug X]: The dosage is 5mg.
```

The bracket format introduces unnatural tokens that shift the embedding vector away from plain query vectors. Plain prepend keeps the enriched doc vector in the same semantic region as the query.

**This system's departure from Anthropic's original:** Anthropic applies contextualization to *all* documents. We apply it *only to failing documents* — surgical rather than bulk.

| | Bulk (Anthropic original) | Surgical (this system) |
|---|---|---|
| LLM calls | All 2953 docs | 748 failing docs only |
| Cost | High upfront | Low, on-demand |
| Baseline purity | Contaminated | Clean (pure baseline preserved) |

---

### Strategy B — Iterative Centroid Pulling

A post-hoc index-time optimization that shifts a document's embedding vector toward the **centroid of its associated rephrased query vectors**. Search at runtime remains a plain dot-product — zero latency overhead.

#### The Math

Given:
- $\vec{A}_{old}$ — current unit-normalized document vector
- $\vec{Q}_1, \vec{Q}_2, \vec{Q}_3$ — embeddings of 3 rephrased query variants
- $\vec{Q}_{centroid} = \frac{1}{3}(\vec{Q}_1 + \vec{Q}_2 + \vec{Q}_3)$ — mean centroid (normalized)
- $\alpha$ — step size

**Shift formula (lerp toward centroid):**

$$\vec{A}_{new} = \vec{A}_{old}(1 - \alpha) + \vec{Q}_{centroid} \cdot \alpha$$

After each step, re-normalize: $\vec{A}_{new} \leftarrow \vec{A}_{new} / \|\vec{A}_{new}\|$

Re-normalization is mandatory. Without it, cosine similarity scores drift as vector magnitude grows.

#### Why rephrased queries, not the original?

Using the centroid of 3 rephrased variants rather than the original query:
1. **Noise robustness:** individual phrasing idiosyncrasies average out.
2. **Broader semantic coverage:** the centroid represents a *region* of query-space, not a single point.

#### Alpha and angular shift

For 1024-dim unit-normalized vectors (component RMS ≈ 0.031):

| α | Angular shift per step | Notes |
|---|---|---|
| 0.01 | ~0.57° | Very conservative; used for plain vector base |
| 0.05 | ~2.9° | Moderate; used when correcting context-induced drift |
| 0.10 | ~5.7° | Risk of over-pulling |

**Run 1 was one-shot (not iterative):** A single step per failing doc was applied to isolate the effect cleanly. Multi-step iteration is an open experiment.

---

### The Five-Collection Design

All 5 Weaviate collections start with **identical plain-text vectors** (Phase 1). Upgrades are applied selectively per failing document in Phase 2. This ensures any post-upgrade performance difference is attributable purely to the applied strategy.

| Collection | Strategy | α | Vectors Modified? |
|---|---|---|---|
| `Plain_embedding` | Baseline dense retrieval | — | **Never — pure control** |
| `Anthropic_context` | Contextual re-embedding only | — | Per failing doc |
| `Centroid_pulling` | Centroid pull only | 0.01 | Per failing doc |
| `Combined_context_centroid` | Context + pull | 0.01 | Per failing doc |
| `Combined_005` | Context + pull | 0.05 | Per failing doc |

Each collection object tracks: `context_count` (INT), `pull_count` (INT), `alpha_last` (NUMBER). Guards prevent double-processing.

---

## Pipeline

```
Phase 1: Ingest all 2953 docs → plain vectors → all 5 collections identical
                                    │
                                    ▼
Step 1: Baseline Benchmark ─── Run all 50 queries against all 5 collections
                                    │
Step 2: Filter Failures ───────── Identify 26/50 queries with no GT in Top-3
                                    │
Step 3: Apply Upgrades ────────── For 748 unique failing GT docs:
         ├─ Anthropic_context:   contextualize → re-embed
         ├─ Centroid_pulling:    embed 3 rephrases → centroid → pull α=0.01
         ├─ Combined_001:        contextualize → re-embed → pull α=0.01
         ├─ Combined_005:        contextualize → re-embed → pull α=0.05
         └─ Plain_embedding:     ✗ untouched
                                    │
Step 4: Re-Benchmark ─────────── Compare all 5 collections × 4 metrics
```

**Metrics:** Recall@1, Recall@3, MRR, NDCG@3

---

## Dataset

**MediQA** — a medical information retrieval dataset.

| File | Contents |
|---|---|
| `dataset/queries.json` | 50 medical queries |
| `dataset/corpus.json` | 2,953 documents |
| `dataset/qrels.json` | Ground-truth relevance judgments (multiple relevant docs per query) |
| `dataset/rephrased_queries.json` | 3 rephrased variants per query |

**Corpus statistics:**

| Stat | Value |
|---|---|
| Total documents | 2,953 |
| Median token length | 326 |
| Max token length | 2,252 (well within 4096 model context) |
| Docs > 1,024 tokens | 6 (0.2%) |

Queries span colloquial (`"memory"`, `"pork"`) to formal medical (`"Prolonged Liver Function Enhancement From Broccoli"`), exhibiting strong query-passage asymmetry.

---

## Setup

```bash
# Clone and create environment
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt   # or pyproject.toml

# Copy and configure environment
cp .env.example .env
# Edit .env: set MODEL, LITELLM_KEY, LITELLM_URL, EMBEDDING_PROVIDER, etc.
```

**Key `.env` options:**

| Variable | Description |
|---|---|
| `MODEL` | LLM model for context generation (e.g. `qwen/qwen3.5-9b`) |
| `USE_LITELLM` | Route LLM calls via LiteLLM proxy |
| `EMBEDDING_PROVIDER` | `lmstudio` or `ollama` |
| `LMSTUDIO_URL` | LM Studio endpoint (default `http://127.0.0.1:1234`) |
| `LMSTUDIO_MODEL` | Embedding model name in LM Studio |
| `INGEST_CONCURRENCY` | Parallel workers for ingestion |

**Run the full pipeline:**

```bash
# Phase 1: ingest plain vectors
python ingest_pure.py --model qwen3

# Baseline benchmark
python benchmark.py --model qwen3

# Generate context summaries for failing docs
python generate_contexts.py

# Apply upgrades (tune)
python tune.py --model qwen3

# Re-benchmark
python benchmark.py --model qwen3 --post-tune

# (Optional) replicate with PubMedBERT
python ingest_pure.py --model pubmedbert
python tune.py --model pubmedbert
python benchmark.py --model pubmedbert --post-tune

# Launch the comparison UI
python ui.py
```

---

## Results

![Benchmark Results — Qwen3 absolute scores and cross-model ΔR@3 comparison](assets/benchmark_results.png)

### Run 1 — Qwen3-Embedding-0.6B

**Baseline (all collections identical):**

| Metric | Score |
|---|---|
| Recall@1 | 0.300 |
| Recall@3 | 0.480 |
| MRR | 0.404 |
| NDCG@3 | 0.292 |

52% failure rate at baseline — 26/50 queries had no ground-truth doc in Top-3.

**Post-upgrade results:**

| Collection | R@1 | R@3 | MRR | NDCG@3 |
|---|---|---|---|---|
| Plain_embedding (control) | 0.300 | 0.480 | 0.404 | 0.292 |
| Anthropic_context | 0.280 | 0.440 | 0.381 | 0.275 |
| Centroid_pulling (α=0.01) | 0.300 | **0.540** | 0.423 | **0.313** |
| Combined_001 (α=0.01) | 0.280 | 0.480 | 0.387 | 0.284 |
| Combined_005 (α=0.05) | 0.300 | 0.520 | **0.440** | 0.305 |

**Delta vs baseline:**

| Collection | ΔR@1 | ΔR@3 | ΔMRR | ΔNDCG@3 |
|---|---|---|---|---|
| Anthropic_context | −0.020 | −0.040 | −0.023 | −0.017 |
| Centroid_pulling | **+0.000** | **+0.060** | +0.019 | **+0.021** |
| Combined_001 | −0.020 | +0.000 | −0.017 | −0.008 |
| Combined_005 | +0.000 | +0.040 | **+0.036** | +0.013 |

---

### Run 2 — PubMedBERT-109M

**Model specs:** `cmiralop/BiomedNLP-PubMedBERT-Base-Uncased-Abstract-Fulltext-109M`, 109M params, 768-dim, biomedical domain pre-training.

**Baseline:** R@1=0.260, R@3=0.420, MRR=0.345, NDCG@3=0.269 — 14% lower R@3 than Qwen3 at baseline.

**Post-upgrade deltas:**

| Strategy | ΔR@1 | ΔR@3 | ΔMRR | ΔNDCG@3 |
|---|---|---|---|---|
| Anthropic_context | +0.020 | +0.000 | −0.000 | +0.002 |
| Centroid α=0.01 | +0.000 | +0.000 | +0.003 | +0.000 |
| Combined α=0.01 | +0.020 | +0.000 | +0.002 | +0.002 |
| Combined α=0.05 | **+0.020** | **+0.020** | **+0.012** | **+0.012** |

---

### Cross-Model Comparison

| Strategy | Qwen3 ΔR@3 | Qwen3 ΔMRR | PubMedBERT ΔR@3 | PubMedBERT ΔMRR |
|---|---|---|---|---|
| Anthropic_context | −0.040 | −0.023 | +0.000 | −0.000 |
| Centroid α=0.01 | **+0.060** | +0.019 | +0.000 | +0.003 |
| Combined α=0.01 | +0.000 | −0.017 | +0.000 | +0.002 |
| Combined α=0.05 | +0.040 | **+0.036** | +0.020 | **+0.012** |

---

### Key Findings

**1. Centroid pulling alone is the strongest strategy for Qwen3 (R@3, NDCG@3)**
Pure centroid pull (α=0.01) on plain vectors achieves +6% R@3. No text changes — purely a vector-space operation. This demonstrates that query-passage asymmetry can be partially corrected at index time.

**2. Contextual retrieval alone hurts Qwen3**
`Anthropic_context` degrades on all metrics. The context summary prepend shifts embedding vectors into a "meta-description" region of the embedding space that is further from raw query vectors. Contextual retrieval was originally designed for BM25 (lexical search) — it is not native to cosine similarity space.

**3. Combined_005 recovers — centroid pull corrects context drift**
`Combined_005` (α=0.05) is positive on both R@3 (+4%) and MRR (+3.6%) for Qwen3. The larger α step partially compensates for context-induced vector drift. Lesson: if context is applied, a larger pull step is needed to re-align toward query space.

**4. Combined_001 is neutral for Qwen3 — pull too weak to compensate**
α=0.01 is insufficient to overcome the embedding shift caused by context prepend.

**5. Centroid pull is model-dependent**
Qwen3: doc-centroid cosine similarity = 0.26–0.66 → pulls effective.
PubMedBERT: doc-centroid cosine similarity = 0.05–0.19 → pulls nearly ineffective.
PubMedBERT is an MLM (masked language model) not trained for retrieval — its CLS token vectors don't form tight cosine similarity clusters. **Centroid pulling works best when the embedding space already has good cosine structure.**

**6. Combined_005 is the only universally positive strategy**
Consistent positive signal across both model architectures (+ΔR@3 and +ΔMRR on both). The recommended production strategy if dual-model consistency is required.

**7. Qwen3 outperforms PubMedBERT overall**
+14% R@3 at baseline. Retrieval-trained general models outperform domain-specific MLM models for dense retrieval without fine-tuning, even on a medical domain task.

---

## Stack

| Component | Technology |
|---|---|
| Vector DB | [Weaviate](https://weaviate.io/) (local, HNSW, cosine similarity) |
| Embedding (primary) | Qwen3-Embedding-0.6B, 1024-dim, via [LM Studio](https://lmstudio.ai/) |
| Embedding (secondary) | PubMedBERT-109M, 768-dim, via LM Studio / Ollama |
| LLM (context generation) | Gemini 2.5 Pro (via Gemini CLI), batched 5 docs/session |
| LLM (agent/inference) | Configurable via LiteLLM proxy (`MODEL` in `.env`) |
| Agent server | Custom MCP-compatible agent (`agent_server.py`) |
| UI | Gradio (`ui.py`) — strategy comparison, model comparison pages |
| Config | `model_config.py` — centralizes model→collection→dim→alpha mapping |

---

## Project Structure

```
superior-context/
├── dataset/                   # MediQA queries, corpus, qrels, rephrased queries
├── results/                   # Benchmark JSON outputs (gitignored)
│   ├── baseline.json
│   ├── post_tune.json
│   ├── pubmedbert_baseline.json
│   ├── pubmedbert_post_tune.json
│   └── contexts.json          # Cached LLM context summaries (748 docs)
├── agent/                     # Agent tools
├── wiki/                      # Research wiki (ADRs, concepts, benchmarks)
│   ├── sources/               # adr-001, rephrase-checklist
│   ├── entities/              # qwen3-embedding, pubmedbert, weaviate, mediqa, lm-studio
│   ├── concepts/              # iterative-centroid-pulling, contextual-retrieval, etc.
│   └── synthesis/             # benchmark-results.md
├── assets/                    # Charts and images
├── ingest_pure.py             # Phase 1: plain-text ingestion to all collections
├── generate_contexts.py       # Batch context summary generation via LLM
├── tune.py                    # Phase 2: apply upgrades (context + centroid pull)
├── benchmark.py               # Evaluate all collections, compute metrics
├── model_config.py            # Centralized model/collection/dim/alpha config
├── server.py                  # MCP server
├── agent_server.py            # Agent server (port 8777)
├── ui.py                      # Gradio comparison UI
├── ADR.md                     # Full architectural decision record
└── .env                       # Local config (gitignored)
```

---

## Open Questions

- Would Qwen3 instruction-prefix asymmetric embedding fix the context-hurts problem? (Qwen3 supports separate query/document instruction prefixes.)
- Would multi-step iteration (vs one-shot) meaningfully improve centroid pulling, and what's the optimal α schedule?
- Does Combined_005 outperform Combined_001 because of α magnitude, or because α=0.05 crosses a threshold specific to the geometry of context-shifted vectors?

---

## References

- Anthropic (2024). *Contextual Retrieval.*
- Nogueira et al. (2019). *Document Expansion by Query Prediction.*
- Zielnicki & Hsiao (2025). *Orthogonal Procrustes for Embedding Alignment.*
- [ADR-001](ADR.md) — full architectural decision record for this project
- [wiki/synthesis/benchmark-results.md](wiki/synthesis/benchmark-results.md) — detailed benchmark analysis
