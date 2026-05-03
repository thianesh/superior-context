# ADR-001: Iterative Centroid Pulling with Contextual Retrieval for Superior RAG

## Status
In Progress

## Context
Standard dense retrieval often fails in the medical domain due to query-passage asymmetry. Queries are often symptomatic or colloquial, while medical corpora are technical and information-dense. Our Qwen-3 embedding model, while powerful, does not always place the ground-truth answer in the top rank. 

To achieve medical-grade precision, we need a system that:
1. Pre-aligns chunks with document-level context.
2. Dynamically "corrects" the vector space when a ground-truth match is identified below the top rank.
3. Maintains robustness against "over-pulling" to prevent retrieval bias.

## Decision
We will implement a dual-strategy retrieval architecture combining **Contextual Retrieval** and **Iterative Centroid Pulling**.

### 1. Contextual Retrieval (Static Alignment)
Following the "Anthropic Method," every chunk in the corpus will be enriched before embedding.
*   **Implementation:** An LLM generates a 1-2 sentence context for the whole document. This context is prepended to every chunk.
*   **Goal:** Ensure chunks like "The dosage is 5mg" are unique by transforming them into "[Context: Treatment of Pediatric Hypertension with Drug X]: The dosage is 5mg."

### 2. Iterative Centroid Pulling (Dynamic Alignment)
When a ground-truth answer is validated but ranked poorly, we shift the document's vector toward the centroid of its **pre-generated rephrased queries** (not the original query).

*   **Rephrased Queries:** 3 human/LLM-rephrased variants per query are pre-stored in `dataset/rephrased_queries.json`.
*   **Centroid Calculation:** Embed all 3 rephrased queries, compute average vector $\vec{Q}_{centroid}$.
*   **The Shift Formula:**
    $$\vec{A}_{new} = \vec{A}_{old} - (\vec{A}_{old} - \vec{Q}_{centroid}) \times \alpha$$
    *(Where $\alpha$ is a small learning rate, e.g., 0.1, tuned to achieve Top-3 rank without over-pulling.)*
*   **Normalization:** Re-normalize to unit length after each shift to prevent magnitude drift.
*   **Iteration:** Repeat until ground-truth doc ranks in Top-3, or $\alpha_{max}$ is reached.

### 3. Implementation Sequence & Architecture
We will execute the implementation in two distinct phases to ensure a measurable baseline.

#### Phase 1: Pure Baseline Ingestion
All documents in the medical corpus are embedded with **plain text only** (no context prepending) and inserted identically into all four collections. All four collections start with identical vectors — this establishes a clean, measurable baseline.

1.  **`plain_embedding`**: Baseline dense retrieval. Vectors remain plain forever.
2.  **`anthropic_context`**: Seeded with plain vectors; upgraded per-document once a ranking failure is confirmed.
3.  **`centroid_pulling`**: Seeded with plain vectors; upgraded per-document via centroid pulling once a ranking failure is confirmed.
4.  **`combined_context_centroid`**: Seeded with plain vectors; upgraded per-document with both strategies once a ranking failure is confirmed.

#### Phase 2: Benchmark → Filter → Targeted Upgrades → Re-Benchmark

**Step 1 — Baseline Benchmark (all 4 collections)**
- Run all 50 queries (`dataset/queries.json`) against all 4 collections.
- Ground truth per query is in `dataset/qrels.json` (multiple relevant doc IDs per query).
- Record rank of the highest-ranked ground-truth doc for each query.
- Compute metrics: **Recall@1**, **Recall@3**, **MRR**, **NDCG@3** per collection.

**Step 2 — Filter Failures**
- Identify queries where NO ground-truth doc ranks in Top-3.
- These are the only queries that receive targeted upgrades. `plain_embedding` is never modified (pure baseline).

**Step 3 — Apply Upgrades (per failing query's ground-truth docs)**

*Strategy A — `anthropic_context`:*
- For each failing ground-truth doc, read its surrounding context (adjacent docs/chunks in corpus by doc_id order).
- Feed `[previous chunk] + [current doc] + [next chunk]` to LLM → generate 1-2 sentence contextual summary.
- Re-embed as `[Context: <summary>]: {doc_text}`.
- Update vector in `anthropic_context` collection only.

*Strategy B — `centroid_pulling`:*
- Embed all 3 rephrased query variants from `dataset/rephrased_queries.json` for the failing query.
- Compute centroid $\vec{Q}_{centroid}$ = mean of 3 rephrased query vectors.
- Apply shift formula iteratively (α = 0.1 per step) until ground-truth doc reaches Top-3 or α_max hit.
- Re-normalize after each step. Update vector in `centroid_pulling` collection only.

*Strategy C — `combined_context_centroid`:*
- Apply both A and B. Update vector in `combined_context_centroid` collection only.

**Step 4 — Re-Benchmark**
- Re-run all 50 queries against all 4 collections.
- Compute same metrics: Recall@1, Recall@3, MRR, NDCG@3.
- Produce side-by-side comparison plot: baseline vs post-optimization per collection, per metric.

## Technical Implementation
*   **Dataset:** 50 queries, 2953 corpus docs, multiple ground-truth relevance judgments per query (`qrels.json`), 3 rephrased variants per query (`rephrased_queries.json`).
*   **Embedding:** Qwen3-Embedding-0.6B via LM Studio (`http://127.0.0.1:1234/v1/embeddings`), 1024-dim vectors, max corpus token length 2,252 (well within 4096 context).
*   **Search Logic:** `near_vector` cosine similarity search in Weaviate. Retrieve top-10 candidates; check if any ground-truth doc appears in top-3.
*   **Slot Allocation:** Final Top-3 reserves Slot 1 for Hyper-Adaptive result; Slots 2-3 from highest generic (non-pulled) results.
*   **Normalization:** Re-normalize to unit length after every centroid pull step.
*   **Metrics:** Recall@1, Recall@3, MRR, NDCG@3 — computed pre- and post-optimization for all 4 collections.
*   **Output:** Side-by-side bar/line chart comparing all 4 collections × all 4 metrics, before and after.

## Consequences
### Positive
*   **Zero-Runtime Overhead:** Pulling and contextualization happen at index-time; search stays a simple dot-product.
*   **Surgical Precision:** Only failing queries trigger upgrades — no unnecessary LLM calls on well-ranked docs.
*   **Measurable:** Full before/after metrics isolate the contribution of each strategy.
*   **Robustness:** Centroid over 3 rephrased queries smooths out single-phrasing noise.

### Negative
*   **Index Bloat:** 4 collections × 2953 docs = higher storage vs single collection.
*   **Maintenance:** Ground-truth labels required to trigger upgrades; degrades on out-of-distribution queries.
*   **Potential Bias:** Aggressive pulling could displace other relevant results (mitigated by Slot Allocation + α cap).

## Implementation Notes (2026-05-02)

### Architecture Change: 5 Collections
`combined_context_centroid` split into two collections to compare alpha sensitivity:
- `Combined_context_centroid` — context + pull α=0.01
- `Combined_005` — context + pull α=0.05

All collections gained tracking metadata: `context_count` (INT), `pull_count` (INT), `alpha_last` (NUMBER). Guards prevent re-processing; counts enable future multi-iteration tracking.

### One-Shot Pull (Not Iterative)
Run 1 applied a single pull step per failing doc instead of iterating until top-3. Alpha values chosen: 0.01 (plain base), 0.01/0.05 (combined). For 1024-dim unit-normalized vectors, α=0.01 shifts ~0.57° per step; α=0.05 shifts ~2.9°.

### Contextual Retrieval Format Correction
**Critical fix:** Anthropic's method prepends context as **plain text**, not in brackets.

❌ Wrong (initial implementation): `[Context: {summary}]: {doc_text}`  
✅ Correct: `{summary}\n\n{doc_text}`

The bracket format shifts doc embeddings away from plain query vectors. Plain prepend keeps vectors in the same semantic region.

### Run 1 Results (2026-05-02)
| Collection | ΔR@3 | ΔMRR | ΔNDCG@3 |
|---|---|---|---|
| Anthropic_context | −0.040 | −0.023 | −0.017 |
| Centroid_pulling (α=0.01) | **+0.060** | +0.019 | **+0.021** |
| Combined_001 (α=0.01) | +0.000 | −0.017 | −0.008 |
| Combined_005 (α=0.05) | +0.040 | **+0.036** | +0.013 |

Centroid pulling alone is strongest on R@3. Context alone hurts (embedding space mismatch — contextual retrieval designed for BM25, not dense vectors). Combined_005 best on MRR. See `wiki/synthesis/benchmark-results.md`.

### Context Generation
748 summaries generated via Gemini CLI, batched 5 docs per subprocess session, 4 parallel workers. Cached in `results/contexts.json`.

## Multi-Model Experiment (Complete, 2026-05-02)

To validate that results are model-agnostic and not artifacts of Qwen3-Embedding, the full benchmark pipeline will be replicated with a second embedding model:

**Model:** `cmiralop/BiomedNLP-PubMedBERT-Base-Uncased-Abstract-Fulltext-109M`  
**Rationale:** Domain-specific medical BERT model (109M params, 768-dim). Contrasts with Qwen3 (general-purpose, 0.6B, 1024-dim). If centroid pulling wins on both, the result is model-agnostic.

**New collections (5):** `PubmedBERT_plain`, `PubmedBERT_anthropic`, `PubmedBERT_centroid`, `PubmedBERT_combined_001`, `PubmedBERT_combined_005`

**Same alphas:** 0.01 (centroid/combined_001), 0.05 (combined_005)  
**Context summaries:** Reused from `results/contexts.json` (model-agnostic text)

**Code:** All scripts accept `--model pubmedbert` flag. Config centralized in `model_config.py`.

### PubMedBERT Results

| Strategy | ΔR@3 | ΔMRR | vs Qwen3 ΔR@3 |
|---|---|---|---|
| Anthropic context | +0.000 | -0.000 | Qwen3: −0.040 |
| Centroid α=0.01 | +0.000 | +0.003 | Qwen3: **+0.060** |
| Combined α=0.01 | +0.000 | +0.002 | Qwen3: +0.000 |
| Combined α=0.05 | **+0.020** | **+0.012** | Qwen3: **+0.040** |

**Finding:** Centroid pull nearly ineffective on PubMedBERT — doc-centroid cosine similarity is 0.05–0.19 vs 0.26–0.66 for Qwen3. PubMedBERT is an MLM not trained for retrieval; its embedding space lacks the cosine similarity structure that makes centroid pulling effective. Combined_005 the only strategy with consistent positive signal across both models.

## References
*   Anthropic (2024). *Contextual Retrieval.*
*   Nogueira et al. (2019). *Document Expansion by Query Prediction.*
*   Zielnicki & Hsiao (2025). *Orthogonal Procrustes for Embedding Alignment.*
