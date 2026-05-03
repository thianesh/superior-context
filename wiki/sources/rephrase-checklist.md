---
type: source
title: "Medical Query Rephrase Validation Checklist"
raw: "raw/rephrase-checklist.md"
ingested: 2026-05-02
tags: [medical, dataset, optimization, retrieval]
entities: [mediqa-dataset]
concepts: [iterative-centroid-pulling, query-passage-asymmetry]
created: 2026-05-02
updated: 2026-05-02
---

# Medical Query Rephrase Validation Checklist

Defines the quality criteria that rephrased query variants must satisfy before they can be used in [[iterative-centroid-pulling]]. A rephrased query is accepted only if it passes **all** criteria.

## The Five Criteria

### 1. Medical Entity Integrity
- Zero entity loss: all primary medical entities (diseases, drugs, anatomy, procedures) present.
- No synonym misalignment: formal↔colloquial swaps keep identical medical semantics.
- No specific-to-general drift: `Type 2 Diabetes` must not become `Diabetes` unless original was already general.

### 2. Intent & Scope Consistency
- Action verb alignment: core goal (dosage / side effect / contraindication / diagnosis) identical.
- No intent expansion: no additional information requested vs the original.
- Temporal/demographic consistency: population (`pediatric`, `elderly`) and timeframes strictly preserved.

### 3. Factuality & Hallucination Control
- No entity injection: no new conditions, drugs, or symptoms added.
- Relationship preservation: `Drug A's effect on Condition B` cannot flip to `Condition B's effect on Drug A`.

### 4. Linguistic Diversity (Required for Centroid Pulling)
- Grammatical variation: sentence structure differs from original (question → imperative → statement).
- Vocabulary shift: different non-medical keywords while keeping medical entities stable (`usage` vs `administration` vs `application`).

### 5. Metadata/Format
- Plain text only: no markdown, no quotes, no conversational filler.
- Comparable length to original.

## Why This Matters for Centroid Pulling

The centroid $\vec{Q}_{centroid}$ is the mean of 3 rephrased query vectors. If rephrases are too similar to each other (low linguistic diversity), the centroid degenerates toward a single point and provides no robustness benefit. Criteria 4 (Linguistic Diversity) is specifically calibrated to ensure the 3 variants span meaningfully different regions of embedding space while remaining semantically equivalent.

Criteria 1-3 are safety rails: a centroid computed from semantically-drifted rephrasings would pull document vectors in the wrong direction — potentially worsening retrieval rather than improving it.

## Where this fits

- [[iterative-centroid-pulling]]
- [[mediqa-dataset]]
- [[query-passage-asymmetry]]
