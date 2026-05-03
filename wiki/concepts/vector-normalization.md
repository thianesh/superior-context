---
type: concept
title: "Vector Normalization"
tags: [embedding, optimization]
sources: [adr-001]
created: 2026-05-02
updated: 2026-05-02
---

# Vector Normalization

Re-scaling a vector to unit length (L2 norm = 1) after any arithmetic operation that modifies it. Required after every [[iterative-centroid-pulling]] step to preserve cosine similarity semantics.

## Why It's Required After Centroid Pulling

The shift formula moves $\vec{A}_{old}$ partway toward $\vec{Q}_{centroid}$:

$$\vec{A}_{new} = \vec{A}_{old} - (\vec{A}_{old} - \vec{Q}_{centroid}) \times \alpha$$

If both $\vec{A}_{old}$ and $\vec{Q}_{centroid}$ are unit vectors, the result $\vec{A}_{new}$ is generally NOT unit length (it's a linear interpolation between two unit vectors, which lands inside the unit sphere, not on it).

Weaviate uses HNSW with cosine distance. Cosine distance is direction-only — it normalizes internally. However, the vectors stored in the index are used as-is in HNSW graph construction and distance calculations. Magnitude-inflated vectors can cause subtle numerical inconsistencies in approximate nearest neighbor graphs. Re-normalizing before insertion keeps behavior predictable.

## The Operation

```python
import numpy as np

def normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm
```

Applied after each iteration of the centroid pull loop, before checking rank.

## Not Required for Contextual Retrieval

[[contextual-retrieval]] produces a fresh embedding from the LM Studio API — the embedding model outputs unit-normalized vectors by default (standard for embedding models). No post-processing normalization needed.

## References

- [[adr-001]]
- [[iterative-centroid-pulling]]
