"""
model_config.py — Central config for embedding models and their collections.

Add a new model here to extend the benchmark to additional embedding models.
LM Studio model name must match exactly what appears in LM Studio's model list.
"""

MODELS = {
    "qwen3": {
        "lmstudio_model": "text-embedding-qwen3-embedding-0.6b",
        "vector_dim": 1024,
        "max_tokens": 4096,
        "collections": {
            "plain":        "Plain_embedding",
            "anthropic":    "Anthropic_context",
            "centroid":     "Centroid_pulling",
            "combined_001": "Combined_context_centroid",
            "combined_005": "Combined_005",
        },
        "alphas": {
            "centroid":     0.01,
            "combined_001": 0.01,
            "combined_005": 0.05,
        },
    },
    "pubmedbert": {
        # Confirm exact name in LM Studio after model loads
        "lmstudio_model": "text-embedding-biomednlp-pubmedbert-base-uncased-abstract-fulltext-109m",
        "vector_dim": 768,   # BERT base; auto-detected via probe on first use
        "max_tokens": 99999, # skip pre-validation (uses wrong Qwen3 tokenizer); LM Studio truncates at 512 natively
        "collections": {
            "plain":        "PubmedBERT_plain",
            "anthropic":    "PubmedBERT_anthropic",
            "centroid":     "PubmedBERT_centroid",
            "combined_001": "PubmedBERT_combined_001",
            "combined_005": "PubmedBERT_combined_005",
        },
        "alphas": {
            "centroid":     0.01,
            "combined_001": 0.01,
            "combined_005": 0.05,
        },
    },
}


def get_model_config(model_key: str) -> dict:
    if model_key not in MODELS:
        raise ValueError(f"Unknown model '{model_key}'. Available: {list(MODELS.keys())}")
    return MODELS[model_key]


def get_embedder(model_key: str):
    """Return EmbeddingClient configured for the given model."""
    import sys
    sys.path.insert(0, "weaviate_code")
    from embedding import EmbeddingClient
    cfg = get_model_config(model_key)
    return EmbeddingClient(
        provider="lmstudio",
        model=cfg["lmstudio_model"],
        max_tokens=cfg.get("max_tokens", 4096),
    )


def get_all_collections(model_key: str) -> list[str]:
    cfg = get_model_config(model_key)
    return list(cfg["collections"].values())
