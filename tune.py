"""
tune.py — Apply targeted upgrades to 4 non-control collections for a given model.

Flow:
  1. Run baseline benchmark across all 5 collections.
  2. Identify failing queries: no ground-truth doc in top-3 of plain collection.
  3. For each failing query's ground-truth docs, apply strategy per collection:
       anthropic    → contextualize only              (guard: context_count == 0)
       centroid     → pull on plain, α=0.01           (guard: pull_count == 0)
       combined_001 → contextualize + pull α=0.01     (guards independent)
       combined_005 → contextualize + pull α=0.05     (guards independent)
  4. Re-run benchmark and print before/after comparison.

Usage:
  python tune.py                    # qwen3
  python tune.py --model pubmedbert

Metadata tracked per object:
  context_count (int): times contextualization applied
  pull_count (int):    times centroid pull applied
  alpha_last (float):  alpha used in most recent pull
"""
import argparse, json, os, sys, time
sys.path.insert(0, "weaviate_code")

import numpy as np
import weaviate
from weaviate.classes.query import Filter

from embedding import EmbeddingClient
from model_config import get_model_config, get_embedder
from benchmark import run_benchmark, find_failures, save_results

CONTEXTS_CACHE = "results/contexts.json"
FETCH_PROPS = ["doc_id", "text", "chunk_index", "total_chunks", "context_count", "pull_count", "alpha_last"]


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------

def load_corpus_ids() -> set[str]:
    with open("dataset/corpus.json") as f:
        return set(json.load(f).keys())


# ---------------------------------------------------------------------------
# Context cache
# ---------------------------------------------------------------------------

_context_cache: dict[str, str] | None = None


def load_context_cache() -> dict[str, str]:
    global _context_cache
    if _context_cache is None:
        if not os.path.exists(CONTEXTS_CACHE):
            raise FileNotFoundError(
                f"Context cache not found at {CONTEXTS_CACHE}. "
                "Run: python generate_contexts.py"
            )
        with open(CONTEXTS_CACHE) as f:
            _context_cache = json.load(f)
        print(f"Loaded context cache: {len(_context_cache)} entries")
    return _context_cache


def get_context_summary(doc_id: str) -> str:
    cache = load_context_cache()
    if doc_id not in cache:
        raise KeyError(f"No cached context for {doc_id}. Re-run generate_contexts.py.")
    return cache[doc_id]


# ---------------------------------------------------------------------------
# Vector math
# ---------------------------------------------------------------------------

def centroid_pull(doc_vector: list[float], rephrase_vectors: list[list[float]], alpha: float) -> list[float]:
    centroid = np.mean(rephrase_vectors, axis=0)
    centroid /= np.linalg.norm(centroid)
    v = np.array(doc_vector, dtype=np.float64)
    v_new = v - (v - centroid) * alpha
    v_new /= np.linalg.norm(v_new)
    return v_new.tolist()


# ---------------------------------------------------------------------------
# Weaviate helpers
# ---------------------------------------------------------------------------

def fetch_doc(coll, doc_id: str) -> tuple[str | None, dict | None, list[float] | None]:
    resp = coll.query.fetch_objects(
        filters=Filter.by_property("doc_id").equal(doc_id),
        limit=1,
        include_vector=True,
        return_properties=FETCH_PROPS,
    )
    if not resp.objects:
        return None, None, None
    obj = resp.objects[0]
    return str(obj.uuid), dict(obj.properties), obj.vector["default"]


def safe_int(val) -> int:
    return val if isinstance(val, int) else 0


# ---------------------------------------------------------------------------
# Strategy implementations
# ---------------------------------------------------------------------------

def apply_context(coll, doc_id: str, embedder: EmbeddingClient) -> bool:
    uuid, props, _ = fetch_doc(coll, doc_id)
    if uuid is None:
        print(f"    [WARN] {doc_id} not found")
        return False
    if safe_int(props.get("context_count")) > 0:
        return False

    summary = get_context_summary(doc_id)
    doc_text = props.get("text", "")
    enriched_text = f"{summary}\n\n{doc_text}"
    new_vector = embedder.embed(enriched_text)

    coll.data.update(
        uuid=uuid,
        properties={"text": enriched_text, "context_count": safe_int(props.get("context_count")) + 1},
        vector=new_vector,
    )
    return True


def apply_pull(coll, doc_id: str, rephrases: list[str], alpha: float, embedder: EmbeddingClient) -> bool:
    uuid, props, current_vector = fetch_doc(coll, doc_id)
    if uuid is None:
        print(f"    [WARN] {doc_id} not found")
        return False
    if safe_int(props.get("pull_count")) > 0:
        return False

    reph_vectors = [embedder.embed(r) for r in rephrases]
    new_vector = centroid_pull(current_vector, reph_vectors, alpha)

    coll.data.update(
        uuid=uuid,
        properties={"pull_count": safe_int(props.get("pull_count")) + 1, "alpha_last": alpha},
        vector=new_vector,
    )
    return True


def apply_combined(coll, doc_id: str, rephrases: list[str], alpha: float, embedder: EmbeddingClient) -> bool:
    uuid, props, current_vector = fetch_doc(coll, doc_id)
    if uuid is None:
        print(f"    [WARN] {doc_id} not found")
        return False

    did_context = False
    did_pull = False

    if safe_int(props.get("context_count")) == 0:
        summary = get_context_summary(doc_id)
        enriched_text = f"{summary}\n\n{props.get('text', '')}"
        new_vector = embedder.embed(enriched_text)
        coll.data.update(
            uuid=uuid,
            properties={"text": enriched_text, "context_count": safe_int(props.get("context_count")) + 1},
            vector=new_vector,
        )
        current_vector = new_vector
        did_context = True

    if safe_int(props.get("pull_count")) == 0:
        if not did_context:
            _, _, current_vector = fetch_doc(coll, doc_id)
        reph_vectors = [embedder.embed(r) for r in rephrases]
        new_vector = centroid_pull(current_vector, reph_vectors, alpha)
        coll.data.update(
            uuid=uuid,
            properties={"pull_count": safe_int(props.get("pull_count")) + 1, "alpha_last": alpha},
            vector=new_vector,
        )
        did_pull = True

    return did_context or did_pull


# ---------------------------------------------------------------------------
# Main tuning loop
# ---------------------------------------------------------------------------

def tune(model_key: str = "qwen3") -> None:
    cfg = get_model_config(model_key)
    colls_cfg = cfg["collections"]
    alphas = cfg["alphas"]
    embedder = get_embedder(model_key)

    baseline_path = f"results/{model_key}_baseline.json"
    post_path = f"results/{model_key}_post_tune.json"

    print(f"Model: {model_key}")
    with open("dataset/qrels.json") as f:
        qrels = json.load(f)
    with open("dataset/rephrased_queries.json") as f:
        rephrased = json.load(f)
    corpus_ids = load_corpus_ids()

    print(f"\n=== Step 1: Baseline Benchmark ({model_key}) ===")
    print(f"{'Collection':40s} | R@1    R@3    MRR    NDCG@3")
    print("-" * 78)
    baseline = run_benchmark(model_key=model_key, verbose=True)
    save_results(baseline, baseline_path)

    failing_qids = find_failures(baseline, qrels, model_key=model_key)
    print(f"\nFailing queries: {len(failing_qids)}/{len(qrels)}")
    if not failing_qids:
        print("No failures — nothing to tune.")
        return

    print(f"\n=== Step 2: Targeted Upgrades ({model_key}) ===")
    client = weaviate.connect_to_local()

    try:
        coll_ac = client.collections.get(colls_cfg["anthropic"])
        coll_cp = client.collections.get(colls_cfg["centroid"])
        coll_cc = client.collections.get(colls_cfg["combined_001"])
        coll_c5 = client.collections.get(colls_cfg["combined_005"])

        for qid in sorted(failing_qids):
            relevant_docs = qrels.get(qid, [])
            rephrases = rephrased.get(qid, [])
            print(f"\n  Query {qid} | {len(relevant_docs)} ground-truth docs")

            for doc_id in relevant_docs:
                if doc_id not in corpus_ids:
                    continue

                updated = apply_context(coll_ac, doc_id, embedder)
                print(f"    {doc_id} | anthropic:    {'updated' if updated else 'skipped'}")

                updated = apply_pull(coll_cp, doc_id, rephrases, alphas["centroid"], embedder)
                print(f"    {doc_id} | centroid:     {'updated' if updated else 'skipped'}")

                updated = apply_combined(coll_cc, doc_id, rephrases, alphas["combined_001"], embedder)
                print(f"    {doc_id} | combined_001: {'updated' if updated else 'skipped'}")

                updated = apply_combined(coll_c5, doc_id, rephrases, alphas["combined_005"], embedder)
                print(f"    {doc_id} | combined_005: {'updated' if updated else 'skipped'}")

    finally:
        client.close()

    print(f"\n=== Step 3: Post-Upgrade Benchmark ({model_key}) ===")
    print(f"{'Collection':40s} | R@1    R@3    MRR    NDCG@3")
    print("-" * 78)
    post = run_benchmark(model_key=model_key, verbose=True)
    save_results(post, post_path)

    all_colls = list(cfg["collections"].values())
    print(f"\n=== Delta (post - baseline) ===")
    print(f"{'Collection':40s} | ΔR@1   ΔR@3   ΔMRR   ΔNDCG@3")
    print("-" * 78)
    for name in all_colls:
        if name not in baseline or name not in post:
            continue
        b = baseline[name]["avg"]
        p = post[name]["avg"]
        print(
            f"{name:40s} | "
            f"{p['recall@1']-b['recall@1']:+.3f}  "
            f"{p['recall@3']-b['recall@3']:+.3f}  "
            f"{p['mrr']-b['mrr']:+.3f}  "
            f"{p['ndcg@3']-b['ndcg@3']:+.3f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3")
    args = parser.parse_args()
    tune(model_key=args.model)
