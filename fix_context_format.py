"""
fix_context_format.py — One-time fix for wrong [Context: ...]: prefix.

Anthropic contextual retrieval uses plain text prepend, not bracket format.
This script:
  1. Finds all contextualized docs in Anthropic_context, Combined_context_centroid, Combined_005
  2. Strips [Context: ...]: wrapper, rebuilds as plain: "{summary}\n\n{original_text}"
  3. Re-embeds and updates vector
  4. For Combined_* collections: re-applies centroid pull on top of corrected vector

Safe to re-run — compares text to detect already-fixed docs.
"""
import argparse, json, sys, time
sys.path.insert(0, "weaviate_code")

import numpy as np
import weaviate
from weaviate.classes.query import Filter

from embedding import EmbeddingClient
from model_config import get_model_config

ALPHA = {"Combined_context_centroid": 0.01, "Combined_005": 0.05}
FETCH_PROPS = ["doc_id", "text", "context_count", "pull_count", "alpha_last"]
BATCH = 100


def load_data():
    with open("dataset/corpus.json") as f:
        corpus = json.load(f)
    with open("dataset/qrels.json") as f:
        qrels = json.load(f)
    with open("dataset/rephrased_queries.json") as f:
        rephrased = json.load(f)
    with open("results/contexts.json") as f:
        ctx_cache = json.load(f)
    with open("results/baseline.json") as f:
        baseline = json.load(f)
    return corpus, qrels, rephrased, ctx_cache, baseline


def build_doc_to_rephrases(qrels: dict, rephrased: dict, failing_qids: set) -> dict[str, list[str]]:
    """Map doc_id → rephrased queries (from first failing query that references it)."""
    mapping: dict[str, list[str]] = {}
    for qid in failing_qids:
        rephs = rephrased.get(qid, [])
        for doc_id in qrels.get(qid, []):
            if doc_id not in mapping:
                mapping[doc_id] = rephs
    return mapping


def centroid_pull(doc_vector: list[float], rephrase_vectors: list[list[float]], alpha: float) -> list[float]:
    centroid = np.mean(rephrase_vectors, axis=0)
    centroid /= np.linalg.norm(centroid)
    v = np.array(doc_vector, dtype=np.float64)
    v_new = v - (v - centroid) * alpha
    v_new /= np.linalg.norm(v_new)
    return v_new.tolist()


def fetch_all_contextualized(coll) -> list:
    """Fetch all objects with context_count > 0."""
    objects = []
    offset = 0
    while True:
        resp = coll.query.fetch_objects(
            filters=Filter.by_property("context_count").greater_than(0),
            limit=BATCH,
            offset=offset,
            include_vector=True,
            return_properties=FETCH_PROPS,
        )
        if not resp.objects:
            break
        objects.extend(resp.objects)
        offset += BATCH
        if len(resp.objects) < BATCH:
            break
    return objects


def fix_collection(
    coll,
    coll_name: str,
    corpus: dict,
    ctx_cache: dict,
    doc_to_rephrases: dict,
    embedder: EmbeddingClient,
    is_combined: bool,
) -> tuple[int, int]:
    objects = fetch_all_contextualized(coll)
    print(f"  {coll_name}: {len(objects)} contextualized docs")

    fixed = 0
    skipped = 0

    for obj in objects:
        doc_id = obj.properties.get("doc_id")
        current_text = obj.properties.get("text", "")
        uuid = str(obj.uuid)

        # detect already-fixed (no bracket prefix)
        if not current_text.startswith("[Context:"):
            skipped += 1
            continue

        original_text = corpus.get(doc_id, {}).get("text", "")
        summary = ctx_cache.get(doc_id)
        if not summary or not original_text:
            print(f"    [WARN] missing summary or corpus text for {doc_id}")
            skipped += 1
            continue

        # plain text prepend (Anthropic format)
        enriched_text = f"{summary}\n\n{original_text}"
        new_vector = embedder.embed(enriched_text)

        if is_combined:
            # re-apply centroid pull on top of corrected context vector
            alpha = ALPHA[coll_name]
            rephrases = doc_to_rephrases.get(doc_id, [])
            if rephrases:
                reph_vectors = [embedder.embed(r) for r in rephrases]
                new_vector = centroid_pull(new_vector, reph_vectors, alpha)

        coll.data.update(
            uuid=uuid,
            properties={"text": enriched_text},
            vector=new_vector,
        )
        fixed += 1

        if fixed % 50 == 0:
            print(f"    fixed {fixed}/{len(objects) - skipped}...")

    return fixed, skipped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3")
    args = parser.parse_args()

    cfg = get_model_config(args.model)
    colls = cfg["collections"]
    alphas = cfg["alphas"]

    print(f"Loading data (model: {args.model})...")
    corpus, qrels, rephrased, ctx_cache, baseline = load_data()

    plain_name = colls["plain"]
    pq = baseline["collections"][plain_name]["per_query"]
    failing_qids = {qid for qid, m in pq.items() if m["recall@3"] == 0.0}
    doc_to_rephrases = build_doc_to_rephrases(qrels, rephrased, failing_qids)

    embedder = EmbeddingClient(provider="lmstudio", model=cfg["lmstudio_model"])

    client = weaviate.connect_to_local()
    try:
        for coll_name, is_combined in [
            (colls["anthropic"], False),
            (colls["combined_001"], True),
            (colls["combined_005"], True),
        ]:
            print(f"\nFixing {coll_name}...")
            t0 = time.time()
            coll = client.collections.get(coll_name)
            alpha = alphas.get("combined_001" if "001" in coll_name else "combined_005", 0.01)
            fixed, skipped = fix_collection(
                coll, coll_name, corpus, ctx_cache, doc_to_rephrases, embedder, is_combined
            )
            print(f"  Done in {time.time()-t0:.1f}s | fixed: {fixed} | already-ok: {skipped}")
    finally:
        client.close()

    print("\nAll collections fixed. Run: python benchmark.py --out results/post_tune.json")


if __name__ == "__main__":
    main()
