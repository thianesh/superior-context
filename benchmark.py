"""
benchmark.py — Evaluate all 5 collections for a given embedding model on 50 MediQA queries.

Metrics per collection (averaged over 50 queries):
  Recall@1, Recall@3, MRR, NDCG@3

Usage:
  python benchmark.py                              # qwen3, saves results/baseline.json
  python benchmark.py --model pubmedbert --out results/pubmedbert_baseline.json
  from benchmark import run_benchmark              # importable
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, "weaviate_code")

import weaviate
from embedding import EmbeddingClient
from model_config import get_model_config, get_all_collections, get_embedder

TOP_K = 10
SEARCH_PROPS = ["doc_id"]


def load_data():
    with open("dataset/queries.json") as f:
        queries = json.load(f)
    with open("dataset/qrels.json") as f:
        qrels = json.load(f)
    return queries, qrels


def compute_metrics(result_doc_ids: list[str], relevant_ids: list[str]) -> dict:
    relevant_set = set(relevant_ids)
    ranks = [i + 1 for i, did in enumerate(result_doc_ids) if did in relevant_set]

    if not ranks:
        return {"recall@1": 0.0, "recall@3": 0.0, "mrr": 0.0, "ndcg@3": 0.0}

    best = min(ranks)
    recall1 = 1.0 if best <= 1 else 0.0
    recall3 = 1.0 if best <= 3 else 0.0
    mrr = 1.0 / best

    dcg = sum(1.0 / math.log2(r + 1) for r in ranks if r <= 3)
    n_ideal = min(len(relevant_ids), 3)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_ideal))
    ndcg3 = dcg / idcg if idcg > 0 else 0.0

    return {"recall@1": recall1, "recall@3": recall3, "mrr": mrr, "ndcg@3": ndcg3}


def benchmark_collection(client, collection_name, queries, qrels, embedder) -> tuple[dict, dict]:
    coll = client.collections.get(collection_name)
    totals = {"recall@1": 0.0, "recall@3": 0.0, "mrr": 0.0, "ndcg@3": 0.0}
    per_query: dict[str, dict] = {}

    for q in queries:
        qid = q["id"]
        relevant = qrels.get(qid, [])
        vec = embedder.embed(q["text"])

        resp = coll.query.near_vector(
            near_vector=vec,
            limit=TOP_K,
            return_properties=SEARCH_PROPS,
        )
        result_ids = [obj.properties.get("doc_id", "") for obj in resp.objects]
        m = compute_metrics(result_ids, relevant)
        per_query[qid] = m
        for k in totals:
            totals[k] += m[k]

    n = len(queries)
    avg = {k: v / n for k, v in totals.items()}
    return avg, per_query


def run_benchmark(model_key: str = "qwen3", verbose: bool = True) -> dict:
    cfg = get_model_config(model_key)
    collections = list(cfg["collections"].values())
    embedder = get_embedder(model_key)

    queries, qrels = load_data()
    results: dict[str, dict] = {}

    client = weaviate.connect_to_local()
    try:
        for name in collections:
            if not client.collections.exists(name):
                if verbose:
                    print(f"  SKIP {name} (not found)")
                continue
            t0 = time.time()
            avg, per_query = benchmark_collection(client, name, queries, qrels, embedder)
            elapsed = time.time() - t0
            results[name] = {"avg": avg, "per_query": per_query}
            if verbose:
                print(
                    f"{name:40s} | "
                    f"R@1={avg['recall@1']:.3f}  "
                    f"R@3={avg['recall@3']:.3f}  "
                    f"MRR={avg['mrr']:.3f}  "
                    f"NDCG@3={avg['ndcg@3']:.3f}  "
                    f"| {elapsed:.1f}s"
                )
    finally:
        client.close()

    return results


def find_failures(results: dict, qrels: dict, model_key: str = "qwen3") -> set[str]:
    """Return query IDs where no ground-truth doc appears in top-3 (based on plain collection)."""
    cfg = get_model_config(model_key)
    plain_name = cfg["collections"]["plain"]
    per_query = results.get(plain_name, {}).get("per_query", {})
    return {qid for qid, m in per_query.items() if m["recall@3"] == 0.0}


def save_results(results: dict, path: str) -> None:
    import datetime
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    output = {
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "collections": results,
    }
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3")
    parser.add_argument("--out", default=None, help="Output JSON path")
    args = parser.parse_args()

    default_out = f"results/{args.model}_baseline.json" if args.out is None else args.out

    print(f"=== Benchmark — {args.model} ===")
    print(f"{'Collection':40s} | R@1    R@3    MRR    NDCG@3")
    print("-" * 78)
    results = run_benchmark(model_key=args.model, verbose=True)
    save_results(results, default_out)
