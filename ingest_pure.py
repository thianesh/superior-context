"""
ingest_pure.py — Embed all corpus docs as plain text into all 5 collections for a given model.

Usage:
  python ingest_pure.py --model qwen3       # default
  python ingest_pure.py --model pubmedbert

Phase 1: generates one embedding per doc and writes identical vectors to all 5 collections.
This establishes a clean, measurable baseline where all collections are identical.
"""
import argparse, json, sys, time
sys.path.insert(0, "weaviate_code")

import weaviate
import weaviate.classes as wvc
from weaviate.classes.config import Property, DataType, Configure

from embedding import EmbeddingClient
from model_config import get_model_config, get_embedder


def ingest(model_key: str) -> None:
    cfg = get_model_config(model_key)
    colls = list(cfg["collections"].values())

    print(f"Model: {model_key} ({cfg['lmstudio_model']})")
    embedder = get_embedder(model_key)

    # Detect actual vector dim via probe
    probe_dim = len(embedder.embed("probe"))
    print(f"Vector dim (probe): {probe_dim}")

    with open("dataset/corpus.json") as f:
        corpus = json.load(f)

    client = weaviate.connect_to_local()
    try:
        # Reset collections
        print("Resetting collections...")
        for name in colls:
            if client.collections.exists(name):
                client.collections.delete(name)
                print(f"  Deleted {name}")
            client.collections.create(
                name=name,
                vectorizer_config=Configure.Vectorizer.none(),
                vector_index_config=Configure.VectorIndex.hnsw(
                    distance_metric=wvc.config.VectorDistances.COSINE,
                ),
                properties=[
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="source", data_type=DataType.TEXT),
                    Property(name="chunk_index", data_type=DataType.INT),
                    Property(name="total_chunks", data_type=DataType.INT),
                    Property(name="doc_id", data_type=DataType.TEXT),
                    Property(name="context_count", data_type=DataType.INT),
                    Property(name="pull_count", data_type=DataType.INT),
                    Property(name="alpha_last", data_type=DataType.NUMBER),
                ],
            )
            print(f"  Created {name}")

        # Ingest
        print(f"\nIngesting {len(corpus)} docs into {len(colls)} collections...")
        count = 0
        t0 = time.time()

        for doc_id, doc in corpus.items():
            vector = embedder.embed(doc["text"])
            meta = {"doc_id": doc_id, "chunk_index": 0, "total_chunks": 1,
                    "context_count": 0, "pull_count": 0, "alpha_last": 0.0}

            for name in colls:
                coll = client.collections.get(name)
                coll.data.insert(
                    properties={"text": doc["text"], **meta},
                    vector=vector,
                )

            count += 1
            if count % 100 == 0:
                elapsed = time.time() - t0
                rate = count / elapsed
                eta = (len(corpus) - count) / rate
                print(f"  {count}/{len(corpus)} | {rate:.1f} doc/s | ETA {eta/60:.1f}m")

        print(f"\nDone. {count} docs × {len(colls)} collections in {(time.time()-t0)/60:.1f}m")

    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3")
    args = parser.parse_args()
    ingest(args.model)
