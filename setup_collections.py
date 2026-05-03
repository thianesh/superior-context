"""
setup_collections.py — One-time setup per embedding model.

Usage:
  python setup_collections.py --model qwen3       # default, already run
  python setup_collections.py --model pubmedbert  # run when PubMedBERT ready

For a new model:
  1. Adds tracking properties to existing collections (if any).
  2. Creates all 5 collections.
  3. Seeds combined_005-equivalent from plain collection (copies vectors).
"""
import argparse, sys, time
sys.path.insert(0, "weaviate_code")

import weaviate
import weaviate.classes as wvc
from weaviate.classes.config import Property, DataType, Configure

from model_config import get_model_config, get_embedder

TRACKING_PROPS = [
    Property(name="context_count", data_type=DataType.INT),
    Property(name="pull_count", data_type=DataType.INT),
    Property(name="alpha_last", data_type=DataType.NUMBER),
]
BASE_PROPS = [
    Property(name="text", data_type=DataType.TEXT),
    Property(name="source", data_type=DataType.TEXT),
    Property(name="chunk_index", data_type=DataType.INT),
    Property(name="total_chunks", data_type=DataType.INT),
    Property(name="doc_id", data_type=DataType.TEXT),
]
BATCH_SIZE = 200


def ensure_collection(client: weaviate.WeaviateClient, name: str, vector_dim: int) -> None:
    if client.collections.exists(name):
        # add any missing tracking props
        coll = client.collections.get(name)
        existing = {p.name for p in coll.config.get().properties}
        for prop in TRACKING_PROPS:
            if prop.name not in existing:
                coll.config.add_property(prop)
                print(f"  [{name}] added {prop.name}")
        return

    all_props = BASE_PROPS + TRACKING_PROPS
    client.collections.create(
        name=name,
        vectorizer_config=Configure.Vectorizer.none(),
        vector_index_config=Configure.VectorIndex.hnsw(
            distance_metric=wvc.config.VectorDistances.COSINE,
        ),
        properties=all_props,
    )
    print(f"  Created {name} (dim={vector_dim})")


def seed_from_plain(client: weaviate.WeaviateClient, plain_name: str, target_name: str) -> None:
    """Copy all objects+vectors from plain collection into target."""
    source = client.collections.get(plain_name)
    target = client.collections.get(target_name)

    count = source.aggregate.over_all(total_count=True).total_count or 0
    if target.aggregate.over_all(total_count=True).total_count == count:
        print(f"  {target_name} already seeded ({count} docs)")
        return

    print(f"  Seeding {target_name} from {plain_name}...")
    copied = 0
    offset = 0
    t0 = time.time()

    while True:
        resp = source.query.fetch_objects(
            limit=BATCH_SIZE,
            offset=offset,
            return_properties=["text", "source", "chunk_index", "total_chunks", "doc_id"],
            include_vector=True,
        )
        if not resp.objects:
            break

        with target.batch.fixed_size(batch_size=BATCH_SIZE) as batch:
            for obj in resp.objects:
                props = dict(obj.properties)
                props["context_count"] = 0
                props["pull_count"] = 0
                props["alpha_last"] = 0.0
                batch.add_object(
                    properties=props,
                    vector=obj.vector["default"],
                    uuid=str(obj.uuid),
                )

        copied += len(resp.objects)
        offset += BATCH_SIZE
        if len(resp.objects) < BATCH_SIZE:
            break

    print(f"  Seeded {copied} objects in {time.time()-t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3", help="Model key from model_config.py")
    args = parser.parse_args()

    cfg = get_model_config(args.model)
    colls = cfg["collections"]
    dim = cfg["vector_dim"]

    print(f"Setting up collections for model: {args.model} (dim={dim})")

    client = weaviate.connect_to_local()
    try:
        # Create/update all collections
        for key, name in colls.items():
            ensure_collection(client, name, dim)

        # Seed combined collections from plain (if not already done)
        for key in ("combined_001", "combined_005"):
            target = colls[key]
            plain = colls["plain"]
            if target != plain:
                seed_from_plain(client, plain, target)

        print("\nDone.")
    finally:
        client.close()


if __name__ == "__main__":
    main()
