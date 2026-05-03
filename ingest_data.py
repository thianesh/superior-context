import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "weaviate_code")))

from weaviate_code.embedding import create_embedding_client
from weaviate_code.weaviate_client import WeaviateVectorStore
from dotenv import load_dotenv

load_dotenv()

CONCURRENCY = int(os.getenv("INGEST_CONCURRENCY", "4"))

COLLECTIONS = [
    "plain_embedding",
    "anthropic_context",
    "centroid_pulling",
    "combined_context_centroid",
]

CACHE_PATH = "memory/ingestion_cache.json"

_print_lock = threading.Lock()
_thread_local = threading.local()
_counter = {"n": 0}
_counter_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def get_embedder():
    if not hasattr(_thread_local, "embedder"):
        _thread_local.embedder = create_embedding_client()
    return _thread_local.embedder


def reset_collections() -> None:
    print("Resetting all collections...", flush=True)
    embedder = create_embedding_client()
    for coll in COLLECTIONS:
        with WeaviateVectorStore(coll, embedding_client=embedder) as store:
            store.delete_collection()
            store.create_collection(1024)
            print(f"  {coll} reset", flush=True)


def process_doc(doc_id: str, doc: dict, total: int) -> str:
    embedder = get_embedder()
    doc_text = doc["text"]
    vector = embedder.embed(doc_text)
    meta = {"doc_id": doc_id, "chunk_index": 0, "total_chunks": 1}

    for coll in COLLECTIONS:
        with WeaviateVectorStore(coll) as s:
            s.insert(text=doc_text, vector=vector, metadata=meta)

    with _counter_lock:
        _counter["n"] += 1
        n = _counter["n"]

    if n % 50 == 0 or n <= 10:
        log(f"[{n}/{total}] {doc_id}")

    return doc_id


def ingest() -> None:
    reset_collections()

    print("\nLoading corpus...", flush=True)
    with open("dataset/corpus.json", "r") as f:
        corpus = json.load(f)

    total = len(corpus)
    print(f"Documents: {total} | Concurrency: {CONCURRENCY}\n", flush=True)

    if os.path.exists(CACHE_PATH):
        os.remove(CACHE_PATH)

    start = time.time()

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        futures = {
            pool.submit(process_doc, doc_id, doc, total): doc_id
            for doc_id, doc in corpus.items()
        }
        for future in as_completed(futures):
            doc_id = futures[future]
            try:
                future.result()
            except Exception as e:
                log(f"  [ERROR] {doc_id}: {e}")

            with _counter_lock:
                n = _counter["n"]

            if n % 100 == 0:
                elapsed = time.time() - start
                rate = n / elapsed if elapsed > 0 else 0
                eta = (total - n) / rate / 60 if rate > 0 else 0
                log(f"--- {n}/{total} | {rate:.2f} doc/s | ETA {eta:.1f}m ---")

    elapsed = (time.time() - start) / 60
    print(f"\nDone! {_counter['n']}/{total} docs in {elapsed:.1f}m", flush=True)


if __name__ == "__main__":
    ingest()
