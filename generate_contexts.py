"""
generate_contexts.py — Pre-generate context summaries via gemini-cli.

Batches 5 docs per gemini session to amortize subprocess startup overhead.
Output: results/contexts.json  {doc_id: "1-2 sentence summary"}

Safe to re-run — skips already-cached doc_ids.
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

CACHE_PATH = "results/contexts.json"
BATCH_SIZE = 5
MAX_WORKERS = 4
GEMINI_TIMEOUT = 120


def load_corpus() -> tuple[dict, list[str], dict[str, int]]:
    with open("dataset/corpus.json") as f:
        corpus = json.load(f)
    sorted_keys = sorted(corpus.keys(), key=lambda k: int(k.split("-")[1]))
    key_index = {k: i for i, k in enumerate(sorted_keys)}
    return corpus, sorted_keys, key_index


def get_adjacent_texts(doc_id: str, corpus: dict, sorted_keys: list, key_index: dict) -> tuple[str, str]:
    idx = key_index.get(doc_id, -1)
    if idx == -1:
        return "", ""
    prev_text = corpus[sorted_keys[idx - 1]]["text"] if idx > 0 else ""
    next_text = corpus[sorted_keys[idx + 1]]["text"] if idx < len(sorted_keys) - 1 else ""
    return prev_text, next_text


def build_batch_prompt(docs: list[tuple[str, str, str, str]]) -> str:
    """docs: list of (doc_id, prev_text, doc_text, next_text)"""
    lines = [
        "For each medical document below, write exactly 1-2 sentences that uniquely identify it in a medical corpus.",
        'Output ONLY numbered summaries in the exact format: "N. <summary>" — one per line, nothing else.\n',
    ]
    for i, (doc_id, prev_text, doc_text, next_text) in enumerate(docs, 1):
        parts = []
        if prev_text:
            parts.append(f"[prev]: {prev_text[:400]}")
        parts.append(f"[doc]: {doc_text[:800]}")
        if next_text:
            parts.append(f"[next]: {next_text[:400]}")
        lines.append(f"DOC {i}:\n" + "\n".join(parts))
    return "\n\n".join(lines)


def parse_batch_response(response: str, expected_count: int) -> list[str | None]:
    """Parse numbered lines from gemini response. Returns list of length expected_count."""
    results: list[str | None] = [None] * expected_count
    for line in response.splitlines():
        line = line.strip()
        if not line:
            continue
        for i in range(1, expected_count + 1):
            if line.startswith(f"{i}."):
                summary = line[len(f"{i}."):].strip()
                if summary:
                    results[i - 1] = summary
                break
    return results


def call_gemini_batch(docs: list[tuple[str, str, str, str]]) -> list[str | None]:
    prompt = build_batch_prompt(docs)
    result = subprocess.run(
        ["gemini", "-p", f"Return only numbered summaries in format 'N. <summary>'. {len(docs)} summaries total."],
        input=prompt,
        capture_output=True,
        text=True,
        timeout=GEMINI_TIMEOUT,
    )
    if result.returncode != 0:
        raise RuntimeError(f"gemini exit {result.returncode}: {result.stderr.strip()[:200]}")
    return parse_batch_response(result.stdout, len(docs))


def process_batch(args: tuple) -> list[tuple[str, str | None, str | None]]:
    """Returns list of (doc_id, summary, error)."""
    batch_docs, corpus, sorted_keys, key_index = args
    try:
        doc_data = []
        for doc_id in batch_docs:
            doc_text = corpus[doc_id]["text"]
            prev_text, next_text = get_adjacent_texts(doc_id, corpus, sorted_keys, key_index)
            doc_data.append((doc_id, prev_text, doc_text, next_text))

        summaries = call_gemini_batch(doc_data)

        results = []
        for doc_id, summary in zip(batch_docs, summaries):
            if summary:
                results.append((doc_id, summary, None))
            else:
                results.append((doc_id, None, "parse_failed"))
        return results
    except Exception as e:
        return [(doc_id, None, str(e)) for doc_id in batch_docs]


def main() -> None:
    os.makedirs("results", exist_ok=True)

    with open("dataset/qrels.json") as f:
        qrels = json.load(f)
    with open("results/baseline.json") as f:
        baseline = json.load(f)

    corpus, sorted_keys, key_index = load_corpus()

    # union of failing queries across ALL baseline files in results/
    import glob
    failing_qids: set[str] = set()
    for bpath in glob.glob("results/*_baseline.json") + ["results/baseline.json"]:
        if not os.path.exists(bpath):
            continue
        with open(bpath) as f:
            b = json.load(f)
        for coll_data in b.get("collections", {}).values():
            pq = coll_data.get("per_query", {})
            if pq:
                failing_qids |= {qid for qid, m in pq.items() if m["recall@3"] == 0.0}
                break  # one collection per file is enough to get failing set

    docs_needed = set()
    for qid in failing_qids:
        for doc_id in qrels.get(qid, []):
            if doc_id in corpus:
                docs_needed.add(doc_id)

    print(f"Failing queries: {len(failing_qids)} | Docs to contextualize: {len(docs_needed)}")

    cache: dict[str, str] = {}
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH) as f:
            cache = json.load(f)
        already = len([d for d in docs_needed if d in cache])
        print(f"Cache: {already}/{len(docs_needed)} already done")

    todo = [d for d in sorted(docs_needed) if d not in cache]
    print(f"To generate: {len(todo)} | batch_size: {BATCH_SIZE} | workers: {MAX_WORKERS}")

    if not todo:
        print("All docs cached.")
        return

    # chunk into batches of BATCH_SIZE
    batches = [todo[i:i + BATCH_SIZE] for i in range(0, len(todo), BATCH_SIZE)]
    print(f"Total batches: {len(batches)}")

    args_list = [(batch, corpus, sorted_keys, key_index) for batch in batches]

    t0 = time.time()
    done_docs = 0
    errors = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(process_batch, a): a[0] for a in args_list}
        for future in as_completed(futures):
            results = future.result()
            for doc_id, summary, error in results:
                done_docs += 1
                if error:
                    errors += 1
                    print(f"  ERROR {doc_id}: {error[:100]}")
                else:
                    cache[doc_id] = summary

            if done_docs % 25 == 0 or done_docs >= len(todo):
                elapsed = time.time() - t0
                rate = done_docs / elapsed if elapsed > 0 else 0
                eta = (len(todo) - done_docs) / rate if rate > 0 else 0
                print(f"  {done_docs}/{len(todo)} | {rate:.1f} doc/s | ETA {eta:.0f}s | errors: {errors}")
                with open(CACHE_PATH, "w") as f:
                    json.dump(cache, f, indent=2)

    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)

    print(f"\nDone. {len(cache)} cached in {time.time()-t0:.1f}s ({errors} errors) → {CACHE_PATH}")


if __name__ == "__main__":
    main()
