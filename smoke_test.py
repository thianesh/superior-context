import asyncio
from server import (
    weaviate_create_collection,
    weaviate_delete_collection,
    weaviate_add_data,
    update_chunk_content, 
    get_chunk_context, 
    run_centroid_pull, 
    evaluate_rank
)

async def smoke_test():
    COLLECTION = "ADRSmokeTest"
    print("--- 0. Setup ---")
    try:
        await weaviate_delete_collection(COLLECTION)
    except:
        pass
    
    await weaviate_create_collection(COLLECTION, 1024)
    print(f"Created collection: {COLLECTION}")

    print("--- 1. Seed DB ---")
    for i in range(1, 11):
        text = f"Chunk {i} generic medical text."
        # Use add_data to get chunk_index metadata automatically
        await weaviate_add_data(
            collection_name=COLLECTION,
            text=text,
            metadata={"source": "doc1", "chunk_index": i}
        )
    
    # Add ground truth chunk that might rank poorly
    # We'll inject it with a specific chunk_index so Contextual Retrieval windowing works
    target_id = (await weaviate_add_data(
        collection_name=COLLECTION,
        text="The dosage for Drug X is 5mg per day.",
        metadata={"source": "doc1", "chunk_index": 5}
    ))["inserted_ids"][0]
    
    print(f"Seeded DB. Target ID: {target_id}")
    
    print("\n--- 2. Test Contextual Retrieval ---")
    ctx = await get_chunk_context(COLLECTION, target_id, 2, 2)
    print("Context before:", ctx["context_before"])
    print("Target:", ctx["target_chunk"])
    print("Context after:", ctx["context_after"])
    
    # Update with context
    doc_context = "Treatment protocol for Pediatric Hypertension."
    new_text = f"[Context: {doc_context}]: {ctx['target_chunk']}"
    await update_chunk_content(COLLECTION, target_id, new_text)
    print("Updated chunk with context.")
    
    print("\n--- 3. Test Centroid Pulling ---")
    base_query = "What is the pediatric dose for Drug X?"
    
    rank_before = await evaluate_rank(COLLECTION, target_id, base_query)
    print(f"Rank before pull: {rank_before}")
    
    # Run centroid pull
    queries = [
        "What is the pediatric dose for Drug X?",
        "How much Drug X for kids?",
        "Drug X child dosage"
    ]
    
    res = await run_centroid_pull(COLLECTION, target_id, queries, alpha=0.5)
    print(res["message"])
    
    rank_after = await evaluate_rank(COLLECTION, target_id, base_query)
    print(f"Rank after pull: {rank_after}")
    
    assert rank_after <= rank_before or rank_before == -1, "Rank should improve or stay same!"
    print("\n✅ SMOKE TEST PASSED.")

if __name__ == "__main__":
    asyncio.run(smoke_test())
