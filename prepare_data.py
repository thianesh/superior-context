import json
from datasets import load_dataset
import os

def prepare_dataset():
    print("Loading NanoNFCorpus...")
    dataset = {
        'corpus': load_dataset("mteb/NanoNFCorpusRetrieval", "corpus")['train'],
        'queries': load_dataset("mteb/NanoNFCorpusRetrieval", "queries")['train'],
        'qrels': load_dataset("mteb/NanoNFCorpusRetrieval", "qrels")['train']
    }
    
    corpus = {}
    for item in dataset['corpus']:
        corpus[item['_id']] = {
            "text": item['text'],
            "title": item.get('title', ""),
            "metadata": {"doc_id": item['_id']}
        }
    
    queries = []
    qrels = {}
    for item in dataset['queries']:
        q_id = item['_id']
        queries.append({
            "id": q_id,
            "text": item['text']
        })
        
    for item in dataset['qrels']:
        q_id = item['query-id']
        doc_id = item['corpus-id']
        score = item['score']
        if score > 0:
            if q_id not in qrels:
                qrels[q_id] = []
            qrels[q_id].append(doc_id)

    os.makedirs("dataset", exist_ok=True)
    
    with open("dataset/corpus.json", "w") as f:
        json.dump(corpus, f, indent=2)
    
    with open("dataset/queries.json", "w") as f:
        json.dump(queries, f, indent=2)
        
    with open("dataset/qrels.json", "w") as f:
        json.dump(qrels, f, indent=2)

    print(f"Dataset saved to /dataset")
    print(f"Corpus: {len(corpus)} | Queries: {len(queries)}")

if __name__ == "__main__":
    prepare_dataset()
