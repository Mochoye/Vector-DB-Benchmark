import chromadb
from chromadb.config import Settings
import numpy as np
import os

INDEX_PATH = "data/chroma_index"

def build(embeddings: np.ndarray, ids: list[str]):
    
    client = chromadb.PersistentClient(
        path=INDEX_PATH,
        settings=Settings(anonymized_telemetry=False, allow_reset=True)
    )
    
    # Use Chroma's native reset instead of fighting Windows file locks
    client.reset()

    # Re-create your fresh collection
    col = client.get_or_create_collection(
        name="reviews",
        metadata={"hnsw:space": "cosine"}
    )

    # Insert in batches of 5000
    BATCH_SIZE = 5000
    for start in range(0, len(embeddings), BATCH_SIZE):
        col.add(
            embeddings=embeddings[start : start + BATCH_SIZE].tolist(),
            ids=ids[start : start + BATCH_SIZE]
        )

    return col

def load():
    # Keep settings consistent across build and load
    client = chromadb.PersistentClient(
        path=INDEX_PATH,
        settings=Settings(anonymized_telemetry=False, allow_reset=True)
    )
    return client.get_collection("reviews")

def query(col, vector: np.ndarray, topk: int = 10):
    results = col.query(query_embeddings=[vector.tolist()], n_results=topk)
    ids = results["ids"][0]
    scores = results["distances"][0]
    return ids, scores

def disk_size_mb() -> float:
    total = 0
    if os.path.exists(INDEX_PATH):
        for dirpath, _, files in os.walk(INDEX_PATH):
            for f in files:
                total += os.path.getsize(os.path.join(dirpath, f))
    return total / 1024 / 1024