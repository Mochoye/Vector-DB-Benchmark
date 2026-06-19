import chromadb
from chromadb.config import Settings
import numpy as np
import os
import shutil

def _path(scale: str) -> str:
    return f"data/chroma_index_{scale}"

def build(embeddings: np.ndarray, ids: list[str], scale: str):
    path = _path(scale)

    # delete BEFORE creating any client — no lock exists yet
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)

    client = chromadb.PersistentClient(
        path=path,
        settings=Settings(anonymized_telemetry=False, allow_reset=False)
    )
    col = client.get_or_create_collection(
        name="reviews",
        metadata={"hnsw:space": "cosine"}
    )
    BATCH_SIZE = 5000
    for start in range(0, len(embeddings), BATCH_SIZE):
        col.add(
            embeddings=embeddings[start : start + BATCH_SIZE].tolist(),
            ids=ids[start : start + BATCH_SIZE]
        )
    return col

def load(scale: str):
    path = _path(scale)
    client = chromadb.PersistentClient(
        path=path,
        settings=Settings(anonymized_telemetry=False, allow_reset=False)
    )
    return client.get_collection("reviews")

def query(col, vector: np.ndarray, topk: int = 10):
    results = col.query(query_embeddings=[vector.tolist()], n_results=topk)
    return results["ids"][0], results["distances"][0]

def disk_size_mb(scale: str) -> float:
    path = _path(scale)
    total = 0
    if os.path.exists(path):
        for dirpath, _, files in os.walk(path):
            for f in files:
                total += os.path.getsize(os.path.join(dirpath, f))
    return total / 1024 / 1024