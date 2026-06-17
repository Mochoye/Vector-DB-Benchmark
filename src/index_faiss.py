import faiss
import numpy as np
import os

INDEX_PATH = "data/faiss.index"

def build(embeddings: np.ndarray) -> faiss.Index:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  
    index.add(embeddings)
    faiss.write_index(index, INDEX_PATH)
    return index

def load() -> faiss.Index:
    return faiss.read_index(INDEX_PATH)

def query(index: faiss.Index, vector: np.ndarray, topk: int = 10):
    scores, indices = index.search(vector.reshape(1, -1), topk)
    return indices[0].tolist(), scores[0].tolist()

def disk_size_mb() -> float:
    return os.path.getsize(INDEX_PATH) / 1024 / 1024