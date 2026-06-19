import numpy as np
import os
import shutil
import zvec

INDEX_PATH = "data/zvec_index"

def build(embeddings: np.ndarray, ids: list[str]):
    if os.path.exists(INDEX_PATH):
        shutil.rmtree(INDEX_PATH)

    dim = embeddings.shape[1]
    schema = zvec.CollectionSchema(
        name="reviews",
        vectors=zvec.VectorSchema("embedding", zvec.DataType.VECTOR_FP32, dim),
    )
    col = zvec.create_and_open(path=INDEX_PATH, schema=schema)
    docs = [
        zvec.Doc(id=ids[i], vectors={"embedding": embeddings[i].tolist()})
        for i in range(len(embeddings))
    ]
    BATCH_SIZE = 1024
    for start in range(0, len(embeddings), BATCH_SIZE):
        batch_docs = [
            zvec.Doc(id=ids[i], vectors={"embedding": embeddings[i].tolist()})
            for i in range(start, min(start + BATCH_SIZE, len(embeddings)))
        ]
        col.insert(batch_docs)
        del batch_docs

    
    return col

def load():
    return zvec.open(path=INDEX_PATH)

def query(col, vector: np.ndarray, topk: int = 10):
    results = col.query(
        zvec.VectorQuery("embedding", vector=vector.tolist()),
        topk=topk
    )
    ids = [r.id for r in results]
    scores = [r.score for r in results]
    return ids, scores

def disk_size_mb() -> float:
    total = 0
    for dirpath, _, files in os.walk(INDEX_PATH):
        for f in files:
            total += os.path.getsize(os.path.join(dirpath, f))
    return total / 1024 / 1024