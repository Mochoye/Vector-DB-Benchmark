import gc
import time, os, sys
import numpy as np
import pandas as pd
import psutil, faiss
from tqdm import tqdm
import tracemalloc


sys.path.insert(0, os.path.dirname(__file__))
import index_faiss, index_zvec, index_chroma

SUBSETS   = {"50k": 50_000, "200k": 200_000, "500k": 500_000}
N_QUERY   = 500
TOPK      = 10

def rss_mb():
    return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024

def ground_truth(embeddings: np.ndarray, query_vecs: np.ndarray) -> np.ndarray:
    dim = embeddings.shape[1]
    idx = faiss.IndexFlatIP(dim)
    idx.add(embeddings)
    _, indices = idx.search(query_vecs, TOPK)
    return indices

def recall(pred: list, gt: list) -> float:
    return len(set(pred) & set(gt)) / len(gt)

def bench_one(name, build_fn, query_fn, load_fn, disk_fn,
              embeddings, query_vecs, gt_indices):
    n = len(embeddings)

    # --- Build + memory via tracemalloc ---
    tracemalloc.start()
    t0  = time.perf_counter()
    idx = build_fn(embeddings)
    build_time = time.perf_counter() - t0
    _, mem_peak = tracemalloc.get_traced_memory()  # peak bytes during build
    tracemalloc.stop()
    mem_peak_mb = round(mem_peak / 1024 / 1024, 1)

    # --- Cold load ---
    del idx
    t0  = time.perf_counter()
    idx = load_fn()
    cold_load_s = round(time.perf_counter() - t0, 4)

    # --- Query latencies ---
    lats, recs = [], []
    for i, vec in enumerate(tqdm(query_vecs, desc=f"{name:8s}")):
        t0 = time.perf_counter()
        pred_ids, _ = query_fn(idx, vec, TOPK)
        lats.append((time.perf_counter() - t0) * 1000)
        gt_str = [str(x) for x in gt_indices[i].tolist()]
        recs.append(recall([str(p) for p in pred_ids], gt_str))
    
    
    lats    = np.array(lats)
    mean_ms = lats.mean()

    return {
        "db":           name,
        "build_time_s": round(build_time, 4),
        "vecs_per_sec": round(n / build_time),
        "cold_load_s":  cold_load_s,
        "mem_peak_mb":  mem_peak_mb,      # renamed from mem_delta_mb
        "disk_mb":      round(disk_fn(), 2),
        "p50_ms":       round(np.percentile(lats, 50), 4),
        "p95_ms":       round(np.percentile(lats, 95), 4),
        "p99_ms":       round(np.percentile(lats, 99), 4),
        "mean_ms":      round(mean_ms, 4),
        "qps":          round(1000 / mean_ms),
        "recall@10":    round(np.mean(recs), 4),
    }


def run_all():
    
    os.makedirs("results", exist_ok=True)
    all_rows = []

    for scale, n in SUBSETS.items():
        emb_path = f"data/embeddings_{scale}.npy"
        if not os.path.exists(emb_path):
            print(f"[{scale}] Embeddings not found, skipping.")
            continue

        print(f"\n{'='*50}")
        print(f"  SCALE: {scale} ({n:,} vectors)")
        print(f"{'='*50}")

        embeddings = np.load(emb_path)
        doc_ids    = [str(i) for i in range(len(embeddings))]

        rng        = np.random.default_rng(42)
        q_idx      = rng.choice(len(embeddings), size=N_QUERY, replace=False)
        query_vecs = embeddings[q_idx]

        print("Computing ground truth...")
        gt = ground_truth(embeddings, query_vecs)

        # FAISS
        row = bench_one(
            name="FAISS",
            build_fn=lambda e: index_faiss.build(e),
            query_fn=lambda idx, v, k: index_faiss.query(idx, v, k),
            load_fn=index_faiss.load,
            disk_fn=index_faiss.disk_size_mb,
            embeddings=embeddings, query_vecs=query_vecs, gt_indices=gt
        )
        row["scale"] = scale; row["n"] = n
        all_rows.append(row)
        print(f"  FAISS  p50={row['p50_ms']}ms  recall={row['recall@10']}")

        # zvec
        row = bench_one(
            name="zvec",
            build_fn=lambda e: index_zvec.build(e, doc_ids),
            query_fn=lambda idx, v, k: index_zvec.query(idx, v, k),
            load_fn=index_zvec.load,
            disk_fn=index_zvec.disk_size_mb,
            embeddings=embeddings, query_vecs=query_vecs, gt_indices=gt
        )
        row["scale"] = scale; row["n"] = n
        all_rows.append(row)
        print(f"  zvec   p50={row['p50_ms']}ms  recall={row['recall@10']}")

        # ChromaDB
        row = bench_one(
            name="ChromaDB",
            build_fn=lambda e: index_chroma.build(e, doc_ids, scale=scale),
            query_fn=lambda idx, v, k: index_chroma.query(idx, v, k),
            load_fn=lambda: index_chroma.load(scale=scale),
            disk_fn=lambda: index_chroma.disk_size_mb(scale=scale),
            embeddings=embeddings, query_vecs=query_vecs, gt_indices=gt
        )
        row["scale"] = scale; row["n"] = n
        all_rows.append(row)
        print(f"  Chroma p50={row['p50_ms']}ms  recall={row['recall@10']}")

    results = pd.DataFrame(all_rows)[
        ["db", "scale", "n", "build_time_s", "vecs_per_sec", "cold_load_s",
         "mem_peak_mb", "disk_mb", "p50_ms", "p95_ms", "p99_ms",
         "mean_ms", "qps", "recall@10"]
    ]
    results.to_csv("results/benchmark_results_large.csv", index=False)
    print("\n=== FINAL RESULTS ===")
    print(results.to_string(index=False))

    

if __name__ == "__main__":
    run_all()