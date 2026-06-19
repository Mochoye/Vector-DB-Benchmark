# Vector DB Benchmark

> **FAISS vs ChromaDB vs zvec — 500K real-world vectors, every metric that matters.**

A rigorous, local, in-process benchmark. No cloud. No managed infrastructure. No synthetic data. Three databases, one dataset, and a decision framework you can actually use.

The short answer: one is slow at scale. One gets the answers wrong. One needs 6GB of RAM to index 500K vectors. The benchmark tells you which is which.

All tests ran on a Windows machine with an NVIDIA RTX 3050.

---

## Table of Contents

- [What Is Being Benchmarked](#what-is-being-benchmarked)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Running the Benchmark](#running-the-benchmark)
- [Results](#results)
- [Key Findings](#key-findings)
- [Decision Framework](#decision-framework)
- [Known Limitations](#known-limitations)
- [Hardware](#hardware)

---

## What Is Being Benchmarked

**FAISS** is not a database. It is a similarity search library — no persistence, no metadata, no server, no CRUD. It is included as the reference baseline: exact nearest-neighbour search gives it a hard ceiling on both speed and accuracy. When ChromaDB and zvec diverge from FAISS results, that gap is the real cost of their approximation algorithms.

**ChromaDB** is the RAG community's default in-process vector database. Persistent, metadata-aware, and built on HNSW (Hierarchical Navigable Small World) graphs for approximate nearest-neighbour search. Benchmarked with default HNSW parameters (M=16, ef_construction=100, ef=10) — the settings most production deployments actually run.

**zvec** is Alibaba's open-source in-process vector database, positioning itself as the SQLite of vector search. Persistent, embedded, written in C++ with Python bindings, and battle-tested inside Alibaba's own infrastructure.

---

## Dataset

**Amazon Reviews 2023 — All Beauty** from McAuley Lab at UCSD.

| Property | Value |
|---|---|
| Source | `McAuley-Lab/Amazon-Reviews-2023` via HuggingFace |
| Total rows after cleaning | 701,421 reviews |
| Text format | `title + " " + review text` |
| Embedding model | `all-MiniLM-L6-v2` via `sentence-transformers` |
| Dimensions | 384 |
| Normalisation | L2-normalised (cosine similarity via dot product) |
| Benchmark subsets | 50K, 200K, 500K vectors |

---

## Project Structure

```
vector-db-benchmark/
├── data/
│   ├── embeddings_50k.npy
│   ├── embeddings_200k.npy
│   ├── embeddings_500k.npy
│   ├── metadata_50k.parquet
│   ├── metadata_200k.parquet
│   └── metadata_500k.parquet
├── src/
│   ├── embed.py
│   ├── index_faiss.py
│   ├── index_zvec.py
│   ├── index_chroma.py
│   └── benchmark.py
├── results/
│   ├── panels/
│   │   ├── 01_latency_p50_scaling.png
│   │   ├── 02_latency_percentiles_500k.png
│   │   ├── 03_qps_scaling.png
│   │   ├── 04_build_time_scaling.png
│   │   ├── 05_vecs_per_sec_scaling.png
│   │   ├── 06_cold_load_500k.png
│   │   ├── 07_memory_delta_scaling.png
│   │   ├── 08_disk_footprint_500k.png
│   │   └── 09_recall_scaling.png
│   ├── benchmark_report_large.png
│   ├── benchmark_results_large.csv
│   └── benchmark_results.csv
├── report.py
└── requirements.txt
```

---

## Setup

Python 3.10 or higher required.

**1. Clone the repository**

```bash
git clone https://github.com/Mochoye/vector-db-benchmark-faiss-chromadb-zvec.git
cd vector-db-benchmark-faiss-chromadb-zvec
```

**2. Create and activate a virtual environment**

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python -m venv .venv
source .venv/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Install PyTorch with CUDA support**

```bash
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Verify before running:

```python
import torch
print(torch.cuda.is_available())       # True
print(torch.cuda.get_device_name(0))   # your GPU name
```

If NumPy compatibility issues appear after reinstalling PyTorch:

```bash
pip install "numpy<2.0"
```

---

## Running the Benchmark

### Step 1 — Generate embeddings

```bash
python src/embed.py
```

Runs once. Saves embeddings for all three scales to `data/`. Already-saved scales are skipped on re-run.

| Subset | Estimated Time (RTX 3050) |
|---|---|
| 50K | ~2 minutes |
| 200K | ~8 minutes |
| 500K | ~20 minutes |

### Step 2 — Run the benchmark

```bash
python src/benchmark.py
```

Builds and queries all three databases at all three scales. Saves results to `results/benchmark_results_large.csv`.

| Subset | Estimated Time |
|---|---|
| 50K | ~5 minutes |
| 200K | ~15 minutes |
| 500K | ~50 minutes |

### Step 3 — Generate charts

```bash
python report.py
```

Saves 9 individual panel PNGs to `results/panels/` and the combined 3x3 grid to `results/benchmark_report_large.png`.

---

## Results

### Combined Report

<div align="center">
  <img src="results/benchmark_report_large.png" width="900" alt="Combined Benchmark Report">
</div>

---

### Query Latency — Scaling and Distribution

<p align="center">
  <img src="results/panels/01_latency_p50_scaling.png" width="48%" alt="Query Latency p50 Scaling">
  <img src="results/panels/02_latency_percentiles_500k.png" width="48%" alt="Latency Percentiles at 500K">
</p>

| Scale | FAISS p50 | zvec p50 | ChromaDB p50 |
|---|---|---|---|
| 50K | 5.78ms | 5.98ms | 2.34ms |
| 200K | 21.22ms | 23.32ms | 2.46ms |
| 500K | 43.33ms | 63.77ms | 2.52ms |

FAISS and zvec perform flat exact search — latency grows linearly with dataset size. ChromaDB's HNSW graph navigates in O(log n) time. At 500K vectors, ChromaDB is **17x faster than FAISS** and **25x faster than zvec** per query. Its p99 at 500K is 3.68ms. FAISS p99 is 56.5ms. zvec p99 is 75.3ms.

---

### Throughput (QPS) — Scaling

<div align="center">
  <img src="results/panels/03_qps_scaling.png" width="650" alt="QPS Scaling">
</div>

| Scale | FAISS | zvec | ChromaDB |
|---|---|---|---|
| 50K | 178 | 145 | 343 |
| 200K | 47 | 40 | 376 |
| 500K | 22 | 9 | 275 |

At 500K, zvec serves 9 queries per second. ChromaDB serves 275. For a workload with 50 concurrent users each issuing one query per second, zvec at this scale needs six instances to keep up. ChromaDB handles it alone.

---

### Index Build Time and Throughput

<p align="center">
  <img src="results/panels/04_build_time_scaling.png" width="48%" alt="Build Time Scaling">
  <img src="results/panels/05_vecs_per_sec_scaling.png" width="48%" alt="Vectors Per Second Scaling">
</p>

| Scale | FAISS | zvec | ChromaDB |
|---|---|---|---|
| 50K | 0.54s | 29s | 99s |
| 200K | 1.8s | 247s | 382s |
| 500K | 6.1s | 881s | 1,103s |

FAISS builds a 500K index in 6.1 seconds — a flat index is a contiguous memory array and FAISS copies numbers very fast. ChromaDB takes 18 minutes: every insertion updates the HNSW graph, adding edges and rebalancing node connections. zvec at 881 seconds for a flat exact-search index has no algorithmic justification — the bottleneck is Python binding overhead from constructing 500K Doc objects before batch insertion.

---

### Memory During Build — Scaling

<div align="center">
  <img src="results/panels/07_memory_delta_scaling.png" width="650" alt="Memory Delta Scaling">
</div>

| Scale | FAISS* | zvec | ChromaDB |
|---|---|---|---|
| 50K | 0MB | 616MB | 103MB |
| 200K | 0MB | 2,428MB | 141MB |
| 500K | 0MB | 6,051MB | 211MB |

zvec needs **6GB of Python heap** to index 500K vectors. The raw float32 data is approximately 750MB — the remaining 5.3GB is Python overhead from Doc object construction. On a 4GB cloud instance, zvec cannot reach 200K vectors without an OOM kill.

ChromaDB's 211MB at 500K is lean by comparison — it builds its HNSW graph incrementally without holding all vectors as Python objects at once.

*FAISS operates entirely in C outside Python's memory management. tracemalloc cannot see it. Actual FAISS footprint at 500K is approximately 750MB in native memory.

---

### Disk Footprint and Recall

<p align="center">
  <img src="results/panels/08_disk_footprint_500k.png" width="48%" alt="Disk Footprint at 500K">
  <img src="results/panels/09_recall_scaling.png" width="48%" alt="Recall Scaling">
</p>

| DB | 50K | 200K | 500K | Recall@10 at 500K |
|---|---|---|---|---|
| FAISS | 73MB | 293MB | 732MB | 0.9932 |
| zvec | 78MB | 306MB | 761MB | 0.9818 |
| ChromaDB | 98MB | 364MB | 897MB | 0.8554 |

All three grow linearly on disk. ChromaDB stores approximately 22% more at 500K due to HNSW graph edges and SQLite metadata.

On recall, ChromaDB at 500K with default HNSW settings returns incorrect results for approximately **1 in 7 queries** relative to exact search. This is not a fundamental HNSW limitation — it is the consequence of default parameters (M=16, ef=10). Tuning M to 32 and ef_construction to 200 can push Recall@10 above 95%. Most deployments never touch these defaults.

zvec holds at 98.2% recall at 500K. The best recall of the three at large scale.

---

## Full Results Table

| DB | Scale | Build (s) | Vecs/sec | Mem Peak (MB) | Disk (MB) | p50 (ms) | p95 (ms) | p99 (ms) | QPS | Recall@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| FAISS | 50K | 0.54 | 92,938 | 0* | 73.24 | 5.78 | 7.00 | 7.52 | 178 | 0.9958 |
| zvec | 50K | 29.00 | 1,724 | 616 | 78.15 | 5.98 | 7.14 | 8.02 | 145 | 0.9586 |
| ChromaDB | 50K | 98.73 | 506 | 103 | 98.20 | 2.34 | 3.13 | 4.30 | 343 | 0.9334 |
| FAISS | 200K | 1.82 | 110,008 | 0* | 292.97 | 21.22 | 26.30 | 34.50 | 47 | 0.9932 |
| zvec | 200K | 246.51 | 811 | 2,428 | 305.64 | 23.32 | 28.53 | 35.20 | 40 | 0.9844 |
| ChromaDB | 200K | 381.69 | 524 | 141 | 364.29 | 2.46 | 3.07 | 4.46 | 376 | 0.9048 |
| FAISS | 500K | 6.12 | 81,727 | 0* | 732.42 | 43.33 | 54.92 | 56.51 | 22 | 0.9932 |
| zvec | 500K | 881.38 | 567 | 6,051 | 760.72 | 63.77 | 71.08 | 75.34 | 9 | 0.9818 |
| ChromaDB | 500K | 1,102.83 | 453 | 211 | 897.02 | 2.52 | 3.06 | 3.68 | 275 | 0.8554 |

*FAISS memory is in native C. tracemalloc cannot measure it. Actual footprint ~750MB at 500K.

---

## Key Findings

**ChromaDB's HNSW gives flat query latency regardless of scale.** At 500K it is 17x faster than FAISS and 25x faster than zvec. This advantage is structural and compounds as data grows.

**ChromaDB's default HNSW parameters cost 15% recall at 500K.** One in seven results would not appear in an exact search. Most deployments run these defaults and never check.

**zvec needs 6GB of RAM to index 500K vectors.** The raw vector data is 750MB. The remaining 5.3GB is Python API overhead. On commodity cloud instances this is a production blocker above 200K vectors.

**FAISS builds 500K vectors in 6 seconds.** No other database in this benchmark is within an order of magnitude. But it is a library, not a database, and everything around it is your responsibility.

**zvec delivers 98.2% recall at 500K.** The best recall of the three production candidates at large scale, despite performing approximate search at the boundary.

---

## Decision Framework

**Choose ChromaDB** if your dataset is large and growing, query throughput matters, and the build cost can happen offline. Know what the default recall numbers look like before going to production.

**Choose zvec** if your dataset stays under 100K vectors, exact recall matters, and you have addressed the memory overhead. Its recall is excellent. Its build time above 200K is painful.

**Use FAISS as a component** if you need exact nearest-neighbour results and have the engineering bandwidth to build persistence, metadata, and filtering around it.

**Move to a managed vector database** (Qdrant, Weaviate, Pinecone) if you need million-scale retrieval, live updates, or multi-tenancy. In-process solutions have a ceiling.

---

## Known Limitations

**Sequential queries only.** All benchmark queries ran one at a time. Concurrent behaviour under load was not tested.

**Static indices.** No updates or deletes were benchmarked.

**Default HNSW parameters throughout.** ChromaDB's recall can be improved significantly by tuning. We benchmarked what ships by default.

**tracemalloc cannot see FAISS memory.** FAISS allocates in native C. The 0MB readings are a measurement blind spot, not a true zero.

---

## Hardware

| Component | Spec |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA RTX 3050 (embedding generation only) |
| RAM | 16GB |
| Indexing and querying | CPU only |

---

## License

MIT