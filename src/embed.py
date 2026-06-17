import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

MODEL_NAME  = "all-MiniLM-L6-v2"
BATCH_SIZE  = 256   # larger batch = faster on GPU
DATA_URL    = "hf://datasets/McAuley-Lab/Amazon-Reviews-2023/raw/review_categories/All_Beauty.jsonl"
SUBSETS     = {"50k": 50_000, "200k": 200_000, "500k": 500_000}

def load_and_clean() -> pd.DataFrame:
    print("Loading dataset...")
    df = pd.read_json(DATA_URL, lines=True)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)  # drop 107 empty
    df["text_combined"] = df["title"].str.strip() + " " + df["text"].str.strip()
    df["doc_id"] = df.index.astype(str)
    df = df[["doc_id", "asin", "rating", "verified_purchase",
             "helpful_vote", "timestamp", "text_combined"]]
    print(f"Clean rows: {len(df):,}")
    return df

def generate_embeddings(texts: list[str]) -> np.ndarray:
    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,   
        device="cuda"                
    )
    return embeddings.astype(np.float32)

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    df = load_and_clean()
    df.to_parquet("data/metadata_full.parquet", index=False)
    print("Saved metadata_full.parquet")

    for name, n in SUBSETS.items():
        out_emb  = f"data/embeddings_{name}.npy"
        out_meta = f"data/metadata_{name}.parquet"

        if os.path.exists(out_emb):
            print(f"[{name}] Already exists, skipping.")
            continue

        print(f"\n[{name}] Embedding {n:,} rows...")
        subset = df.head(n)
        embeddings = generate_embeddings(subset["text_combined"].tolist())
        np.save(out_emb, embeddings)
        subset.to_parquet(out_meta, index=False)
        print(f"[{name}] Saved {out_emb} — shape: {embeddings.shape}")