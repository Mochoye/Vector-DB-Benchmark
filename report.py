import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("results", exist_ok=True)
os.makedirs("results/panels", exist_ok=True)

df = pd.read_csv("results/benchmark_results_large.csv")

# --- derive missing columns ---
if "qps" not in df.columns:
    df["qps"] = (1000 / df["mean_ms"]).round(0).astype(int)

if "vecs_per_sec" not in df.columns:
    df["vecs_per_sec"] = (df["n"] / df["build_time_s"]).round(0).astype(int)

if "cold_load_s" not in df.columns:
    df["cold_load_s"] = None

# --- fix negative memory delta artifact ---
df["mem_delta_mb"] = df["mem_delta_mb"].clip(lower=0)

sns.set_theme(style="whitegrid")
COLORS  = {"FAISS": "#4C72B0", "zvec": "#DD8452", "ChromaDB": "#55A868"}
MARKERS = {"FAISS": "o", "zvec": "s", "ChromaDB": "^"}
DBS     = ["FAISS", "zvec", "ChromaDB"]

# ── helpers ────────────────────────────────────────────────────────────────

def scaling_curve(ax, metric, ylabel, title, pct_ylim=False):
    for db in DBS:
        sub = df[df["db"] == db].sort_values("n")
        ax.plot(sub["scale"], sub[metric],
                marker=MARKERS[db], label=db,
                color=COLORS[db], linewidth=2, markersize=7)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    ax.set_xlabel("Dataset size")
    ax.set_ylabel(ylabel)
    if pct_ylim:
        ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)

def bar_at_scale(ax, metric, ylabel, title, scale="500k", fmt=".3f", ylim=None):
    sub  = df[df["scale"] == scale].copy()
    bars = ax.bar(sub["db"], sub[metric],
                  color=[COLORS[d] for d in sub["db"]], width=0.5)
    ax.bar_label(bars, fmt=f"%{fmt}", padding=4, fontsize=9)
    ax.set_title(f"{title}\n(@ {scale})", fontsize=10, fontweight="bold", pad=8)
    ax.set_ylabel(ylabel)
    if ylim:
        ax.set_ylim(*ylim)

def placeholder(ax, title, message="Re-run benchmark.py\nto populate this metric"):
    ax.text(0.5, 0.5, message,
            ha="center", va="center", transform=ax.transAxes,
            fontsize=10, color="gray", style="italic")
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    ax.axis("off")

def save_panel(fig, name):
    fig.savefig(f"results/panels/{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved results/panels/{name}.png")

# ── individual panels ──────────────────────────────────────────────────────

panels = []  # list of (title, draw_fn) for reference

# 1. p50 latency scaling
fig, ax = plt.subplots(figsize=(6, 4))
scaling_curve(ax, "p50_ms", "Latency (ms)", "Query Latency p50 — Scaling")
plt.tight_layout()
save_panel(fig, "01_latency_p50_scaling")

# 2. p50/p95/p99 grouped bar at 500k
fig, ax = plt.subplots(figsize=(6, 4))
sub500 = df[df["scale"] == "500k"]
x, w = range(len(DBS)), 0.25
for i, (pct, alpha, label) in enumerate([("p50_ms", 0.95, "p50"),
                                          ("p95_ms", 0.65, "p95"),
                                          ("p99_ms", 0.35, "p99")]):
    vals = [sub500[sub500["db"] == db][pct].values[0] for db in DBS]
    ax.bar([xi + (i - 1) * w for xi in x], vals, w,
           color=[COLORS[db] for db in DBS], alpha=alpha, label=label)
ax.set_xticks(list(x)); ax.set_xticklabels(DBS)
ax.set_title("Query Latency p50 / p95 / p99\n(@ 500k)", fontsize=10, fontweight="bold", pad=8)
ax.set_ylabel("Latency (ms)")
ax.legend(fontsize=8)
plt.tight_layout()
save_panel(fig, "02_latency_percentiles_500k")

# 3. QPS scaling
fig, ax = plt.subplots(figsize=(6, 4))
scaling_curve(ax, "qps", "Queries per second", "Throughput (QPS) — Scaling")
plt.tight_layout()
save_panel(fig, "03_qps_scaling")

# 4. Build time scaling
fig, ax = plt.subplots(figsize=(6, 4))
scaling_curve(ax, "build_time_s", "Seconds", "Index Build Time — Scaling")
plt.tight_layout()
save_panel(fig, "04_build_time_scaling")

# 5. Vectors/sec scaling
fig, ax = plt.subplots(figsize=(6, 4))
scaling_curve(ax, "vecs_per_sec", "Vectors / sec", "Index Build Throughput — Scaling")
plt.tight_layout()
save_panel(fig, "05_vecs_per_sec_scaling")

# 6. Cold load bar
fig, ax = plt.subplots(figsize=(6, 4))
if df["cold_load_s"].isnull().all():
    placeholder(ax, "Cold Load Time (disk → memory)\n(@ 500k)")
else:
    bar_at_scale(ax, "cold_load_s", "Seconds", "Cold Load Time (disk → memory)", fmt=".4f")
plt.tight_layout()
save_panel(fig, "06_cold_load_500k")

# 7. Memory delta scaling
fig, ax = plt.subplots(figsize=(6, 4))
scaling_curve(ax, "mem_delta_mb", "MB", "Memory Delta — Scaling")
plt.tight_layout()
save_panel(fig, "07_memory_delta_scaling")

# 8. Disk footprint bar
fig, ax = plt.subplots(figsize=(6, 4))
bar_at_scale(ax, "disk_mb", "MB", "Disk Footprint", fmt=".2f")
plt.tight_layout()
save_panel(fig, "08_disk_footprint_500k")

# 9. Recall@10 scaling
fig, ax = plt.subplots(figsize=(6, 4))
scaling_curve(ax, "recall@10", "Recall@10",
              "Recall@10 vs Brute Force — Scaling", pct_ylim=True)
plt.tight_layout()
save_panel(fig, "09_recall_scaling")

# ── combined 3x3 grid ──────────────────────────────────────────────────────

print("\nGenerating combined report...")
fig, axes = plt.subplots(3, 3, figsize=(18, 13))
fig.suptitle(
    "Vector DB Benchmark — Amazon Beauty Reviews 2023\n"
    "(all-MiniLM-L6-v2, 384-dim, 500 queries @ top-10)",
    fontsize=13, fontweight="bold"
)

scaling_curve(axes[0, 0], "p50_ms", "Latency (ms)", "Query Latency p50 — Scaling")

ax = axes[0, 1]
sub500 = df[df["scale"] == "500k"]
x, w = range(len(DBS)), 0.25
for i, (pct, alpha, label) in enumerate([("p50_ms", 0.95, "p50"),
                                          ("p95_ms", 0.65, "p95"),
                                          ("p99_ms", 0.35, "p99")]):
    vals = [sub500[sub500["db"] == db][pct].values[0] for db in DBS]
    ax.bar([xi + (i - 1) * w for xi in x], vals, w,
           color=[COLORS[db] for db in DBS], alpha=alpha, label=label)
ax.set_xticks(list(x)); ax.set_xticklabels(DBS)
ax.set_title("Query Latency p50 / p95 / p99\n(@ 500k)", fontsize=10, fontweight="bold", pad=8)
ax.set_ylabel("Latency (ms)")
ax.legend(fontsize=8)

scaling_curve(axes[0, 2], "qps", "Queries per second", "Throughput (QPS) — Scaling")
scaling_curve(axes[1, 0], "build_time_s", "Seconds", "Index Build Time — Scaling")
scaling_curve(axes[1, 1], "vecs_per_sec", "Vectors / sec", "Index Build Throughput — Scaling")

if df["cold_load_s"].isnull().all():
    placeholder(axes[1, 2], "Cold Load Time (disk → memory)\n(@ 500k)")
else:
    bar_at_scale(axes[1, 2], "cold_load_s", "Seconds",
                 "Cold Load Time (disk → memory)", fmt=".4f")

scaling_curve(axes[2, 0], "mem_delta_mb", "MB", "Memory Delta — Scaling")
bar_at_scale(axes[2, 1], "disk_mb", "MB", "Disk Footprint", fmt=".2f")
scaling_curve(axes[2, 2], "recall@10", "Recall@10",
              "Recall@10 vs Brute Force — Scaling", pct_ylim=True)

plt.tight_layout(rect=[0, 0, 1, 0.97])  # leave room for suptitle
out = "results/benchmark_report_large.png"
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved {out}")
plt.show()