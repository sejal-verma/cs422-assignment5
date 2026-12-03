import glob
import matplotlib
matplotlib.use("Agg")  # no display needed in WSL
import matplotlib.pyplot as plt
import pandas as pd

df = pd.concat(pd.read_csv(f) for f in glob.glob("results/allgather_*.csv"))
# Average repeated measurements for identical configurations
df = df.groupby(
    ["algorithm", "world_size", "bytes_per_rank"],
    as_index=False
)["seconds"].mean()

# Plot 1: time vs message size, fixed number of ranks
p_fixed = df["world_size"].max()
plt.figure()
for name, g in df[df["world_size"] == p_fixed].groupby("algorithm"):
    g = g.sort_values("bytes_per_rank")
    plt.plot(g["bytes_per_rank"], g["seconds"], marker="o", label=name)
plt.xscale("log", base=2); plt.yscale("log")
plt.xlabel("Message size per rank (bytes)"); plt.ylabel("Completion time (s)")
plt.title(f"AllGather: time vs message size ({p_fixed} ranks)")
plt.legend(); plt.grid(True, which="both", alpha=0.3)
plt.savefig("plots/allgather_vs_size.png", dpi=200, bbox_inches="tight")

# Plot 2: time vs number of ranks, fixed message size (1MB)
size_fixed = 2**20
plt.figure()
for name, g in df[df["bytes_per_rank"] == size_fixed].groupby("algorithm"):
    g = g.sort_values("world_size")
    plt.plot(g["world_size"], g["seconds"], marker="o", label=name)
plt.xticks(sorted(df["world_size"].unique()))
plt.xlabel("Number of ranks"); plt.ylabel("Completion time (s)")
plt.title("AllGather: time vs ranks (1MB per rank)")
plt.legend(); plt.grid(True, alpha=0.3)
plt.savefig("plots/allgather_vs_ranks.png", dpi=200, bbox_inches="tight")