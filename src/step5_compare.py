import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Read results.csv (if a run was repeated, the latest row is used)
rows = {}
with open("results.csv") as f:
    for r in csv.DictReader(f):
        rows[(r["mode"], int(r["batch_size"]))] = r

batch_sizes = sorted({bs for (_, bs) in rows})

def num(r, key):
    try:
        return float(r[key])
    except (ValueError, TypeError):
        return None

def get(mode, bs, key):
    r = rows.get((mode, bs))
    v = num(r, key) if r else None
    return v if v is not None else 0  # "OOM" or missing

# Table
print(
    f"{'Batch':>6} | {'Mode':>5} | {'Epoch time (s)':>14} | "
    f"{'Peak mem (MB)':>13} | {'Test acc (%)':>12}"
)
print("-" * 64)
for bs in batch_sizes:
    for mode in ("FP32", "AMP"):
        r = rows.get((mode, bs))
        if r:
            print(
                f"{bs:>6} | {mode:>5} | {r['avg_epoch_s']:>14} | "
                f"{r['peak_mem_mb']:>13} | {r['final_acc']:>12}"
            )

# Speed-up, memory saving, accuracy difference
print("\nAMP compared with FP32:")
for bs in batch_sizes:
    t32, t16 = get("FP32", bs, "avg_epoch_s"), get("AMP", bs, "avg_epoch_s")
    m32, m16 = get("FP32", bs, "peak_mem_mb"), get("AMP", bs, "peak_mem_mb")
    a32, a16 = get("FP32", bs, "final_acc"), get("AMP", bs, "final_acc")
    if t32 and t16 and m32 and m16:
        print(
            f" batch {bs:>4}: speed-up {t32/t16:.2f}x, "
            f"memory saved {100 * (1 - m16 / m32):.0f}%, "
            f"accuracy difference {a16 - a32:+.2f} points"
        )

# Largest batch size that fits
print()
for mode in ("FP32", "AMP"):
    ok = [bs for bs in batch_sizes if get(mode, bs, "avg_epoch_s") > 0]
    print(f"Largest batch size that fits ({mode}):", max(ok) if ok else "none")

# Charts
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
w = 0.38
for ax, key, title in (
    (axes[0], "avg_epoch_s", "Time per epoch (s)"),
    (axes[1], "peak_mem_mb", "Peak GPU memory (MB)")
):
    for k, mode in enumerate(("FP32", "AMP")):
        vals = [get(mode, bs, key) for bs in batch_sizes]
        ax.bar([i + k * w for i in range(len(batch_sizes))], vals, w, label=mode)
    ax.set_xticks([i + w / 2 for i in range(len(batch_sizes))])
    ax.set_xticklabels(batch_sizes)
    ax.set_xlabel("Batch size")
    ax.set_title(title)
    ax.legend()

plt.tight_layout()
plt.savefig("comparison.png", dpi=150)
print("\nSaved chart: comparison.png")