"""Stage 12: dataset statistics and charts (class balance, signers, lengths, detection rates)."""
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import atomic_write_json, load_config, log, path, read_csv

cfg = load_config()
viz = path(cfg, "paths", "visualizations")
viz.mkdir(parents=True, exist_ok=True)
rep = path(cfg, "paths", "reports")
splits = read_csv(path(cfg, "paths", "annotations") / "splits.csv")
qc = {r["sample_id"]: r for r in read_csv(rep / "05_extraction_qc.csv")}
trim = {r["sample_id"]: r for r in read_csv(rep / "06_trim_results.csv")}
index = {r["sample_id"]: r for r in read_csv(path(cfg, "paths", "annotations") / "sample_index.csv")}

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
COL = {"train": "#2a6fdb", "validation": "#e3a21a", "test": "#2bb673"}

# class distribution stacked by split
glosses = sorted({r["gloss"] for r in splits}, key=lambda g: int(next(x for x in splits if x["gloss"] == g)["label_id"]))
fig, ax = plt.subplots(figsize=(14, 4.2))
bottom = np.zeros(len(glosses))
for k in ("train", "validation", "test"):
    c = Counter(r["gloss"] for r in splits if r["split"] == k)
    v = np.array([c[g] for g in glosses])
    ax.bar(glosses, v, bottom=bottom, color=COL[k], label=k, width=0.8)
    bottom += v
ax.set_ylabel("samples")
ax.set_title("Samples per class (BdSLW60), stacked by split")
ax.tick_params(axis="x", rotation=90, labelsize=7)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(viz / "class_distribution.png")
plt.close(fig)

# per signer
sig = Counter(int(r["signer"]) for r in splits)
sig_split = {int(r["signer"]): r["split"] for r in splits}
fig, ax = plt.subplots(figsize=(8, 3.4))
ks = sorted(sig)
ax.bar([f"U{s}" for s in ks], [sig[s] for s in ks], color=[COL[sig_split[s]] for s in ks])
ax.set_ylabel("samples")
ax.set_title("Samples per signer (colour = split)")
for k in COL:
    ax.bar([], [], color=COL[k], label=k)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(viz / "signer_distribution.png")
plt.close(fig)

# sequence lengths before/after trim
orig = np.array([int(t["original_len"]) for t in trim.values()])
trl = np.array([int(t["trimmed_len"]) for t in trim.values()])
fig, ax = plt.subplots(figsize=(7, 3.4))
bins = np.arange(0, max(orig.max(), 1) + 6, 5)
ax.hist(orig, bins=bins, alpha=0.6, label="raw extraction", color="#888888")
ax.hist(trl, bins=bins, alpha=0.7, label="after 30-frame trim", color="#2a6fdb")
ax.set_xlabel("frames per sample")
ax.set_ylabel("samples")
ax.set_title("Sequence length distribution")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(viz / "sequence_lengths.png")
plt.close(fig)

# detection rates
ok = [q for q in qc.values() if q["status"] == "PASS"]
fig, ax = plt.subplots(figsize=(7, 3.4))
data = [[float(q[f"{k}_pct"]) for q in ok] for k in ("pose", "face", "left", "right", "either")]
ax.boxplot(data, tick_labels=["pose", "face", "left hand", "right hand", "either hand"], showfliers=False)
ax.set_ylabel("% frames detected per sample")
ax.set_title("MediaPipe Holistic detection rate per sample")
fig.tight_layout()
fig.savefig(viz / "detection_rates.png")
plt.close(fig)

# dominant hand vs detected hand
dh = {"L": [], "R": []}
for q in ok:
    h = index[q["sample_id"]]["dominant_hand"]
    if h in dh:
        dh[h].append((float(q["left_pct"]), float(q["right_pct"])))
stats = {
    "samples": len(splits), "classes": len(glosses), "signers": len(sig),
    "per_split": dict(Counter(r["split"] for r in splits)),
    "samples_per_class": {"min": int(min(bottom)), "max": int(max(bottom)), "mean": round(float(np.mean(bottom)), 2),
                          "std": round(float(np.std(bottom)), 2)},
    "samples_per_signer": {f"U{s}": sig[s] for s in ks},
    "dominant_hand_counts": dict(Counter(index[s]["dominant_hand"] for s in index)),
    "mean_detected_pct_by_dominant_hand": {h: {"left_hand": round(float(np.mean([a for a, _ in v])), 2),
                                               "right_hand": round(float(np.mean([b for _, b in v])), 2)} for h, v in dh.items() if v},
    "frames_raw_total": int(orig.sum()), "frames_trimmed_total": int(trl.sum()),
}
atomic_write_json(rep / "12_dataset_statistics.json", stats)
log(cfg, "12", f"statistics written; {stats['samples']} samples, {stats['classes']} classes, {stats['signers']} signers")
