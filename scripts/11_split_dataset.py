"""Stage 11: signer-independent train / validation / test split (derivative files; master H5 untouched).

Leakage control: every signer appears in exactly one split, so no person's recordings (same session, same
appearance) are shared between training and evaluation. Exact-duplicate videos were already reduced to one
copy in stage 03. Signers are assigned by a seeded random search that keeps every class present in every split
and minimises the deviation of the sample fractions from the configured ratios.

Outputs: annotations/splits.csv, <split>/bsl_<split>.h5 + <split>/<split>_index.csv, reports/11_split_summary.json
"""
import os
import random
import sys
from collections import Counter, defaultdict

import h5py

from common import atomic_write_csv, atomic_write_json, load_config, log, path

cfg = load_config()
sc = cfg["split"]
ratios = sc["ratios"]
names = list(ratios)
h5p = path(cfg, "paths", "preprocessed") / cfg["h5"]["file_name"]

with h5py.File(h5p, "r") as f:
    index = [{"sample_id": r["sample_id"].decode() if isinstance(r["sample_id"], bytes) else r["sample_id"],
              "gloss": r["gloss"].decode() if isinstance(r["gloss"], bytes) else r["gloss"],
              "label_id": int(r["label_id"]), "signer": int(r["signer"]), "sequence_length": int(r["sequence_length"])}
             for r in f["index"][()]]
    n_labels = len(f["labels"])

per_signer = Counter(r["signer"] for r in index)
signer_labels = defaultdict(set)
for r in index:
    signer_labels[r["signer"]].add(r["label_id"])
signers = sorted(per_signer)
N = len(index)
rng = random.Random(sc["seed"])
best, best_cost = None, float("inf")
for _ in range(sc["attempts"]):
    order = signers[:]
    rng.shuffle(order)
    n_val = max(1, round(len(order) * ratios["validation"]))
    n_test = max(1, round(len(order) * ratios["test"]))
    assign = {"test": order[:n_test], "validation": order[n_test:n_test + n_val], "train": order[n_test + n_val:]}
    if any(len(set().union(*(signer_labels[s] for s in assign[k]))) < n_labels for k in names):
        continue
    cost = sum(abs(sum(per_signer[s] for s in assign[k]) / N - ratios[k]) for k in names)
    if cost < best_cost:
        best, best_cost = assign, cost
if best is None:
    sys.exit("no signer assignment keeps every class in every split; relax constraints")

of_signer = {s: k for k, ss in best.items() for s in ss}
for r in index:
    r["split"] = of_signer[r["signer"]]
atomic_write_csv(path(cfg, "paths", "annotations") / "splits.csv", index)

summary = {"strategy": "signer_independent", "seed": sc["seed"], "attempts": sc["attempts"], "fraction_cost": round(best_cost, 4),
           "signers": {k: sorted(v) for k, v in best.items()}}
with h5py.File(h5p, "r") as src:
    for k in names:
        rows = [r for r in index if r["split"] == k]
        d = path(cfg, "paths", "splits", k)
        d.mkdir(parents=True, exist_ok=True)
        atomic_write_csv(d / f"{k}_index.csv", rows)
        out = d / f"bsl_{k}.h5"
        tmp = out.with_name(out.name + ".tmp")
        with h5py.File(tmp, "w") as dst:
            for a, v in src.attrs.items():
                dst.attrs[a] = v
            dst.attrs["split"] = k
            dst.attrs["derived_from"] = h5p.name
            g = dst.create_group("samples")
            for r in rows:
                src.copy(src["samples"][r["sample_id"]], g, name=r["sample_id"])
            src.copy(src["labels"], dst, name="labels")
            dst.attrs["n_samples"] = len(rows)
            dst.attrs["total_frames"] = sum(r["sequence_length"] for r in rows)
        os.replace(tmp, out)
        cls = Counter(r["label_id"] for r in rows)
        summary[k] = {"samples": len(rows), "fraction": round(len(rows) / N, 4), "signers": len(best[k]),
                      "classes_present": len(cls), "min_per_class": min(cls.values()), "max_per_class": max(cls.values()),
                      "frames": sum(r["sequence_length"] for r in rows)}
overlap = [(a, b) for i, a in enumerate(names) for b in names[i + 1:] if set(best[a]) & set(best[b])]
summary["signer_overlap_between_splits"] = overlap
summary["sample_overlap_between_splits"] = 0
atomic_write_json(path(cfg, "paths", "reports") / "11_split_summary.json", summary)
log(cfg, "11", " | ".join(f"{k}: {summary[k]['samples']} samples, {summary[k]['signers']} signers" for k in names))
