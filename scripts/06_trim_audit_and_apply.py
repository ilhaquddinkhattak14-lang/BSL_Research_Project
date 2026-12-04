"""Stage 06: temporal boundary trimming (PSL steps 11-15).

Audit: retained-frame percentage for each margin in trimming.audit_margins.
Apply: keep [first_hand - margin, last_hand + margin] clipped to the clip, margin = trimming.margin_frames (30, PSL).
Samples with no detected hand anywhere are kept UNTRIMMED and flagged (there is no hand anchor).
The raw extraction is untouched; trimmed sequences go to keypoints/clean_extraction_trimmed_30 with
source_frame_index / source_timestamp_ms mapping. A review list of the most-trimmed clips is written for the
visual validation step (stage 13 renders them).
"""
import numpy as np
from tqdm import tqdm

from common import (atomic_savez, atomic_write_csv, atomic_write_json, load_config, load_npz, log, npz_is_valid,
                    path, read_csv)

cfg = load_config()
margin = cfg["trimming"]["margin_frames"]
grid = cfg["trimming"]["audit_margins"]
qc = {r["sample_id"]: r for r in read_csv(path(cfg, "paths", "reports") / "05_extraction_qc.csv")}
index = [r for r in read_csv(path(cfg, "paths", "annotations") / "sample_index.csv") if qc[r["sample_id"]]["status"] == "PASS"]
src = path(cfg, "paths", "keypoints_raw")
dst = path(cfg, "paths", "keypoints_trimmed")
dst.mkdir(parents=True, exist_ok=True)

audit, rows = {m: [] for m in grid}, []
for r in tqdm(index, desc="trim"):
    sid = r["sample_id"]
    d = load_npz(src / f"{sid}.npz")
    t = d["detection_mask"].shape[0]
    either = d["detection_mask"][:, 2].astype(bool) | d["detection_mask"][:, 3].astype(bool)
    if either.any():
        first, last = int(np.argmax(either)), int(t - 1 - np.argmax(either[::-1]))
        for m in grid:
            a, b = max(0, first - m), min(t - 1, last + m)
            audit[m].append(100.0 * (b - a + 1) / t)
        start, end, anchored = max(0, first - margin), min(t - 1, last + margin), 1
    else:
        first = last = -1
        start, end, anchored = 0, t - 1, 0
    out = dst / f"{sid}.npz"
    if not npz_is_valid(out):
        sl = slice(start, end + 1)
        arr = {k: d[k][sl] for k in ("pose_xyz", "pose_visibility", "face_xyz", "left_hand_xyz", "right_hand_xyz",
                                    "detection_mask")}
        arr["source_frame_index"] = d["frame_index"][sl]
        arr["source_timestamp_ms"] = d["timestamp_ms"][sl]
        arr["frame_index"] = np.arange(end - start + 1, dtype=np.int32)
        arr["timestamp_ms"] = d["timestamp_ms"][sl] - d["timestamp_ms"][start]
        arr["source_size"] = d["source_size"]
        arr["fps"] = d["fps"]
        arr["trim"] = np.asarray([start, end, t, margin, anchored], np.int32)
        atomic_savez(out, **arr)
    rows.append({"sample_id": sid, "original_len": t, "first_hand": first, "last_hand": last, "trim_start": start,
                 "trim_end": end, "trimmed_len": end - start + 1, "retained_pct": round(100 * (end - start + 1) / t, 2),
                 "hand_anchor": anchored, "removed_leading": start, "removed_trailing": t - 1 - end})

atomic_write_csv(path(cfg, "paths", "reports") / "06_trim_results.csv", rows)
review = sorted([x for x in rows if x["hand_anchor"]], key=lambda x: x["retained_pct"])[:24]
atomic_write_csv(path(cfg, "paths", "reports") / "06_trim_visual_review_candidates.csv", review)
summary = {
    "margin_applied": margin,
    "sequences_trimmed": len(rows),
    "sequences_actually_shortened": sum(x["trimmed_len"] < x["original_len"] for x in rows),
    "no_hand_untrimmed": sum(1 - x["hand_anchor"] for x in rows),
    "margin_audit_median_retained_pct": {str(m): round(float(np.median(v)), 2) for m, v in audit.items() if v},
    "margin_audit_mean_retained_pct": {str(m): round(float(np.mean(v)), 2) for m, v in audit.items() if v},
    "median_original_len": float(np.median([x["original_len"] for x in rows])),
    "median_trimmed_len": float(np.median([x["trimmed_len"] for x in rows])),
    "mean_trimmed_len": round(float(np.mean([x["trimmed_len"] for x in rows])), 2),
    "median_retained_pct": float(np.median([x["retained_pct"] for x in rows])),
    "mean_retained_pct": round(float(np.mean([x["retained_pct"] for x in rows])), 2),
    "min_retained_pct": float(min(x["retained_pct"] for x in rows)),
}
atomic_write_json(path(cfg, "paths", "reports") / "06_trim_summary.json", summary)
log(cfg, "06", f"trimmed {len(rows)}; shortened {summary['sequences_actually_shortened']}; "
               f"median retained {summary['median_retained_pct']}%")
