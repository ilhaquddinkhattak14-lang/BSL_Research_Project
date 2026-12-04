"""Stage 08: normalization QC (PSL step 24).

Compares each normalized NPZ with its trimmed source: shapes, NaN/Inf, detection-mask equality, frame and
timestamp mapping, missing-component zeros, present-component non-zero, shoulder midpoint error on directly
referenced frames, normalized median shoulder width (should be 1), and coordinate ranges (abs max, per-sample
P99, count of |v| > 10).
"""
import numpy as np
from tqdm import tqdm

from common import COMPONENTS, atomic_write_csv, atomic_write_json, load_config, load_npz, log, path, read_csv

cfg = load_config()
nc = cfg["normalization"]
LS, RS = nc["left_shoulder"], nc["right_shoulder"]
tr = path(cfg, "paths", "keypoints_trimmed")
nm = path(cfg, "paths", "keypoints_normalized")
res = [r for r in read_csv(path(cfg, "paths", "reports") / "07_normalization_results.csv") if r["status"] == "NORMALIZED"]

rows = []
absmax = {k: 0.0 for k, _ in COMPONENTS}
p99 = {k: [] for k, _ in COMPONENTS}
gt10 = {k: 0 for k, _ in COMPONENTS}
max_mid_err, widths = 0.0, []
for r in tqdm(res, desc="norm QC"):
    sid = r["sample_id"]
    a, b = load_npz(tr / f"{sid}.npz"), load_npz(nm / f"{sid}.npz")
    t = a["detection_mask"].shape[0]
    errs = []
    for k, c in COMPONENTS:
        if b[k].shape != (t, c, 3):
            errs.append(f"shape_{k}")
        if not np.isfinite(b[k]).all():
            errs.append(f"nonfinite_{k}")
    if not np.array_equal(a["detection_mask"], b["detection_mask"]):
        errs.append("mask_mismatch")
    for k in ("source_frame_index", "frame_index"):
        if not np.array_equal(a[k], b[k]):
            errs.append(f"{k}_mismatch")
    for k in ("source_timestamp_ms", "timestamp_ms"):
        if not np.array_equal(a[k], b[k]):
            errs.append(f"{k}_mismatch")
    for j, (k, _) in enumerate(COMPONENTS):
        present = b["detection_mask"][:, j].astype(bool)
        nz = np.abs(b[k]).reshape(t, -1).sum(1) > 0
        if (nz & ~present).any():
            errs.append(f"missing_nonzero_{k}")
        if (~nz & present).any():
            errs.append(f"present_allzero_{k}")
        if present.any():
            v = np.abs(b[k][present])
            absmax[k] = max(absmax[k], float(v.max()))
            p99[k].append(float(np.percentile(v, 99)))
            gt10[k] += int((v > 10).sum())
    direct = b["normalization_reference_direct_mask"].astype(bool)
    pose = b["pose_xyz"]
    mid = (pose[direct, LS, :2] + pose[direct, RS, :2]) / 2
    err = float(np.abs(mid).max()) if mid.size else 0.0
    max_mid_err = max(max_mid_err, err)
    w = float(np.median(np.linalg.norm(pose[direct, LS, :2] - pose[direct, RS, :2], axis=1)))
    widths.append(w)
    if err > 1e-4:
        errs.append(f"shoulder_midpoint_error {err:.2e}")
    if abs(w - 1) > 1e-4:
        errs.append(f"shoulder_width {w:.6f}")
    rows.append({"sample_id": sid, "status": "FAIL" if errs else "PASS", "errors": ";".join(errs),
                 "midpoint_err": err, "norm_shoulder_width": round(w, 6)})

atomic_write_csv(path(cfg, "paths", "reports") / "08_normalization_qc.csv", rows)
names = {"pose_xyz": "pose", "face_xyz": "face", "left_hand_xyz": "left_hand", "right_hand_xyz": "right_hand"}
summary = {
    "samples": len(rows), "pass": sum(x["status"] == "PASS" for x in rows), "fail": sum(x["status"] == "FAIL" for x in rows),
    "max_shoulder_midpoint_error": max_mid_err, "median_normalized_shoulder_width": float(np.median(widths)),
    "ranges": {names[k]: {"abs_max": round(absmax[k], 6), "median_per_sample_abs_p99": round(float(np.median(p99[k])), 6) if p99[k] else None,
                          "values_gt_10": gt10[k]} for k, _ in COMPONENTS},
}
atomic_write_json(path(cfg, "paths", "reports") / "08_normalization_qc_summary.json", summary)
log(cfg, "08", f"normalization QC pass {summary['pass']}/{summary['samples']}")
