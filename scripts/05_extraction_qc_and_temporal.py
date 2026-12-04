"""Stage 05: extraction QC + temporal / gap analysis (PSL steps 09 and 10).

Structural QC of every raw NPZ: present, loadable, shapes, NaN/Inf, frame count == decoded frames from the
inventory, timestamps strictly increasing, frame_index == 0..T-1, mask/zero consistency
(missing => all zeros, present => not all zeros).
Statistics: per-component detection rates, hand presence categories, leading/trailing no-hand durations,
and internal either-hand gap length histogram, plus per-hand 1- and 2-frame gaps.

Outputs: reports/05_extraction_qc.csv (per sample), reports/05_extraction_qc_summary.json
"""
from collections import Counter

import numpy as np
from tqdm import tqdm

from common import COMPONENTS, POSE_COUNT, atomic_write_csv, atomic_write_json, load_config, load_npz, log, path, read_csv


def runs(b):
    """Lengths of internal runs of False in a boolean vector (between the first and last True)."""
    idx = np.flatnonzero(b)
    if idx.size == 0:
        return []
    seg = ~b[idx[0]: idx[-1] + 1]
    out, n = [], 0
    for v in seg:
        if v:
            n += 1
        elif n:
            out.append(n)
            n = 0
    return out


cfg = load_config()
index = read_csv(path(cfg, "paths", "annotations") / "sample_index.csv")
kp = path(cfg, "paths", "keypoints_raw")
rows, agg = [], Counter()
either_gaps, left_gaps, right_gaps = Counter(), Counter(), Counter()
lead, trail = [], []
for r in tqdm(index, desc="QC"):
    sid = r["sample_id"]
    p = kp / f"{sid}.npz"
    row = {"sample_id": sid, "status": "PASS", "errors": ""}
    errs = []
    if not p.exists():
        rows.append({**row, "status": "FAIL", "errors": "missing_npz"})
        continue
    try:
        d = load_npz(p)
    except Exception as e:  # noqa: BLE001
        rows.append({**row, "status": "FAIL", "errors": f"unloadable {e!r}"})
        continue
    m = d["detection_mask"].astype(bool)
    t = m.shape[0]
    for k, c in COMPONENTS:
        if d[k].shape != (t, c, 3):
            errs.append(f"shape_{k}")
    if d["pose_visibility"].shape != (t, POSE_COUNT):
        errs.append("shape_pose_visibility")
    for k, _ in COMPONENTS:
        if not np.isfinite(d[k]).all():
            errs.append(f"nonfinite_{k}")
    if t != int(r["frames"]):
        errs.append(f"frame_count {t}!={r['frames']}")
    if not (np.diff(d["timestamp_ms"]) > 0).all():
        errs.append("timestamps_not_increasing")
    if not np.array_equal(d["frame_index"], np.arange(t)):
        errs.append("frame_index")
    for j, (k, _) in enumerate(COMPONENTS):
        nz = np.abs(d[k]).reshape(t, -1).sum(1) > 0
        if (nz & ~m[:, j]).any():
            errs.append(f"missing_nonzero_{k}")
        if (~nz & m[:, j]).any():
            errs.append(f"present_allzero_{k}")
    left, right = m[:, 2], m[:, 3]
    either = left | right
    agg["frames"] += t
    agg["pose"] += m[:, 0].sum()
    agg["face"] += m[:, 1].sum()
    agg["left"] += left.sum()
    agg["right"] += right.sum()
    agg["both"] += (left & right).sum()
    agg["left_only"] += (left & ~right).sum()
    agg["right_only"] += (right & ~left).sum()
    agg["neither"] += (~either).sum()
    if either.any():
        first, last = int(np.argmax(either)), int(t - 1 - np.argmax(either[::-1]))
        lead.append(first)
        trail.append(t - 1 - last)
    else:
        first = last = -1
        agg["samples_no_hand"] += 1
    for g in runs(either):
        either_gaps[g] += 1
    for g in runs(left):
        left_gaps[g] += 1
    for g in runs(right):
        right_gaps[g] += 1
    row.update(frames=t, pose_pct=round(100 * m[:, 0].mean(), 2), face_pct=round(100 * m[:, 1].mean(), 2),
               left_pct=round(100 * left.mean(), 2), right_pct=round(100 * right.mean(), 2),
               either_pct=round(100 * either.mean(), 2), first_hand=first, last_hand=last,
               dominant_hand=r["dominant_hand"])
    if errs:
        row.update(status="FAIL", errors=";".join(errs))
    rows.append(row)

atomic_write_csv(path(cfg, "paths", "reports") / "05_extraction_qc.csv", rows)
F = agg["frames"] or 1
ok = [x for x in rows if x["status"] == "PASS"]


def bucket(c):
    b = Counter()
    for g, n in c.items():
        key = "1" if g == 1 else "2" if g == 2 else "3-5" if g <= 5 else "6-10" if g <= 10 else "11-20" if g <= 20 else ">20"
        b[key] += n
    tot = sum(b.values()) or 1
    return {k: {"count": b[k], "share_pct": round(100 * b[k] / tot, 2)} for k in ["1", "2", "3-5", "6-10", "11-20", ">20"]}


summary = {
    "samples_expected": len(index), "samples_pass": len(ok), "samples_fail": len(rows) - len(ok),
    "fail_reasons": dict(Counter(e for x in rows for e in x["errors"].split(";") if e)),
    "total_frames": int(agg["frames"]),
    "mean_detection_pct_per_sample": {k: round(float(np.mean([x[f"{k}_pct"] for x in ok])), 2)
                                      for k in ("pose", "face", "left", "right", "either")},
    "frame_level_pct": {k: round(100 * agg[k] / F, 4) for k in
                        ("pose", "face", "left", "right", "both", "left_only", "right_only", "neither")},
    "samples_with_no_hand_at_all": int(agg["samples_no_hand"]),
    "leading_no_hand_frames": {"median": float(np.median(lead)) if lead else None, "mean": round(float(np.mean(lead)), 2) if lead else None},
    "trailing_no_hand_frames": {"median": float(np.median(trail)) if trail else None, "mean": round(float(np.mean(trail)), 2) if trail else None},
    "either_hand_internal_gaps": bucket(either_gaps),
    "left_1_frame_gaps": left_gaps[1], "left_2_frame_gaps": left_gaps[2],
    "right_1_frame_gaps": right_gaps[1], "right_2_frame_gaps": right_gaps[2],
    "frames_per_sample": {"min": int(min(x["frames"] for x in ok)), "median": float(np.median([x["frames"] for x in ok])),
                          "mean": round(float(np.mean([x["frames"] for x in ok])), 2), "max": int(max(x["frames"] for x in ok))},
}
atomic_write_json(path(cfg, "paths", "reports") / "05_extraction_qc_summary.json", summary)
log(cfg, "05", f"QC pass {len(ok)}/{len(index)}; frames={agg['frames']}; either-hand mean={summary['mean_detection_pct_per_sample']['either']}%")
