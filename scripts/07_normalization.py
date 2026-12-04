"""Stage 07: normalization reference audit + shoulder normalization (PSL steps 22-23).

Reference audit: per frame, shoulder width |P11-P12| and torso height |mid(P11,P12) - mid(P23,P24)| in pixels.
Applied transform (PSL):
  x_px = x * W, y_px = y * H                    (pixel-aware: true clip width/height)
  centre: subtract the shoulder midpoint (x, y) of the frame from every PRESENT component
  scale : divide x, y, z by ONE median shoulder width (px) over directly-referenced frames of the sequence
  z     : z * W / scale  (scaled, not centred)
  missing components stay exactly zero.

Details psl.docx does not state were copied from the original PSL script
(preprocessing/scripts/23_apply_shoulder_normalization.py), and verified bit-identical on PSL samples:
  * a frame is "directly referenced" when pose is detected, both shoulders are finite, both shoulder
    visibilities are >= 0.5 and the shoulder width is > 1e-8;
  * for other frames only the shoulder-CENTRE reference trajectory is linearly interpolated in time
    (np.interp; nearest valid value at the boundaries). No landmark data is ever interpolated;
  * MediaPipe z is on the x scale, so z is multiplied by W before dividing by the scale;
  * arithmetic in float64, stored as float32.
A sequence with no directly-referenced frame cannot be normalized and is excluded and logged.
"""
import numpy as np
from tqdm import tqdm

from common import (COMPONENTS, VIS_THRESHOLD, atomic_savez, atomic_write_csv, atomic_write_json, load_config,
                    load_npz, log, normalize_component, npz_is_valid, path, read_csv, shoulder_reference)

cfg = load_config()
nc = cfg["normalization"]
LS, RS, LH, RH = nc["left_shoulder"], nc["right_shoulder"], nc["left_hip"], nc["right_hip"]
src = path(cfg, "paths", "keypoints_trimmed")
dst = path(cfg, "paths", "keypoints_normalized")
dst.mkdir(parents=True, exist_ok=True)
trim = read_csv(path(cfg, "paths", "reports") / "06_trim_results.csv")

ref_rows, norm_rows = [], []
for r in tqdm(trim, desc="normalize"):
    sid = r["sample_id"]
    d = load_npz(src / f"{sid}.npz")
    W, H = (int(v) for v in d["source_size"])
    t = d["detection_mask"].shape[0]
    pose_ok = d["detection_mask"][:, 0].astype(bool)
    vis = d["pose_visibility"]
    sh_ok, cx, cy, scale, sw = shoulder_reference(d["pose_xyz"], vis, pose_ok, W, H, LS, RS)
    px = d["pose_xyz"][..., :2].astype(np.float64) * np.array([W, H], np.float64)
    hip_ok = pose_ok & (vis[:, LH] >= VIS_THRESHOLD) & (vis[:, RH] >= VIS_THRESHOLD)
    smid = (px[:, LS] + px[:, RS]) / 2
    hmid = (px[:, LH] + px[:, RH]) / 2
    th = np.linalg.norm(smid - hmid, axis=1)

    def cv(v):
        return float(np.std(v) / np.mean(v)) if v.size > 1 and np.mean(v) > 0 else np.nan

    ref_rows.append({"sample_id": sid, "frames": t,
                     "shoulder_coverage_pct": round(100 * sh_ok.mean(), 3), "torso_coverage_pct": round(100 * hip_ok.mean(), 3),
                     "shoulder_scale_cv": round(cv(sw[sh_ok]), 5) if sh_ok.any() else "",
                     "torso_scale_cv": round(cv(th[hip_ok]), 5) if hip_ok.any() else ""})
    out = dst / f"{sid}.npz"
    if scale is None:
        norm_rows.append({"sample_id": sid, "status": "EXCLUDED_NO_SHOULDER_REFERENCE"})
        continue
    if not npz_is_valid(out):
        arr = {}
        for j, (k, _) in enumerate(COMPONENTS):
            arr[k] = normalize_component(d[k], d["detection_mask"][:, j].astype(bool), cx, cy, W, H, scale)
            if not np.isfinite(arr[k]).all():
                raise RuntimeError(f"{sid}: NaN/Inf created by normalization in {k}")
        for k in ("pose_visibility", "detection_mask", "frame_index", "timestamp_ms", "source_frame_index",
                  "source_timestamp_ms", "source_size", "fps", "trim"):
            arr[k] = d[k]
        arr["normalization_reference_direct_mask"] = sh_ok.astype(np.uint8)
        arr["shoulder_scale_px"] = np.asarray(scale, np.float64)
        atomic_savez(out, **arr)
    norm_rows.append({"sample_id": sid, "status": "NORMALIZED", "shoulder_scale_px": round(scale, 3),
                      "direct_reference_pct": round(100 * sh_ok.mean(), 3), "width": W, "height": H,
                      "aspect_ratio": round(W / H, 4)})

rep = path(cfg, "paths", "reports")
atomic_write_csv(rep / "07_normalization_reference_audit.csv", ref_rows)
atomic_write_csv(rep / "07_normalization_results.csv", norm_rows)
sc = np.array([x["shoulder_coverage_pct"] for x in ref_rows])
tc = np.array([x["torso_coverage_pct"] for x in ref_rows])
ok = [x for x in norm_rows if x["status"] == "NORMALIZED"]
tot_frames = sum(x["frames"] for x in ref_rows)
summary = {
    "visibility_threshold": VIS_THRESHOLD,
    "reference_audit": {
        "valid_frame_coverage_pct": {"shoulder": round(sum(x["shoulder_coverage_pct"] * x["frames"] for x in ref_rows) / tot_frames, 2),
                                     "torso": round(sum(x["torso_coverage_pct"] * x["frames"] for x in ref_rows) / tot_frames, 2)},
        "median_per_sample_coverage_pct": {"shoulder": float(np.median(sc)), "torso": float(np.median(tc))},
        "p05_per_sample_coverage_pct": {"shoulder": float(np.percentile(sc, 5)), "torso": float(np.percentile(tc, 5))},
        "samples_ge95_coverage": {"shoulder": int((sc >= 95).sum()), "torso": int((tc >= 95).sum())},
        "samples_lt90_coverage": {"shoulder": int((sc < 90).sum()), "torso": int((tc < 90).sum())},
        "median_scale_cv": {"shoulder": float(np.nanmedian([x["shoulder_scale_cv"] for x in ref_rows if x["shoulder_scale_cv"] != ""])),
                            "torso": float(np.nanmedian([x["torso_scale_cv"] for x in ref_rows if x["torso_scale_cv"] != ""] or [np.nan]))},
    },
    "samples_normalized": len(ok), "samples_excluded": len(norm_rows) - len(ok),
    "direct_reference_coverage_pct": {"median": float(np.median([x["direct_reference_pct"] for x in ok])),
                                      "mean": round(float(np.mean([x["direct_reference_pct"] for x in ok])), 2),
                                      "min": float(min(x["direct_reference_pct"] for x in ok))},
    "shoulder_width_px": {"median": round(float(np.median([x["shoulder_scale_px"] for x in ok])), 2),
                          "min": float(min(x["shoulder_scale_px"] for x in ok)), "max": float(max(x["shoulder_scale_px"] for x in ok))},
    "aspect_ratios": sorted({x["aspect_ratio"] for x in ok}),
}
atomic_write_json(rep / "07_normalization_summary.json", summary)
log(cfg, "07", f"normalized {len(ok)}/{len(norm_rows)}; shoulder cov {summary['reference_audit']['valid_frame_coverage_pct']}")
