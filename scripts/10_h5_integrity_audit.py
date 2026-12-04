"""Stage 10: final H5 integrity audit (PSL step 26).

Reopens the master H5 and independently verifies every group: required datasets, shapes, finiteness, mask
consistency (missing => zeros, present => non-zero), attribute presence and agreement with the index table,
label vocabulary agreement, total frame count, and byte-for-byte equality with the normalized NPZ source.
"""
import h5py
import numpy as np
from tqdm import tqdm

from common import atomic_write_csv, atomic_write_json, load_config, load_npz, log, path

cfg = load_config()
h5p = path(cfg, "paths", "preprocessed") / cfg["h5"]["file_name"]
nm = path(cfg, "paths", "keypoints_normalized")
shapes = {"pose": (33, 3), "face": (478, 3), "left_hand": (21, 3), "right_hand": (21, 3), "pose_visibility": (33,),
          "detection_mask": (4,)}
src_name = {"pose": "pose_xyz", "face": "face_xyz", "left_hand": "left_hand_xyz", "right_hand": "right_hand_xyz"}
attrs_req = ["gloss", "label_id", "signer", "dominant_hand", "sequence_length", "video_width", "video_height",
             "shoulder_scale_px", "trim_start", "trim_end", "original_length"]
rows = []
with h5py.File(h5p, "r") as f:
    index = f["index"][()]
    labels = {int(x["label_id"]): x["gloss"].decode() if isinstance(x["gloss"], bytes) else x["gloss"] for x in f["labels"][()]}
    total = 0
    for rec in tqdm(index, desc="integrity"):
        sid = rec["sample_id"].decode() if isinstance(rec["sample_id"], bytes) else rec["sample_id"]
        errs = []
        if sid not in f["samples"]:
            rows.append({"sample_id": sid, "status": "FAIL", "errors": "missing_group"})
            continue
        g = f["samples"][sid]
        t = int(g.attrs.get("sequence_length", -1))
        total += t
        for k, s in shapes.items():
            if k not in g or g[k].shape != (t, *s):
                errs.append(f"shape_{k}")
        for k in ("frame_index", "timestamp_ms", "source_frame_index", "source_timestamp_ms", "normalization_reference_direct_mask"):
            if k not in g or g[k].shape != (t,):
                errs.append(f"shape_{k}")
        for a in attrs_req:
            if a not in g.attrs:
                errs.append(f"attr_{a}")
        if not errs:
            m = g["detection_mask"][()].astype(bool)
            src = load_npz(nm / f"{sid}.npz")
            for j, k in enumerate(["pose", "face", "left_hand", "right_hand"]):
                v = g[k][()]
                if not np.isfinite(v).all():
                    errs.append(f"nonfinite_{k}")
                nz = np.abs(v).reshape(t, -1).sum(1) > 0
                if (nz & ~m[:, j]).any():
                    errs.append(f"missing_nonzero_{k}")
                if (~nz & m[:, j]).any():
                    errs.append(f"present_allzero_{k}")
                if not np.array_equal(v, src[src_name[k]]):
                    errs.append(f"differs_from_source_{k}")
            if int(g.attrs["label_id"]) != int(rec["label_id"]) or labels.get(int(rec["label_id"])) != g.attrs["gloss"]:
                errs.append("label_mismatch")
            if int(rec["sequence_length"]) != t:
                errs.append("index_length_mismatch")
        rows.append({"sample_id": sid, "status": "FAIL" if errs else "PASS", "errors": ";".join(errs)})
    n_groups = len(f["samples"])
    ok = (n_groups == len(index) and all(r["status"] == "PASS" for r in rows) and total == int(f.attrs["total_frames"]))
    summary = {"file": str(h5p), "size_mb": round(h5p.stat().st_size / 2**20, 2), "groups": n_groups,
               "index_records": len(index), "samples_pass": sum(r["status"] == "PASS" for r in rows),
               "samples_fail": sum(r["status"] == "FAIL" for r in rows), "total_frames": total,
               "total_frames_attr": int(f.attrs["total_frames"]), "labels": len(labels),
               "overall_status": "PASS" if ok else "FAIL"}
atomic_write_csv(path(cfg, "paths", "reports") / "10_h5_integrity.csv", rows)
atomic_write_json(path(cfg, "paths", "reports") / "10_h5_integrity_summary.json", summary)
log(cfg, "10", f"H5 integrity: {summary['overall_status']} ({summary['samples_pass']}/{summary['index_records']})")
