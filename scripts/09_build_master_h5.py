"""Stage 09: build preprocessed_dataset/bsl_preprocessed_master.h5 (PSL step 25).

Only samples that PASSED normalization QC are packaged. One group per sample (variable length, no padding,
no resampling) with the PSL dataset names, plus attributes. Root datasets: index table and label vocabulary.
The file is written to a .tmp name and renamed when complete; an existing master is never overwritten unless
--force is given (the master is immutable by design).
"""
import json
import os
import sys

import h5py
import numpy as np
from tqdm import tqdm

from common import load_config, load_npz, log, path, read_csv

cfg = load_config()
out_dir = path(cfg, "paths", "preprocessed")
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / cfg["h5"]["file_name"]
if out.exists() and "--force" not in sys.argv:
    log(cfg, "09", f"{out.name} exists (immutable master); skipping. Use --force to rebuild.")
    sys.exit(0)

qc = {r["sample_id"]: r for r in read_csv(path(cfg, "paths", "reports") / "08_normalization_qc.csv")}
idx = [r for r in read_csv(path(cfg, "paths", "annotations") / "sample_index.csv")
       if qc.get(r["sample_id"], {}).get("status") == "PASS"]
labels = read_csv(path(cfg, "paths", "annotations") / "label_map.csv")
nm = path(cfg, "paths", "keypoints_normalized")
comp = dict(compression=cfg["h5"]["compression"], compression_opts=cfg["h5"]["compression_level"], shuffle=True)
names = [("pose_xyz", "pose"), ("pose_visibility", "pose_visibility"), ("face_xyz", "face"),
         ("left_hand_xyz", "left_hand"), ("right_hand_xyz", "right_hand"), ("detection_mask", "detection_mask"),
         ("frame_index", "frame_index"), ("timestamp_ms", "timestamp_ms"), ("source_frame_index", "source_frame_index"),
         ("source_timestamp_ms", "source_timestamp_ms"),
         ("normalization_reference_direct_mask", "normalization_reference_direct_mask")]

tmp = out.with_name(out.name + ".tmp")
total = 0
with h5py.File(tmp, "w") as f:
    f.attrs["dataset"] = "BdSLW60 (Bangla Sign Language) video clips v2, 30 FPS"
    f.attrs["license"] = cfg["dataset"]["license"]
    f.attrs["methodology"] = "PSL preprocessing methodology (psl.docx): MediaPipe Tasks Holistic VIDEO, native resolution, 30-frame hand-boundary trim, no interpolation, shoulder-centred / median-shoulder-width normalization"
    f.attrs["mask_order"] = "pose,face,left_hand,right_hand"
    f.attrs["config_json"] = json.dumps(cfg)
    g_samples = f.create_group("samples")
    index_rows = []
    for r in tqdm(idx, desc="H5"):
        sid = r["sample_id"]
        d = load_npz(nm / f"{sid}.npz")
        g = g_samples.create_group(sid)
        for src, dst in names:
            g.create_dataset(dst, data=d[src], **comp)
        t = int(d["detection_mask"].shape[0])
        start, end, orig_len, margin, anchored = (int(x) for x in d["trim"])
        g.attrs.update({"gloss": r["gloss"], "label_id": int(r["label_id"]), "word_no": int(r["word_no"] or -1),
                        "signer": int(r["signer"] or -1), "trial": int(r["trial"] or -1),
                        "session": int(r.get("session") or -1), "dominant_hand": r["dominant_hand"], "source_rel_path": r["rel_path"], "source_sha256": r["sha256"],
                        "sequence_length": t, "video_width": int(d["source_size"][0]), "video_height": int(d["source_size"][1]),
                        "fps": float(d["fps"]), "shoulder_scale_px": float(d["shoulder_scale_px"]),
                        "trim_start": start, "trim_end": end, "original_length": orig_len, "trim_margin": margin,
                        "trim_hand_anchor": anchored})
        total += t
        index_rows.append((sid, r["gloss"], int(r["label_id"]), int(r["signer"] or -1), t))
    dt = np.dtype([("sample_id", h5py.string_dtype()), ("gloss", h5py.string_dtype()), ("label_id", "i4"),
                   ("signer", "i4"), ("sequence_length", "i4")])
    f.create_dataset("index", data=np.array(index_rows, dtype=dt))
    ldt = np.dtype([("label_id", "i4"), ("gloss", h5py.string_dtype()), ("word_no", "i4")])
    f.create_dataset("labels", data=np.array([(int(x["label_id"]), x["gloss"], int(x["word_no"] or -1)) for x in labels], dtype=ldt))
    f.attrs["n_samples"] = len(index_rows)
    f.attrs["total_frames"] = total
os.replace(tmp, out)
log(cfg, "09", f"wrote {out} samples={len(idx)} frames={total} size={out.stat().st_size/2**20:.2f} MB")
