"""Stage 00 (validation): prove the BSL pipeline reproduces the PSL methodology exactly.

Runs the BSL implementation of extraction (stage 04), trimming (stage 06 rule) and normalization (stage 07)
on PSL inputs and compares the results with the original PSL outputs, read-only.
Output: reports/00_psl_equivalence.json
"""
import importlib.util
import random
import tempfile
from pathlib import Path

import numpy as np

from common import COMPONENTS, atomic_write_json, load_config, log, normalize_component, path, shoulder_reference

PSL = Path(r"D:\Ventoy\final year project\New folder")
PRE = PSL / "preprocessing"
RAW, TRM, NRM = (PRE / d / "keypoints" for d in ("clean_extraction_raw", "clean_extraction_trimmed_30",
                                                  "clean_extraction_normalized_shoulder"))
cfg = load_config()
res = {"psl_root": str(PSL)}

# 1. extraction: one PSL video, all 8 arrays must be bit-identical
spec = importlib.util.spec_from_file_location("ext", Path(__file__).with_name("04_extract_keypoints.py"))
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)
vid = PSL / "Psl dataset" / "Abdomen" / "abdomen_1619611024_21354.mp4"
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "PSL_0001.npz"
    ext.extract_one((cfg, "PSL_0001", str(vid), str(out)))
    with np.load(out) as a, np.load(RAW / "PSL_0001.npz") as b:
        res["extraction"] = {k: bool(np.array_equal(a[k], b[k])) for k in b.files}

# 2+3. trimming and normalization on 25 random PSL samples
ids = sorted(p.stem for p in NRM.glob("*.npz"))
random.Random(1).shuffle(ids)
ids = ids[:25]
trim_ok = norm_ok = 0
maxdiff = 0.0
for sid in ids:
    r, t, n = np.load(RAW / f"{sid}.npz"), np.load(TRM / f"{sid}.npz"), np.load(NRM / f"{sid}.npz")
    m = r["detection_mask"]
    e = m[:, 2].astype(bool) | m[:, 3].astype(bool)
    T = len(m)
    if e.any():
        f, l = np.flatnonzero(e)[[0, -1]]
        s, en = max(0, f - 30), min(T - 1, l + 30)
    else:
        s, en = 0, T - 1
    trim_ok += (s == int(t["source_start_frame"]) and en == int(t["source_end_frame"])
                and all(np.array_equal(r[k][s:en + 1], t[k]) for k, _ in COMPONENTS))
    W, H = int(n["frame_width"]), int(n["frame_height"])
    v, cx, cy, sc, _ = shoulder_reference(t["pose_xyz"], t["pose_visibility"], t["detection_mask"][:, 0].astype(bool), W, H)
    ok = bool(np.array_equal(v, n["normalization_reference_direct_mask"].astype(bool)))
    for j, (k, _) in enumerate(COMPONENTS):
        a = normalize_component(t[k], t["detection_mask"][:, j].astype(bool), cx, cy, W, H, sc)
        ok &= bool(np.array_equal(a, n[k + "_normalized"]))
        maxdiff = max(maxdiff, float(np.abs(a - n[k + "_normalized"]).max()))
    norm_ok += ok
res["trimming"] = {"samples": len(ids), "identical": int(trim_ok)}
res["normalization"] = {"samples": len(ids), "identical_landmarks_and_reference_mask": int(norm_ok), "max_abs_diff": maxdiff}
res["overall"] = "IDENTICAL" if all(res["extraction"].values()) and trim_ok == norm_ok == len(ids) else "DIFFERENT"
atomic_write_json(path(cfg, "paths", "reports") / "00_psl_equivalence.json", res)
log(cfg, "00", f"PSL equivalence: {res['overall']} (extraction {sum(res['extraction'].values())}/{len(res['extraction'])} arrays, "
               f"trim {trim_ok}/{len(ids)}, normalization {norm_ok}/{len(ids)})")
