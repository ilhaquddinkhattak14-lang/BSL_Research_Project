"""Shared helpers for the BSL (BdSLW60) pipeline.

Adapted from the PSL project's scripts/common.py: same landmark counts, mask order, atomic writes and
NPZ validity rule, so BSL outputs are structurally identical to the PSL outputs.
"""
from pathlib import Path
import csv
import datetime as dt
import hashlib
import json
import os
import re

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configuration" / "preprocessing_config.yaml"

POSE_COUNT = 33
FACE_COUNT = 478
HAND_COUNT = 21
MASK_ORDER = ["pose", "face", "left_hand", "right_hand"]
COMPONENTS = [("pose_xyz", POSE_COUNT), ("face_xyz", FACE_COUNT),
              ("left_hand_xyz", HAND_COUNT), ("right_hand_xyz", HAND_COUNT)]

# BdSLW60 clip names: U<signer>W<word>F_trial_<n>_<L|R>.mp4  (F = front camera view, L/R = dominant hand)
CLIP_RE = re.compile(r"^U(?P<signer>\d+)W(?P<word>\d+)(?P<view>[A-Z])_trial_(?P<trial>\d+)_(?P<hand>[LR])$", re.I)
# Two non-standard spellings occur in the archive (40 clips):
#   U1W357F_<session>_trial_<n>_L  (dengue: three recording sessions, trial numbers restart per session)
#   U18W358FL_trial_<n>_R          (doctor: stray letter after the view; the trailing _R is the dominant hand)
CLIP_RE_VARIANT = re.compile(r"^U(?P<signer>\d+)W(?P<word>\d+)(?P<view>[A-Z])(?:_(?P<session>\d+)|(?P<extra>[A-Z]))"
                             r"_trial_(?P<trial>\d+)_(?P<hand>[LR])$", re.I)


def parse_clip_name(stem):
    """Parse a clip file stem. Returns a dict of fields (with name_variant='' for the standard pattern,
    'session' or 'extra_letter' for the known variants), or None if the name matches neither pattern."""
    m = CLIP_RE.match(stem)
    variant = ""
    if not m:
        m = CLIP_RE_VARIANT.match(stem)
        if not m:
            return None
        variant = "session" if m["session"] else "extra_letter"
    return {"signer": int(m["signer"]), "word_no": int(m["word"]), "view": m["view"].upper(),
            "session": int(m["session"]) if variant == "session" else "",
            "trial": int(m["trial"]), "dominant_hand": m["hand"].upper(), "name_variant": variant}


def load_config():
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    return cfg


def path(cfg, *keys):
    """Resolve a config path (relative values are relative to the project root)."""
    v = cfg
    for k in keys:
        v = v[k]
    p = Path(v)
    return p if p.is_absolute() else PROJECT_ROOT / p


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(p, text):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


def atomic_write_json(p, obj):
    atomic_write_text(p, json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def atomic_write_csv(p, rows, fields=None):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = []
        for r in rows:
            for k in r:
                if k not in fields:
                    fields.append(k)
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, p)


def atomic_savez(p, **arrays):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, p)


def read_csv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def log(cfg, stage, message):
    """Append a timestamped line to logs/pipeline.log and print it."""
    line = f"{dt.datetime.now().isoformat(timespec='seconds')} [{stage}] {message}"
    print(line, flush=True)
    lp = path(cfg, "paths", "logs") / "pipeline.log"
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def landmarks_to_array(value, count, with_visibility=False):
    """Return (xyz[count,3], visibility[count] or None, detected). A wrong landmark count is treated as missing. [PSL]"""
    lms = value
    if lms and not hasattr(lms[0], "x"):
        lms = lms[0]
    xyz = np.zeros((count, 3), np.float32)
    vis = np.zeros((count,), np.float32) if with_visibility else None
    if not lms or len(lms) != count:
        return xyz, vis, False
    for i, lm in enumerate(lms):
        xyz[i] = (lm.x, lm.y, lm.z)
        if with_visibility:
            vis[i] = float(getattr(lm, "visibility", 0.0) or 0.0)
    return xyz, vis, True


def npz_is_valid(p):
    """Structural check used for safe resume. [PSL]"""
    try:
        with np.load(p, allow_pickle=False) as d:
            t = d["detection_mask"].shape[0]
            return (t > 0
                    and d["pose_xyz"].shape == (t, POSE_COUNT, 3)
                    and d["face_xyz"].shape == (t, FACE_COUNT, 3)
                    and d["left_hand_xyz"].shape == (t, HAND_COUNT, 3)
                    and d["right_hand_xyz"].shape == (t, HAND_COUNT, 3)
                    and d["detection_mask"].shape == (t, 4))
    except Exception:
        return False


def load_npz(p):
    with np.load(p, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


VIS_THRESHOLD = 0.5
EPS = 1e-8


def normalize_component(xyz, present, cx, cy, width, height, scale):
    """[PSL 23] x=(x*W-cx)/s, y=(y*H-cy)/s, z=z*W/s in float64, stored float32; missing rows stay exactly zero."""
    xyz = np.asarray(xyz, np.float32)
    out = np.zeros_like(xyz, dtype=np.float32)
    present = np.asarray(present, bool)
    if not present.any():
        return out
    out[:, :, 0] = ((xyz[:, :, 0].astype(np.float64) * float(width) - cx[:, None]) / scale).astype(np.float32)
    out[:, :, 1] = ((xyz[:, :, 1].astype(np.float64) * float(height) - cy[:, None]) / scale).astype(np.float32)
    out[:, :, 2] = ((xyz[:, :, 2].astype(np.float64) * float(width)) / scale).astype(np.float32)
    out[~present] = 0.0
    return out


def shoulder_reference(pose, vis, pose_present, width, height, ls_i=11, rs_i=12):
    """[PSL 23] Return (direct mask, centre_x_px, centre_y_px, scale_px, raw shoulder width px).

    The centre trajectory is linearly interpolated over non-direct frames (np.interp, nearest at the
    boundaries). Returns None for centre and scale when the sequence has no direct reference."""
    ls, rs = pose[:, ls_i, :].astype(np.float64), pose[:, rs_i, :].astype(np.float64)
    cxr = (ls[:, 0] + rs[:, 0]) / 2.0 * float(width)
    cyr = (ls[:, 1] + rs[:, 1]) / 2.0 * float(height)
    sw = np.sqrt(((ls[:, 0] - rs[:, 0]) * float(width)) ** 2 + ((ls[:, 1] - rs[:, 1]) * float(height)) ** 2)
    valid = (np.asarray(pose_present, bool) & np.isfinite(ls).all(1) & np.isfinite(rs).all(1) & np.isfinite(sw)
             & (vis[:, ls_i] >= VIS_THRESHOLD) & (vis[:, rs_i] >= VIS_THRESHOLD) & (sw > EPS))
    if not valid.any():
        return valid, None, None, None, sw
    scale = float(np.median(sw[valid]))
    i = np.arange(len(sw))
    return valid, np.interp(i, i[valid], cxr[valid]), np.interp(i, i[valid], cyr[valid]), scale, sw


def sample_id_for(rel_path):
    """Stable sample id from the clip path relative to extracted_dataset, e.g. aam/U10W37F_trial_0_L.mp4 -> aam__U10W37F_trial_0_L."""
    rel = Path(rel_path)
    return "__".join(list(rel.parent.parts) + [rel.stem])
