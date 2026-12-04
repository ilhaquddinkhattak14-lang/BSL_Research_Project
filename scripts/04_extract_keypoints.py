"""Stage 04: clean MediaPipe Tasks Holistic keypoint extraction (PSL step 08).

Per video (identical to PSL): native resolution, every decoded frame, BGR->RGB, VIDEO mode with strictly increasing
timestamps round(i*1000/fps), fresh HolisticLandmarker per video, missing component -> zeros + mask 0,
no smoothing / interpolation / trimming / normalization / resampling.

Only difference: several videos are processed in parallel worker processes (each owns its own landmarker), which
does not change per-video results. Resumable (valid NPZ is skipped) and atomic.

Output: keypoints/clean_extraction_raw/<sample_id>.npz, logs/extraction_log.csv
"""
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np

from common import (FACE_COUNT, HAND_COUNT, POSE_COUNT, atomic_savez, atomic_write_csv, atomic_write_json,
                    landmarks_to_array, load_config, log, npz_is_valid, path, read_csv, sha256_file)

_LM_OPTS = None


def _options(cfg):
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    mpc = dict(cfg["mediapipe"])
    model = str(path(cfg, "mediapipe", "model_path"))
    for k in ("model_path", "model_sha256"):
        mpc.pop(k)
    mode = mpc.pop("running_mode")
    return vision.HolisticLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model),
        running_mode=getattr(vision.RunningMode, mode), **mpc)


def extract_one(job):
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    global _LM_OPTS
    cfg, sid, video, out_path = job
    if _LM_OPTS is None:
        _LM_OPTS = _options(cfg)
    row = {"sample_id": sid, "video_path": video}
    if npz_is_valid(out_path):
        row["status"] = "SKIPPED_EXISTING_VALID"
        return row
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        row["status"] = "FAIL_VIDEO_OPEN"
        return row
    fps = cap.get(cv2.CAP_PROP_FPS) or cfg["extraction"]["fps_fallback"]
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    buf = {k: [] for k in ["pose_xyz", "pose_visibility", "face_xyz", "left_hand_xyz", "right_hand_xyz",
                           "detection_mask", "frame_index", "timestamp_ms"]}
    t0 = time.perf_counter()
    try:
        with vision.HolisticLandmarker.create_from_options(_LM_OPTS) as lm:
            idx, prev_ts = 0, -1
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                ts = max(int(round(idx * 1000.0 / fps)), prev_ts + 1)
                prev_ts = ts
                res = lm.detect_for_video(image, ts)
                pose, vis, pose_ok = landmarks_to_array(res.pose_landmarks, POSE_COUNT, with_visibility=True)
                face, _, face_ok = landmarks_to_array(res.face_landmarks, FACE_COUNT)
                left, _, left_ok = landmarks_to_array(res.left_hand_landmarks, HAND_COUNT)
                right, _, right_ok = landmarks_to_array(res.right_hand_landmarks, HAND_COUNT)
                for k, v in [("pose_xyz", pose), ("pose_visibility", vis), ("face_xyz", face),
                             ("left_hand_xyz", left), ("right_hand_xyz", right),
                             ("detection_mask", [pose_ok, face_ok, left_ok, right_ok]),
                             ("frame_index", idx), ("timestamp_ms", ts)]:
                    buf[k].append(v)
                idx += 1
        cap.release()
        if idx == 0:
            raise RuntimeError("No frames decoded")
        arrays = {k: np.asarray(buf[k], np.float32) for k in
                  ("pose_xyz", "pose_visibility", "face_xyz", "left_hand_xyz", "right_hand_xyz")}
        arrays["detection_mask"] = np.asarray(buf["detection_mask"], np.uint8)
        arrays["frame_index"] = np.asarray(buf["frame_index"], np.int32)
        arrays["timestamp_ms"] = np.asarray(buf["timestamp_ms"], np.int64)
        arrays["source_size"] = np.asarray([w, h], np.int32)
        arrays["fps"] = np.asarray(fps, np.float64)
        atomic_savez(out_path, **arrays)
        m = arrays["detection_mask"]
        row.update(status="COMPLETE", frames=idx, width=w, height=h, fps=round(fps, 4),
                   wall_s=round(time.perf_counter() - t0, 2),
                   pose_pct=round(100 * m[:, 0].mean(), 2), face_pct=round(100 * m[:, 1].mean(), 2),
                   left_pct=round(100 * m[:, 2].mean(), 2), right_pct=round(100 * m[:, 3].mean(), 2))
    except Exception as e:  # noqa: BLE001
        cap.release()
        row.update(status="FAIL_EXTRACTION", error=repr(e), traceback=traceback.format_exc())
    return row


if __name__ == "__main__":
    import mediapipe as mp
    cfg = load_config()
    model = path(cfg, "mediapipe", "model_path")
    if sha256_file(model) != cfg["mediapipe"]["model_sha256"]:
        sys.exit("model SHA-256 differs from the PSL model; refusing to run")
    idx_rows = read_csv(path(cfg, "paths", "annotations") / "sample_index.csv")
    ext = path(cfg, "dataset", "extracted_dir")
    kp = path(cfg, "paths", "keypoints_raw")
    kp.mkdir(parents=True, exist_ok=True)
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])
    workers = cfg["extraction"]["workers"]
    if "--workers" in sys.argv:
        workers = int(sys.argv[sys.argv.index("--workers") + 1])
    rows_in = idx_rows[:limit] if limit else idx_rows

    atomic_write_json(path(cfg, "paths", "logs") / "extraction_config.json", {
        "mediapipe": cfg["mediapipe"], "extraction": cfg["extraction"], "mediapipe_version": mp.__version__,
        "opencv_version": cv2.__version__, "numpy_version": np.__version__, "workers": workers,
        "acceleration": "CPU (TFLite XNNPACK). No CUDA GPU on this machine; MediaPipe GPU delegate is unsupported on Windows."})

    todo = [(cfg, r["sample_id"], str(ext / r["rel_path"]), str(kp / f"{r['sample_id']}.npz")) for r in rows_in]
    log(cfg, "04", f"extracting {len(todo)} videos with {workers} workers")
    log_path = path(cfg, "paths", "logs") / "extraction_log.csv"
    prev = {r["sample_id"]: r for r in read_csv(log_path)} if log_path.exists() else {}
    done, t0, n_new = 0, time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(extract_one, j) for j in todo]
        for f in as_completed(futs):
            r = f.result()
            if r["status"] != "SKIPPED_EXISTING_VALID" or r["sample_id"] not in prev:
                prev[r["sample_id"]] = r
            done += 1
            n_new += r["status"] == "COMPLETE"
            if done % 50 == 0 or done == len(todo):
                el = time.time() - t0
                rate = n_new / el if el else 0
                eta = (len(todo) - done) / rate / 3600 if rate else float("nan")
                log(cfg, "04", f"{done}/{len(todo)} new={n_new} {rate:.2f} videos/s ETA {eta:.2f} h")
                atomic_write_csv(log_path, list(prev.values()))
    atomic_write_csv(log_path, list(prev.values()))
    fails = [r for r in prev.values() if str(r["status"]).startswith("FAIL")]
    log(cfg, "04", f"finished: {len(prev)} logged, failures={len(fails)}")
