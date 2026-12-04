"""Stage 13: before/after visual quality check and trim review sheets.

For a seeded sample of clips:
  * extracted_frames/<sample_id>/frame_XXXX.jpg  : original frames (unaltered) at 5 time points
  * visualizations/before_after_<sample_id>.png   : original frame | raw landmarks overlay | normalized skeleton,
                                                    plus detection timeline with the trim window
Trim review: visualizations/trim_review/<sample_id>.jpg shows the last removed and first kept frames at both
boundaries for the most-trimmed clips, so a human can confirm no sign motion was cut.
Nothing is enhanced or altered: overlays are drawn on copies of decoded frames.
"""
import random

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import load_config, load_npz, log, path, read_csv

HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
        (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (0, 11), (0, 12),
        (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22)]
C_POSE, C_FACE, C_L, C_R = (255, 255, 255), (180, 180, 180), (60, 140, 255), (60, 200, 90)   # BGR

cfg = load_config()
ext = path(cfg, "dataset", "extracted_dir")
raw_dir, trim_dir, norm_dir = (path(cfg, "paths", k) for k in ("keypoints_raw", "keypoints_trimmed", "keypoints_normalized"))
viz = path(cfg, "paths", "visualizations")
frames_dir = path(cfg, "paths", "frames")
idx = {r["sample_id"]: r for r in read_csv(path(cfg, "paths", "annotations") / "splits.csv")}
meta = {r["sample_id"]: r for r in read_csv(path(cfg, "paths", "annotations") / "sample_index.csv")}


def read_frames(rel):
    cap = cv2.VideoCapture(str(ext / rel))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    cap.release()
    return out


def overlay(frame, d, i):
    img = frame.copy()
    h, w = img.shape[:2]
    m = d["detection_mask"][i]

    def pts(a):
        return (a[:, :2] * [w, h]).astype(int)
    r = max(1, int(round(min(w, h) / 300)))
    if m[1]:
        for x, y in pts(d["face_xyz"][i]):
            cv2.circle(img, (x, y), max(1, r // 2), C_FACE, -1)
    if m[0]:
        p = pts(d["pose_xyz"][i])
        for a, b in POSE:
            cv2.line(img, tuple(p[a]), tuple(p[b]), C_POSE, r)
    for j, key, col in ((2, "left_hand_xyz", C_L), (3, "right_hand_xyz", C_R)):
        if m[j]:
            p = pts(d[key][i])
            for a, b in HAND:
                cv2.line(img, tuple(p[a]), tuple(p[b]), col, r)
            for x, y in p:
                cv2.circle(img, (x, y), r + 1, col, -1)
    return img


def plot_norm(ax, n, i):
    m = n["detection_mask"][i]
    if m[1]:
        f = n["face_xyz"][i]
        ax.scatter(f[:, 0], -f[:, 1], s=0.3, c="#999999")
    if m[0]:
        p = n["pose_xyz"][i]
        for a, b in POSE:
            ax.plot([p[a, 0], p[b, 0]], [-p[a, 1], -p[b, 1]], c="#333333", lw=1)
    for j, k, c in ((2, "left_hand_xyz", "#ff8c3c"), (3, "right_hand_xyz", "#5ac83c")):
        if m[j]:
            p = n[k][i]
            for a, b in HAND:
                ax.plot([p[a, 0], p[b, 0]], [-p[a, 1], -p[b, 1]], c=c, lw=1)
    ax.axhline(0, c="#dddddd", lw=0.5)
    ax.axvline(0, c="#dddddd", lw=0.5)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-4, 1.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


rng = random.Random(cfg["visualization"]["seed"])
ids = sorted(idx)
by_split = {k: [s for s in ids if idx[s]["split"] == k] for k in ("train", "validation", "test")}
chosen = []
for k, n in (("train", 2), ("validation", 2), ("test", 2)):
    chosen += rng.sample(by_split[k], min(n, len(by_split[k])))

for sid in chosen:
    m = meta[sid]
    frames = read_frames(m["rel_path"])
    raw, nrm = load_npz(raw_dir / f"{sid}.npz"), load_npz(norm_dir / f"{sid}.npz")
    s, e = int(nrm["trim"][0]), int(nrm["trim"][1])
    src_idx = nrm["source_frame_index"]
    picks = np.linspace(0, len(src_idx) - 1, 3).round().astype(int)
    fd = frames_dir / sid
    fd.mkdir(parents=True, exist_ok=True)
    for fi in np.linspace(0, len(frames) - 1, 5).round().astype(int):
        cv2.imwrite(str(fd / f"frame_{fi:04d}.jpg"), frames[fi])
    fig = plt.figure(figsize=(12, 9.5))
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1.1, 0.45])
    for c, pi in enumerate(picks):
        fi = int(src_idx[pi])
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(cv2.cvtColor(frames[fi], cv2.COLOR_BGR2RGB))
        ax.set_title(f"original frame {fi}", fontsize=8)
        ax.axis("off")
        ax = fig.add_subplot(gs[1, c])
        ax.imshow(cv2.cvtColor(overlay(frames[fi], raw, fi), cv2.COLOR_BGR2RGB))
        ax.set_title(f"MediaPipe landmarks (mask {raw['detection_mask'][fi].tolist()})", fontsize=8)
        ax.axis("off")
        ax = fig.add_subplot(gs[2, c])
        plot_norm(ax, nrm, pi)
        ax.set_title("normalized (shoulder-centred, width = 1)", fontsize=8)
    ax = fig.add_subplot(gs[3, :])
    dm = raw["detection_mask"]
    for j, (lab, col) in enumerate(zip(["pose", "face", "left", "right"], ["#555", "#999", "#ff8c3c", "#5ac83c"])):
        ax.fill_between(np.arange(len(dm)), j, j + 0.8 * dm[:, j], step="mid", color=col)
    ax.axvspan(s - 0.5, e + 0.5, color="#2a6fdb", alpha=0.12, label="kept after 30-frame trim")
    ax.set_yticks([0.4, 1.4, 2.4, 3.4], ["pose", "face", "left", "right"])
    ax.set_xlabel("source frame")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle(f"{sid}   gloss='{m['gloss']}'  signer U{m['signer']}  dominant hand {m['dominant_hand']}  "
                 f"{m['width']}x{m['height']} @ {m['fps']} fps   split={idx[sid]['split']}", fontsize=10)
    fig.tight_layout()
    fig.savefig(viz / f"before_after_{sid}.png", dpi=110)
    plt.close(fig)

# trim review sheets
cand = read_csv(path(cfg, "paths", "reports") / "06_trim_visual_review_candidates.csv")
tr = viz / "trim_review"
tr.mkdir(parents=True, exist_ok=True)
for c in cand[:12]:
    sid = c["sample_id"]
    if int(c["removed_leading"]) == 0 and int(c["removed_trailing"]) == 0:
        continue
    frames = read_frames(meta[sid]["rel_path"])
    raw = load_npz(raw_dir / f"{sid}.npz")
    s, e, t = int(c["trim_start"]), int(c["trim_end"]), int(c["original_len"])
    cols = []
    for fi, lab in ((max(0, s - 1), "last removed (start)" if s > 0 else "first frame"), (s, "first kept"),
                    (int(c["first_hand"]), "first hand"), (int(c["last_hand"]), "last hand"), (e, "last kept"),
                    (min(t - 1, e + 1), "first removed (end)" if e < t - 1 else "last frame")):
        im = overlay(frames[fi], raw, fi)
        im = cv2.resize(im, (int(im.shape[1] * 240 / im.shape[0]), 240))
        cv2.putText(im, f"{lab} f{fi}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        cols.append(im)
    cv2.imwrite(str(tr / f"{sid}.jpg"), np.hstack(cols))
log(cfg, "13", f"visualizations for {len(chosen)} samples; trim review sheets in {tr}")
