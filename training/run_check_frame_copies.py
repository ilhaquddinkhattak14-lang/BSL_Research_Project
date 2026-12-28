"""Recount the copied frames made by the dataset's frame-rate correction (Section 4.1).

    ..\\bsl_env\\Scripts\\python.exe run_check_frame_copies.py
A clip repeats frames when the difference between neighbouring frames at every fifth (or second)
position is less than a quarter of the difference elsewhere. Writes outputs/baselines/frame_copies.json.
"""
import csv, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np
R = Path(__file__).resolve().parent.parent

def f(p):
    cv2.setNumThreads(1); v = cv2.VideoCapture(str(p)); q, d = None, []
    while True:
        ok, x = v.read()
        if not ok: break
        x = cv2.cvtColor(cv2.resize(x, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.int16)
        if q is not None: d.append(float(np.abs(x - q).mean()))
        q = x
    d = np.array(d); r = {}
    for k in (2, 5):
        best = 9.0
        for o in range(k):
            m = np.arange(len(d)) % k == o
            if m.sum() >= 2 and (~m).sum() >= 2: best = min(best, float(np.median(d[m]) / max(np.median(d[~m]), 1e-9)))
        r[k] = best
    return len(d) + 1, r[2], r[5]

if __name__ == "__main__":
    rows = list(csv.DictReader(open(R / "annotations/sample_index.csv", encoding="utf8")))
    col = next(c for c in ("path", "relative_path", "video_path", "source_path", "rel_path") if c in rows[0])
    P = [Path(r[col]) if Path(r[col]).is_absolute() else next(q for q in (R / r[col], R / "extracted_dataset" / r[col]) if q.exists()) for r in rows]
    with ProcessPoolExecutor(8) as ex: out = list(ex.map(f, P, chunksize=16))
    n = np.array([o[0] for o in out]); r2 = np.array([o[1] for o in out]); r5 = np.array([o[2] for o in out])
    two = (r2 < .25) & (r2 <= r5); five = (r5 < .25) & ~two; cop = np.where(two, n / 2, np.where(five, n / 5, 0))
    sg = np.array([int(str(r.get("signer_id") or r.get("signer") or r.get("user")).lstrip("Uu")) for r in rows])
    sp = np.where(np.isin(sg, (4, 7, 15)), "test", np.where(np.isin(sg, (5, 12, 18)), "validation", "training"))
    s = {"clips": len(n), "frames": int(n.sum()), "every_second": int(two.sum()), "every_fifth": int(five.sum()), "share_clips": float((two | five).mean()),
         "ratios_between_0.25_and_0.40": int(((np.minimum(r2, r5) >= .25) & (np.minimum(r2, r5) < .4)).sum()),
         "share_frames": float(cop.sum() / n.sum()), **{f"share_frames_{q}": float(cop[sp == q].sum() / n[sp == q].sum()) for q in ("training", "validation", "test")}}
    (R / "training/outputs/baselines/frame_copies.json").write_text(json.dumps(s, indent=2)); print(json.dumps(s, indent=2))
