"""Stage 02: inventory every file in extracted_dataset (PSL step 'Dataset inventory').

For every video: path, leaf-folder label, parsed filename fields (signer, word, view, trial, dominant hand),
size, SHA-256, container FPS / frame count / resolution, and a FULL decode to count real frames and catch
corruption. Non-video files are listed too. Output: annotations/inventory.csv (+ logs). Read-only on data.
"""
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
from tqdm import tqdm

from common import atomic_write_csv, load_config, log, parse_clip_name, path, read_csv, sample_id_for, sha256_file

NAME_FIELDS = ["name_parsed", "name_variant", "signer", "word_no", "view", "session", "trial", "dominant_hand"]


def name_fields(stem):
    p = parse_clip_name(stem)
    if p is None:
        return {k: "" for k in NAME_FIELDS} | {"name_parsed": 0}
    return p | {"name_parsed": 1}


def probe(args):
    full, rel = args
    full = Path(full)
    row = {"rel_path": rel, "sample_id": sample_id_for(rel), "label_folder": Path(rel).parent.name,
           "file_name": full.name, "size_bytes": full.stat().st_size}
    row.update(name_fields(full.stem))
    row["sha256"] = sha256_file(full) if row["size_bytes"] > 0 else ""
    cap = cv2.VideoCapture(str(full))
    row["opened"] = int(cap.isOpened())
    if cap.isOpened():
        row["fps"] = round(cap.get(cv2.CAP_PROP_FPS), 4)
        row["frame_count_header"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        row["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        row["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n, shapes = 0, set()
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            shapes.add(fr.shape[:2])
            n += 1
        row["frames_decoded"] = n
        row["inconsistent_frame_size"] = int(len(shapes) > 1)
        row["duration_s"] = round(n / row["fps"], 3) if row["fps"] else ""
    cap.release()
    return row


if __name__ == "__main__":
    cfg = load_config()
    ext = path(cfg, "dataset", "extracted_dir")
    out = path(cfg, "paths", "annotations") / "inventory.csv"
    if not (ext / ".extraction_complete.json").exists():
        sys.exit("extracted_dataset is not complete; run stage 01 first")
    if out.exists() and "--reparse" in sys.argv:
        # Re-derive only the filename fields; decode/hash columns are kept as measured.
        rows = read_csv(out)
        for r in rows:
            r.update(name_fields(Path(r["file_name"]).stem))
        cols = list(rows[0].keys())
        cols = [c for c in cols if c not in NAME_FIELDS]
        i = cols.index("size_bytes") + 1
        atomic_write_csv(out, rows, fields=cols[:i] + NAME_FIELDS + cols[i:])
        log(cfg, "02", f"re-parsed filenames in {out.name}: parsed={sum(int(r['name_parsed']) for r in rows)}/{len(rows)}, "
                       f"variants={sum(1 for r in rows if r['name_variant'])}")
        sys.exit(0)
    if out.exists() and "--force" not in sys.argv:
        log(cfg, "02", f"{out.name} exists; skipping (use --force to rebuild)")
        sys.exit(0)

    exts = {e.lower() for e in cfg["dataset"]["video_extensions"]}
    all_files = [p for p in ext.rglob("*") if p.is_file() and not p.name.startswith(".extraction_complete")]
    videos = [p for p in all_files if p.suffix.lower() in exts]
    others = [p for p in all_files if p.suffix.lower() not in exts]
    log(cfg, "02", f"{len(videos)} video files, {len(others)} other files")

    jobs = [(str(p), p.relative_to(ext).as_posix()) for p in videos]
    rows = []
    with ProcessPoolExecutor(max_workers=cfg["extraction"]["workers"]) as ex:
        futs = [ex.submit(probe, j) for j in jobs]
        for f in tqdm(as_completed(futs), total=len(futs), desc="inventory"):
            rows.append(f.result())
    rows.sort(key=lambda r: r["rel_path"])
    atomic_write_csv(out, rows)
    atomic_write_csv(path(cfg, "paths", "annotations") / "non_video_files.csv",
                     [{"rel_path": p.relative_to(ext).as_posix(), "size_bytes": p.stat().st_size} for p in others],
                     fields=["rel_path", "size_bytes"])
    log(cfg, "02", f"wrote {out} ({len(rows)} rows)")
