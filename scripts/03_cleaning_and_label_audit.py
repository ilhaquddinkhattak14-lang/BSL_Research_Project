"""Stage 03: data cleaning, duplicate and label audit (PSL steps 'Duplicate/label audit', 'Final metadata').

Rules carried over from PSL:
  * label = leaf folder name;
  * exact duplicates (same SHA-256) -> keep ONE physical copy (first by path), never let a copy reach another split;
  * cross-label exact duplicates are NOT auto-resolved: they are excluded and listed for manual review;
  * filename/folder disagreements are flagged, never silently "corrected" from the filename.
BSL-specific checks: empty / unopenable / zero-frame files, header-vs-decoded frame mismatch, inconsistent frame
size, unparseable names, folder <-> word-number consistency, duplicate (signer, word, trial) keys, class balance.

Nothing on disk is deleted or modified. Outputs:
  annotations/sample_index.csv   selected samples with label_id
  annotations/label_map.csv      label_id, gloss, word_no, n_samples, n_signers
  logs/cleaning_log.csv          one row per excluded / flagged file with the reason
  reports/03_cleaning_audit.json summary numbers
"""
import sys
from collections import Counter, defaultdict

from common import atomic_write_csv, atomic_write_json, load_config, log, path, read_csv

cfg = load_config()
ann = path(cfg, "paths", "annotations")
inv = read_csv(ann / "inventory.csv")
for r in inv:
    for k in ("size_bytes", "opened", "frames_decoded", "frame_count_header", "width", "height",
              "signer", "word_no", "session", "trial", "name_parsed", "inconsistent_frame_size"):
        if r.get(k, "") != "":
            r[k] = int(float(r[k]))
    r["fps"] = float(r["fps"]) if r.get("fps") else None

clean_log = []


def flag(r, action, reason, detail=""):
    clean_log.append({"rel_path": r["rel_path"], "sample_id": r["sample_id"], "action": action,
                      "reason": reason, "detail": detail})


# ---- 1. file-level validity ----
valid = []
for r in inv:
    if r["size_bytes"] == 0:
        flag(r, "EXCLUDE", "empty_file")
    elif not r["opened"]:
        flag(r, "EXCLUDE", "video_cannot_be_opened")
    elif not r.get("frames_decoded"):
        flag(r, "EXCLUDE", "zero_frames_decoded")
    else:
        if r.get("frame_count_header") not in ("", None) and r["frame_count_header"] != r["frames_decoded"]:
            flag(r, "FLAG", "header_frame_count_mismatch",
                 f"header={r['frame_count_header']} decoded={r['frames_decoded']}")
        if r.get("inconsistent_frame_size"):
            flag(r, "FLAG", "inconsistent_frame_size_within_video")
        if not r["name_parsed"]:
            flag(r, "FLAG", "filename_not_parseable")
        elif r.get("name_variant"):
            flag(r, "FLAG", "filename_nonstandard_variant", f"{r['name_variant']}: {r['file_name']}")
        valid.append(r)

# ---- 2. folder <-> word number consistency ----
folder_words = defaultdict(Counter)
for r in valid:
    if r["name_parsed"]:
        folder_words[r["label_folder"]][r["word_no"]] += 1
folder_to_word = {f: c.most_common(1)[0][0] for f, c in folder_words.items()}
word_to_folders = defaultdict(set)
for f, w in folder_to_word.items():
    word_to_folders[w].add(f)
label_conflicts = []
for r in valid:
    if r["name_parsed"] and r["word_no"] != folder_to_word[r["label_folder"]]:
        flag(r, "FLAG", "filename_word_differs_from_folder_majority",
             f"file W{r['word_no']} vs folder majority W{folder_to_word[r['label_folder']]}")
        label_conflicts.append(r["rel_path"])
multi = {w: sorted(fs) for w, fs in word_to_folders.items() if len(fs) > 1}

# ---- 3. exact duplicates ----
by_hash = defaultdict(list)
for r in valid:
    by_hash[r["sha256"]].append(r)
dup_groups = {h: rs for h, rs in by_hash.items() if len(rs) > 1}
selected, cross_label_groups = [], 0
for h, rs in by_hash.items():
    rs = sorted(rs, key=lambda x: x["rel_path"])
    labels = {x["label_folder"] for x in rs}
    if len(rs) == 1:
        selected.append(rs[0])
    elif len(labels) > 1:
        cross_label_groups += 1
        for x in rs:
            flag(x, "EXCLUDE", "cross_label_exact_duplicate_needs_manual_review",
                 "; ".join(y["rel_path"] for y in rs))
    else:
        selected.append(rs[0])
        for x in rs[1:]:
            flag(x, "EXCLUDE", "exact_duplicate_same_label", f"kept {rs[0]['rel_path']}")

# ---- 4. duplicate (signer, word, session, trial) keys among selected ----
def clip_key(r):
    return r["signer"], r["word_no"], r.get("session", ""), r["trial"]


key_count = Counter(clip_key(r) for r in selected if r["name_parsed"])
for r in selected:
    if r["name_parsed"] and key_count[clip_key(r)] > 1:
        flag(r, "FLAG", "duplicate_signer_word_trial_key")

# ---- 5. label map ----
folders = sorted({r["label_folder"] for r in selected},
                 key=lambda f: (folder_to_word.get(f, 10**6), f))
label_id = {f: i for i, f in enumerate(folders)}
sig_per_label = defaultdict(set)
for r in selected:
    sig_per_label[r["label_folder"]].add(r.get("signer"))
cnt = Counter(r["label_folder"] for r in selected)
label_rows = [{"label_id": label_id[f], "gloss": f, "word_no": folder_to_word.get(f, ""),
               "n_samples": cnt[f], "n_signers": len(sig_per_label[f])} for f in folders]

index_rows = []
for r in sorted(selected, key=lambda x: x["rel_path"]):
    index_rows.append({
        "sample_id": r["sample_id"], "rel_path": r["rel_path"], "gloss": r["label_folder"],
        "label_id": label_id[r["label_folder"]], "word_no": r.get("word_no", ""), "signer": r.get("signer", ""),
        "session": r.get("session", ""), "trial": r.get("trial", ""),
        "name_variant": r.get("name_variant", ""), "dominant_hand": r.get("dominant_hand", ""), "view": r.get("view", ""),
        "fps": r["fps"], "width": r["width"], "height": r["height"], "frames": r["frames_decoded"],
        "sha256": r["sha256"]})

atomic_write_csv(ann / "sample_index.csv", index_rows)
atomic_write_csv(ann / "label_map.csv", label_rows)
atomic_write_csv(path(cfg, "paths", "logs") / "cleaning_log.csv", clean_log,
                 fields=["rel_path", "sample_id", "action", "reason", "detail"])

counts = [x["n_samples"] for x in label_rows]
summary = {
    "video_files": len(inv),
    "valid_decodable": len(valid),
    "unique_sha256_among_valid": len(by_hash),
    "duplicate_hash_groups": len(dup_groups),
    "files_in_duplicate_groups": sum(len(v) for v in dup_groups.values()),
    "cross_label_duplicate_groups": cross_label_groups,
    "selected_samples": len(index_rows),
    "classes": len(label_rows),
    "signers": len({r["signer"] for r in index_rows if r["signer"] != ""}),
    "excluded_by_reason": dict(Counter(c["reason"] for c in clean_log if c["action"] == "EXCLUDE")),
    "flagged_by_reason": dict(Counter(c["reason"] for c in clean_log if c["action"] == "FLAG")),
    "folders_sharing_a_word_number": multi,
    "label_conflict_files": len(label_conflicts),
    "samples_per_class": {"min": min(counts), "max": max(counts), "mean": round(sum(counts) / len(counts), 2),
                          "imbalance_ratio_max_over_min": round(max(counts) / min(counts), 3)},
    "resolutions": dict(Counter(f"{r['width']}x{r['height']}" for r in index_rows)),
    "fps_values": dict(Counter(str(r["fps"]) for r in index_rows)),
    "dominant_hand": dict(Counter(r["dominant_hand"] for r in index_rows)),
}
atomic_write_json(path(cfg, "paths", "reports") / "03_cleaning_audit.json", summary)
log(cfg, "03", f"selected {len(index_rows)}/{len(inv)} videos, {len(label_rows)} classes, "
               f"{summary['signers']} signers; excluded={summary['excluded_by_reason']} flagged={summary['flagged_by_reason']}")
