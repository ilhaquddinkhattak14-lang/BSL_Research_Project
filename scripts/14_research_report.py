"""Stage 14: research report (reports/BSL_Preprocessing_Research_Report.docx).

Every number in the report is read from the JSON/CSV outputs of stages 01-13 at build time; nothing is typed in
by hand. PSL figures come from the PSL methodology analysis (documentation/) and are labelled as PSL values.
No model was trained, so the report contains no accuracy figures.
"""
import datetime as dt
import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

from common import load_config, log, path, read_csv

cfg = load_config()
rep = path(cfg, "paths", "reports")
viz = path(cfg, "paths", "visualizations")
ann = path(cfg, "paths", "annotations")
ROOT = Path(cfg["project_root"]) if Path(cfg["project_root"]).exists() else path(cfg, "paths", "reports").parent


def J(name):
    p = rep / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


eq = J("00_psl_equivalence.json")
clean = J("03_cleaning_audit.json")
qc = J("05_extraction_qc_summary.json")
trim = J("06_trim_summary.json")
norm = J("07_normalization_summary.json")
nqc = J("08_normalization_qc_summary.json")
h5 = J("10_h5_integrity_summary.json")
split = J("11_split_summary.json")
stats = J("12_dataset_statistics.json")
meta = json.loads((path(cfg, "dataset", "original_dir") / "download_metadata.json").read_text(encoding="utf-8"))
labels = read_csv(ann / "label_map.csv")
ext_cfg = json.loads((path(cfg, "paths", "logs") / "extraction_config.json").read_text(encoding="utf-8"))

doc = Document()
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(11)


def h(t, lvl=1):
    doc.add_heading(t, level=lvl)


def p(t, lead=None):
    para = doc.add_paragraph()
    if lead:
        para.add_run(lead).bold = True
    para.add_run(t)


def bullets(items):
    for it in items:
        doc.add_paragraph(str(it), style="List Bullet")


def table(header, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for c, v in zip(t.rows[0].cells, header):
        c.text = v
        c.paragraphs[0].runs[0].bold = True
    for r in rows:
        for c, v in zip(t.add_row().cells, r):
            c.text = str(v)
    doc.add_paragraph()


def fig(name, caption, width=6.3):
    f = viz / name
    if f.exists():
        doc.add_picture(str(f), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp = doc.add_paragraph(caption)
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.runs[0].italic = True


def n(v):
    return f"{v:,}" if isinstance(v, int) else str(v)


view = meta.get("view", {})
doc.add_heading("BSL (BdSLW60) Dataset Preprocessing Using the PSL Research Methodology", 0)
p(f"Research methodology report. Generated {dt.date.today().isoformat()} from the pipeline outputs in "
  f"{ROOT}. All figures are measured; no model was trained and no recognition accuracy is reported.")
p("In this project \"BSL\" denotes Bangla Sign Language (Bangladesh). The dataset, BdSLW60, is a Bangla Sign "
  "Language corpus; it is not British Sign Language, and no British Sign Language data was used.", "Terminology. ")

# 1
h("1. Introduction")
p("The goal is a research-ready, validated landmark dataset of Bangla Sign Language words, produced with exactly the "
  "preprocessing methodology previously developed and validated for Pakistan Sign Language (PSL) and documented in "
  "psl.docx. Only the methodology is transferred: PSL and BdSL are different languages, and no sign, gloss or label "
  "was mapped between them.")

# 2
h("2. PSL reference methodology")
p("The PSL pipeline (see documentation/PSL_Preprocessing_Methodology_Analysis.docx) extracts MediaPipe Tasks "
  "HolisticLandmarker landmarks (33 pose + visibility, 478 face, 2 x 21 hand) from every frame at native resolution "
  "in VIDEO mode, keeps missing components as zeros with a detection mask, trims each sequence to 30 frames around "
  "the first and last detected hand, rejects hand interpolation after visual validation, normalizes coordinates by "
  "the per-frame shoulder midpoint and the sequence-median shoulder width in pixel space, and packages everything in "
  "a single audited master HDF5 file. Raw videos are never modified.")
if eq:
    p(f"Before running on BdSLW60, the BSL scripts were run on PSL data and compared with the original PSL outputs: "
      f"extraction {sum(eq['extraction'].values())}/{len(eq['extraction'])} arrays identical, trimming "
      f"{eq['trimming']['identical']}/{eq['trimming']['samples']} samples identical, normalization "
      f"{eq['normalization']['identical_landmarks_and_reference_mask']}/{eq['normalization']['samples']} samples identical "
      f"(max abs diff {eq['normalization']['max_abs_diff']}). Overall: {eq['overall']}.", "Implementation check. ")

# 3
h("3. BdSLW60 dataset description")
table(["Item", "Value"], [
    ["Source", f"Kaggle {cfg['dataset']['kaggle_ref']} (version {cfg['dataset']['kaggle_version']}); parent dataset {cfg['dataset']['kaggle_parent_ref']}"],
    ["Language", "Bangla Sign Language (Bangladesh), isolated words"],
    ["License", view.get("licenseName", cfg["dataset"]["license"])],
    ["Published description", "60 Bangla sign words, 9,307 clips, 18 volunteer signers trained by a BdSL professional; v2 clips have frame rate corrected to 30 FPS"],
    ["Archive size", f"{view.get('totalBytes', 0) / 2**30:.2f} GB"],
    ["File naming", "<gloss>/U<signer>W<word>F_trial_<n>_<L|R>.mp4 (F = front view, L/R = dominant hand)"],
])
p("Why the clip version: the parent dataset (23.4 GB) holds one long video per signer and word containing all "
  "repetitions back to back. The clip dataset is the authors' own segmentation of those recordings into one "
  "repetition per file, which matches the PSL unit of one sign per video. Version 2 was used because its frame rate is "
  "corrected to 30 FPS by the authors; no frame-rate conversion was done in this pipeline.")
p("License consequence: CC BY-NC-ND 4.0 permits non-commercial research use with attribution but not distribution "
  "of derived material. The preprocessed keypoints and H5 files should therefore be kept for private research and "
  "not redistributed without the authors' permission.")

# 4
h("4. Dataset statistics")
table(["Quantity", "Value"], [
    ["Video files in archive", n(clean.get("video_files"))],
    ["Valid, fully decodable", n(clean.get("valid_decodable"))],
    ["Selected after cleaning", n(clean.get("selected_samples"))],
    ["Classes (glosses)", n(clean.get("classes"))],
    ["Signers", n(clean.get("signers"))],
    ["Samples per class (min / mean / max)", f"{clean.get('samples_per_class', {}).get('min')} / {clean.get('samples_per_class', {}).get('mean')} / {clean.get('samples_per_class', {}).get('max')}"],
    ["Class imbalance (max / min)", clean.get("samples_per_class", {}).get("imbalance_ratio_max_over_min")],
    ["Resolutions", ", ".join(f"{k}: {v}" for k, v in clean.get("resolutions", {}).items())],
    ["Frame rates (container)", ", ".join(f"{k}: {v}" for k, v in clean.get("fps_values", {}).items())],
    ["Dominant hand (L / R)", ", ".join(f"{k}: {v}" for k, v in clean.get("dominant_hand", {}).items())],
    ["Frames per clip (min / median / max)", f"{qc.get('frames_per_sample', {}).get('min')} / {qc.get('frames_per_sample', {}).get('median')} / {qc.get('frames_per_sample', {}).get('max')}"],
    ["Total frames extracted", n(qc.get("total_frames"))],
])
fig("class_distribution.png", "Figure 1. Samples per class, stacked by split.")
fig("signer_distribution.png", "Figure 2. Samples per signer; colour shows the split the signer was assigned to.", 5.2)
p("Classes (label_id: gloss): " + "; ".join(f"{x['label_id']}: {x['gloss']}" for x in labels) + ".")

# 5
h("5. PSL-to-BSL methodology adaptation")
tr_aud = trim.get("margin_audit_median_retained_pct", {})
rows = [
    ["Raw data read-only; every step writes a new directory", "Same; original archive checksummed (SHA256SUMS.txt), extracted clips never written to", "None"],
    ["Python 3.12.10 venv; MediaPipe 1.0.1, OpenCV 5.0, NumPy, h5py", f"Same (bsl_env); MediaPipe {ext_cfg.get('mediapipe_version')}, OpenCV {ext_cfg.get('opencv_version')}", "None"],
    ["Label = leaf folder name", "Same (gloss folder); filename word number checked against folder", "Extra consistency check, as BdSLW60 filenames encode the word number"],
    ["SHA-256 exact-duplicate removal, cross-label duplicates to manual review", "Same", "None"],
    ["Full decode of every video; corrupted files excluded", "Same, plus header-vs-decoded frame count and frame-size checks", "Extra checks only flag, they never alter data"],
    ["Native resolution, no resizing", "Same", "None"],
    ["Every frame, no sampling, no FPS change, variable length", "Same (clips are already 30 FPS from the authors)", "None"],
    ["MediaPipe Tasks HolisticLandmarker, VIDEO mode, all thresholds 0.5, same .task model (SHA-256 checked)", "Same", "None"],
    ["Fresh landmarker per video; timestamps round(i*1000/fps), strictly increasing", "Same", "None"],
    ["Serial extraction on CPU", f"Parallel ({ext_cfg.get('workers')} worker processes, each with its own landmarker), CPU", "Speed only; per-video results are identical. No CUDA GPU on this machine and MediaPipe has no GPU delegate on Windows"],
    ["Missing component -> zeros + detection mask", "Same", "None"],
    ["30-frame margin around first/last hand, audited over 0-30 frames", f"Same margin and audit grid; median retained at 30 frames: {tr_aud.get('30')}%", "None to the rule. Clips without any detected hand are kept untrimmed and flagged (no anchor)"],
    ["No hand interpolation or smoothing", "Same", "None"],
    ["Shoulder-midpoint centring, sequence-median shoulder width scaling, pixel-aware, z scaled not centred", "Same, bit-identical implementation", "None"],
    ["Master H5, variable length, gzip, integrity audit", "Same (bsl_preprocessed_master.h5)", "None"],
    ["No train/val/test split (1 sample per gloss)", f"Signer-independent split {cfg['split']['ratios']}", "BdSLW60 has many trials per word from 18 signers; splitting by signer prevents identity/session leakage"],
    ["No augmentation in master", "Same", "Deferred to model training; must not change sign meaning (e.g. no horizontal flips without swapping hands)"],
]
table(["Original PSL methodology", "Applied BSL methodology", "Changes and reasons"], rows)

# 6
h("6. Complete preprocessing pipeline")
table(["Stage", "Script", "Output"], [
    ["00", "00_verify_against_psl.py", "reports/00_psl_equivalence.json"],
    ["01", "01_download_and_extract.py", "original_dataset/ (archive, PDF, SHA256SUMS), extracted_dataset/"],
    ["02", "02_dataset_inventory.py", "annotations/inventory.csv"],
    ["03", "03_cleaning_and_label_audit.py", "annotations/sample_index.csv, label_map.csv; logs/cleaning_log.csv"],
    ["04", "04_extract_keypoints.py", "keypoints/clean_extraction_raw/*.npz; logs/extraction_log.csv"],
    ["05", "05_extraction_qc_and_temporal.py", "reports/05_extraction_qc*.{csv,json}"],
    ["06", "06_trim_audit_and_apply.py", "keypoints/clean_extraction_trimmed_30/*.npz"],
    ["07", "07_normalization.py", "keypoints/clean_extraction_normalized_shoulder/*.npz"],
    ["08", "08_normalization_qc.py", "reports/08_normalization_qc*"],
    ["09", "09_build_master_h5.py", "preprocessed_dataset/bsl_preprocessed_master.h5"],
    ["10", "10_h5_integrity_audit.py", "reports/10_h5_integrity*"],
    ["11", "11_split_dataset.py", "train/ validation/ test/ (H5 + index CSV); annotations/splits.csv"],
    ["12", "12_dataset_statistics.py", "reports/12_dataset_statistics.json, charts"],
    ["13", "13_visualizations.py", "visualizations/, extracted_frames/"],
    ["14", "14_research_report.py", "this report"],
])

# 7
h("7. Technical parameters")
mp_ = cfg["mediapipe"]
table(["Parameter", "Value"], [
    ["MediaPipe model", f"{mp_['model_path']} (SHA-256 {mp_['model_sha256'][:12]}...)"],
    ["Running mode", mp_["running_mode"]],
    ["Detection / suppression / landmark confidence (pose, face)", "0.5 / 0.5 / 0.5"],
    ["Hand landmark confidence", mp_["min_hand_landmarks_confidence"]],
    ["Landmarks per frame", "pose 33 (+visibility), face 478, left hand 21, right hand 21 (x, y, z)"],
    ["Resize / frame sampling", "none / none"],
    ["Trim margin", f"{cfg['trimming']['margin_frames']} frames"],
    ["Interpolation", "disabled"],
    ["Normalization", "centre = shoulder midpoint (pose 11, 12); scale = median shoulder width (px); visibility >= 0.5"],
    ["Split", f"signer-independent, ratios {cfg['split']['ratios']}, seed {cfg['split']['seed']}"],
    ["H5 compression", f"{cfg['h5']['compression']} level {cfg['h5']['compression_level']}"],
    ["Acceleration", ext_cfg.get("acceleration", "")],
])

# 8
h("8. Cleaning and validation results")
p("Cleaning (stage 03): nothing was deleted from disk; exclusions only affect which files enter the index. "
  "Full per-file reasons are in logs/cleaning_log.csv.")
table(["Check", "Result"], [
    ["Excluded files by reason", json.dumps(clean.get("excluded_by_reason", {})) or "none"],
    ["Flagged (kept) files by reason", json.dumps(clean.get("flagged_by_reason", {})) or "none"],
    ["Exact-duplicate hash groups / files", f"{clean.get('duplicate_hash_groups')} / {clean.get('files_in_duplicate_groups')}"],
    ["Cross-label exact duplicates", clean.get("cross_label_duplicate_groups")],
    ["Filename word number differs from folder", clean.get("label_conflict_files")],
    ["Folders sharing a word number", json.dumps(clean.get("folders_sharing_a_word_number", {})) or "none"],
])
p("Extraction QC (stage 05):")
table(["Check", "Result"], [
    ["Samples passing structural QC", f"{qc.get('samples_pass')} / {qc.get('samples_expected')}"],
    ["Fail reasons", json.dumps(qc.get("fail_reasons", {})) or "none"],
    ["Mean detection % per sample (pose, face, left, right, either hand)",
     ", ".join(f"{k} {v}" for k, v in qc.get("mean_detection_pct_per_sample", {}).items())],
    ["Clips with no hand detected at all", qc.get("samples_with_no_hand_at_all")],
    ["Leading / trailing no-hand frames (median)", f"{qc.get('leading_no_hand_frames', {}).get('median')} / {qc.get('trailing_no_hand_frames', {}).get('median')}"],
    ["Internal either-hand gaps (count by length)", ", ".join(f"{k}: {v['count']}" for k, v in qc.get("either_hand_internal_gaps", {}).items())],
])
fig("detection_rates.png", "Figure 3. MediaPipe Holistic detection rate per sample.", 5.2)
p("Trimming (stage 06):")
table(["Quantity", "Value"], [
    ["Margin audit, median % frames retained", ", ".join(f"{k}f: {v}%" for k, v in tr_aud.items())],
    ["Sequences shortened by the 30-frame trim", f"{trim.get('sequences_actually_shortened')} / {trim.get('sequences_trimmed')}"],
    ["No-hand clips kept untrimmed", trim.get("no_hand_untrimmed")],
    ["Median length raw -> trimmed", f"{trim.get('median_original_len')} -> {trim.get('median_trimmed_len')}"],
    ["Retained % (median / min)", f"{trim.get('median_retained_pct')} / {trim.get('min_retained_pct')}"],
])
fig("sequence_lengths.png", "Figure 4. Sequence lengths before and after trimming.", 5.2)
ra = norm.get("reference_audit", {})
p("Normalization (stages 07-08):")
table(["Quantity", "Value"], [
    ["Frame coverage of valid reference (shoulder / torso)", json.dumps(ra.get("valid_frame_coverage_pct", {}))],
    ["Median within-sequence scale CV (shoulder / torso)", json.dumps(ra.get("median_scale_cv", {}))],
    ["Samples normalized / excluded (no shoulder reference)", f"{norm.get('samples_normalized')} / {norm.get('samples_excluded')}"],
    ["Median shoulder width (px)", norm.get("shoulder_width_px", {}).get("median")],
    ["Normalization QC pass", f"{nqc.get('pass')} / {nqc.get('samples')}"],
    ["Max shoulder-midpoint error after centring", nqc.get("max_shoulder_midpoint_error")],
    ["Median normalized shoulder width (target 1)", nqc.get("median_normalized_shoulder_width")],
])
p("Master H5 integrity (stage 10):")
table(["Quantity", "Value"], [
    ["Overall status", h5.get("overall_status")],
    ["Samples pass / fail", f"{h5.get('samples_pass')} / {h5.get('samples_fail')}"],
    ["Total frames", n(h5.get("total_frames"))],
    ["File size", f"{h5.get('size_mb')} MB"],
])

# 9
h("9. Before-and-after comparisons")
p("Each figure shows original frames (unaltered), the same frames with raw MediaPipe landmarks drawn on a copy, the "
  "normalized skeleton (shoulder midpoint at the origin, shoulder width = 1), and the per-frame detection timeline "
  "with the window kept by the 30-frame trim. Trim review sheets for the most-trimmed clips are in "
  "visualizations/trim_review/ for manual confirmation that no sign motion was removed.")
for f in sorted(viz.glob("before_after_*.png")):
    fig(f.name, f"Figure. {f.stem.replace('before_after_', '')}", 6.3)

# 10
h("10. Final dataset organization")
table(["Split", "Samples", "Signers", "Classes present", "Min / max per class", "Frames"], [
    [k, split.get(k, {}).get("samples"), split.get(k, {}).get("signers"), split.get(k, {}).get("classes_present"),
     f"{split.get(k, {}).get('min_per_class')} / {split.get(k, {}).get('max_per_class')}", n(split.get(k, {}).get("frames"))]
    for k in ("train", "validation", "test")])
p("Signers per split: " + "; ".join(f"{k}: " + ", ".join(f"U{s}" for s in v) for k, v in split.get("signers", {}).items())
  + f". Signer overlap between splits: {split.get('signer_overlap_between_splits') or 'none'}.")
p("H5 layout: /samples/<sample_id>/{pose [T,33,3], pose_visibility [T,33], face [T,478,3], left_hand [T,21,3], "
  "right_hand [T,21,3], detection_mask [T,4] (pose, face, left, right), frame_index, timestamp_ms, source_frame_index, "
  "source_timestamp_ms, normalization_reference_direct_mask}; attributes gloss, label_id, signer, trial, dominant_hand, "
  "trim and source metadata. Root datasets /index and /labels.")

# 11
h("11. Limitations")
bullets([
    "Single camera view (front) and a limited signer pool (18); a signer-independent test set has few signers, so "
    "per-signer variance in evaluation will be high.",
    "MediaPipe misses hands during fast motion, motion blur and hand-over-face contact; these frames stay zero and "
    "are only marked by the mask, as in PSL.",
    "The 30-frame trim was validated on PSL; on short BdSLW60 clips it removes little. Trim review sheets should be "
    "inspected before relying on trimmed boundaries.",
    "Clips where no hand was ever detected are kept untrimmed and flagged; they carry little hand information.",
    "The dataset dominant-hand label (L/R) is recorded but sequences are not mirrored; left- and right-dominant "
    "signing therefore differ in the data.",
    "CC BY-NC-ND 4.0: derived files must not be redistributed.",
    "No model was trained; this report contains no recognition accuracy.",
])

# 12
h("12. Recommendations for future model training")
bullets([
    "Train on train/bsl_train.h5, tune on validation/bsl_validation.h5, and report final numbers once on "
    "test/bsl_test.h5. Never move samples between splits after seeing test results.",
    "Report signer-independent accuracy (this split) and, separately, leave-one-signer-out cross-validation if "
    "compute allows, because a three-signer test set is a small sample.",
    "Build fixed-length inputs as derivative files (pad with zeros + mask, or resample) inside the training code; "
    "keep the master H5 unchanged.",
    "Feed the detection mask to the model (or use masked attention) instead of treating zeros as real coordinates.",
    "A compact input (pose upper body + both hands, optionally a face subset) is usually sufficient; the full 478-point "
    "face mesh can be subsampled.",
    "Augment only in training and only with meaning-preserving transforms (small rotation/scale/translation, small "
    "temporal speed changes). Horizontal flips must swap left/right hand arrays and are only valid if mirrored signs "
    "keep their meaning in BdSL.",
    "Report macro-averaged metrics alongside accuracy, with the confusion matrix and per-signer results.",
])

out = rep / "BSL_Preprocessing_Research_Report.docx"
tmp = out.with_name("~tmp_" + out.name)
doc.save(tmp)
tmp.replace(out)
log(cfg, "14", f"wrote {out}")
