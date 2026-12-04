"""Build documentation/PSL_Preprocessing_Methodology_Analysis.docx.

Every number in this document is copied from the PSL reference report (Downloads\\psl.docx) or from the
PSL project's configuration files (D:\\PSL_Research_Project\\configs). Nothing here is measured on BSL data.
"""
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "documentation" / "PSL_Preprocessing_Methodology_Analysis.docx"
FIG = ROOT / "documentation" / "psl_pipeline_figure.png"

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)


def h(text, level=1):
    doc.add_heading(text, level=level)


def p(text, bold_lead=None):
    para = doc.add_paragraph()
    if bold_lead:
        para.add_run(bold_lead).bold = True
    para.add_run(text)
    return para


def bullets(items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def table(header, rows):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for c, v in zip(t.rows[0].cells, header):
        c.text = v
        c.paragraphs[0].runs[0].bold = True
    for r in rows:
        cells = t.add_row().cells
        for c, v in zip(cells, r):
            c.text = str(v)
    doc.add_paragraph()


def decision(text):
    para = doc.add_paragraph()
    r = para.add_run("Methodological rule: ")
    r.bold = True
    r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    para.add_run(text)


t = doc.add_heading("PSL Preprocessing Methodology Analysis", 0)
p("Technical analysis of the reference methodology in psl.docx "
  "(Pakistan Sign Language — Complete Dataset Preprocessing and Final H5 Preparation Report, October 2026), "
  "written as the specification for the BSL (BdSLW60, Bangla Sign Language) preprocessing pipeline.")
p("Source: C:\\Users\\Ilhaquddin Khattak\\Downloads\\psl.docx (all 13 sections, Appendix A, 22 tables and "
  "Figure 1 were read). Exact MediaPipe parameter values and library versions were taken from the PSL "
  "project's own configuration files (D:\\PSL_Research_Project\\configs and requirements.txt), because the "
  "report names the model and API but not every threshold.", "Sources. ")

h("1. Summary of the reference methodology")
p("The PSL pipeline converts raw sign videos into a validated, normalized, variable-length landmark dataset "
  "packaged as one master HDF5 file. Its guiding principle is conservatism: raw videos are never modified, every "
  "transformation is written to a new directory, and each optional step (trimming, interpolation) is accepted "
  "only after quantitative audit plus visual validation. Steps that could alter sign meaning are rejected "
  "rather than applied by default.")
if FIG.exists():
    doc.add_picture(str(FIG), width=Inches(6.3))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p("Figure 1 (reproduced from psl.docx). End-to-end PSL preprocessing pipeline.")

table(["#", "Stage", "What it does", "Key parameter / outcome"], [
    [1, "Environment", "Dedicated venv, Python 3.12.10, MediaPipe Tasks API", "Raw data read-only"],
    [2, "Inventory & legacy audit", "Count MP4s; audit old 1,662-D NPY arrays", "Legacy = reference only"],
    [3, "Structure, duplicate, label audit", "Leaf folder = gloss; SHA-256 dedup; manual label review", "1,038 → 1,031 unique"],
    [4, "Holistic extraction", "HolisticLandmarker VIDEO mode, native resolution, real timestamps", "pose 33, face 478, hands 21+21"],
    [5, "Extraction QC & temporal analysis", "Shapes, NaN/Inf, mask/zero consistency, gap statistics", "0 errors"],
    [6, "Boundary trimming", "Keep 30 frames before first / after last detected hand", "Margin chosen by visual audit"],
    [7, "Gap / interpolation study", "Audit 1–2-frame hand gaps; visually validate interpolation", "Interpolation REJECTED"],
    [8, "Normalization reference audit", "Compare shoulder width vs torso height coverage", "Shoulder chosen"],
    [9, "Normalization", "Pixel-aware x/y, shoulder-midpoint centring, sequence-median shoulder-width scaling", "z scaled, not centred"],
    [10, "Normalization QC", "Shapes, finiteness, masks, mapping, centring, scale, ranges", "1,031/1,031 PASS"],
    [11, "Master H5", "Variable-length groups, gzip, metadata attributes", "No padding/resampling"],
    [12, "Integrity audit", "Reopen H5; verify every group, attribute and index", "PASS"],
])

h("2. Environment and software")
table(["Item", "PSL value"], [
    ["Python", "3.12.10 (64-bit), dedicated virtual environment"],
    ["Core libraries", "MediaPipe, OpenCV, NumPy, Pandas, tqdm, h5py (+ matplotlib for figures)"],
    ["Pinned versions (PSL requirements.txt)", "mediapipe 1.0.1, opencv-python 5.0.0.93, numpy 2.5.3, pandas 3.0.6, h5py 3.16.0"],
    ["MediaPipe API", "Tasks API, vision.HolisticLandmarker (not the legacy mp.solutions.holistic)"],
    ["Model", "holistic_landmarker.task (SHA-256 e2dab611…50c3f8)"],
    ["Hardware acceleration", "CPU (TFLite XNNPACK delegate)"],
])
decision("Use the installed Tasks API with its current parameter names; do not reuse obsolete mp.solutions arguments.")

h("3. Video handling")
h("3.1 Decoding and frame extraction", 2)
bullets([
    "Each video is decoded sequentially with OpenCV VideoCapture; every decoded frame is processed (no frame skipping or sampling).",
    "Frames are converted BGR → RGB and wrapped as mp.Image (SRGB).",
    "Timestamps: ts = round(frame_index × 1000 / FPS) ms, forced to be strictly increasing (ts = max(ts, prev_ts + 1)); FPS from the container, fallback 25.",
    "A fresh HolisticLandmarker instance is created per video so tracking state never leaks between samples.",
])
h("3.2 Resolution and resizing", 2)
p("No resizing. Extraction runs at native source resolution. The PSL corpus contained 1280×720, 1920×1080 and "
  "720×480 videos (aspect ratios 1.7778 and 1.5000). A follow-up benchmark (native vs 960×540 vs 640×360) found "
  "no meaningful difference and confirmed native resolution as the rule.")
h("3.3 Frame rate and temporal length", 2)
p("No FPS conversion, temporal resampling, fixed-length padding or truncation is applied anywhere in the master "
  "dataset. Sequences remain variable length (PSL: min 132, median 226, max 392 frames). Fixed-length views are "
  "deferred to model-specific derivative files.")

h("4. Dataset structure, duplicates and labels")
bullets([
    "Label = leaf folder name (category folders such as 'Clothes' are not labels).",
    "Exact duplicates detected by SHA-256 of file bytes; one physical copy per hash group is kept, preventing train/test leakage. (PSL: 7 groups, 14 files, 4 cross-label.)",
    "Filename/folder mismatches are reviewed visually; visual decisions are authoritative over filenames.",
    "Final metadata table maps sample_id → video path, gloss, label ID.",
])

h("5. Landmark extraction (MediaPipe Holistic)")
table(["Parameter", "Value"], [
    ["running_mode", "VIDEO"],
    ["min_pose_detection_confidence / suppression / landmarks", "0.5 / 0.5 / 0.5"],
    ["min_face_detection_confidence / suppression / landmarks", "0.5 / 0.5 / 0.5"],
    ["min_hand_landmarks_confidence", "0.5"],
    ["output_face_blendshapes / output_segmentation_mask", "False / False"],
])
p("A benchmark of IMAGE mode and a lower hand threshold (0.3) gave no net gain, so these baseline values were kept.")
table(["Stored array", "Shape", "Content"], [
    ["pose_xyz", "[T, 33, 3]", "float32 pose x, y, z"],
    ["pose_visibility", "[T, 33]", "float32 visibility"],
    ["face_xyz", "[T, 478, 3]", "float32 face mesh (incl. iris)"],
    ["left_hand_xyz / right_hand_xyz", "[T, 21, 3]", "float32 each"],
    ["detection_mask", "[T, 4]", "uint8 order: pose, face, left, right"],
    ["frame_index / timestamp_ms", "[T]", "temporal mapping"],
])
p("Total 543 landmarks per frame (33 + 478 + 21 + 21). Coordinates remain in MediaPipe image-normalized "
  "space at this stage.")
decision("A component that is not detected (or returns the wrong landmark count) is stored as zeros and its mask "
         "bit is 0. Components are never shifted between left and right blocks, so independent hand missingness is "
         "preserved.")

h("6. Extraction quality control")
p("Every NPZ is checked for presence, loadability, array shapes, NaN/Inf, frame-count match with the source "
  "video, monotonic timestamps, and mask/zero consistency (missing ⇒ all zeros; present ⇒ not all zeros). Detection "
  "rates per component, leading/trailing no-hand durations and internal hand-gap length distributions are reported.")

h("7. Temporal boundary trimming")
p("Margins of 0, 5, 10, 15, 20, 25 and 30 frames around the first and last detected hand were audited and visually "
  "reviewed. 15, 20 and 25 frames cut meaningful preparation/completion motion; 30 frames was safe on all reviewed "
  "clips and became the rule.")
decision("Keep [first_hand − 30, last_hand + 30], clipped to the video bounds; write to a separate directory and "
         "preserve source_frame_index / source_timestamp_ms mapping. (PSL median retention 90.71%.)")

h("8. Missing-hand gaps and interpolation")
p("Short (1–2 frame) hand gaps were audited, a low-motion screen selected candidate gaps, and two rounds of independent "
  "visual validation were run (16/3/1 then 15/5/0 safe/unsafe/unsure). Because unsafe reconstructions persisted, "
  "interpolation was rejected.")
decision("No interpolation, smoothing or filling of hand landmarks. Missing blocks stay zero and are flagged by the mask.")

h("9. Normalization")
h("9.1 Reference selection", 2)
p("Shoulder width (pose 11–12) had 99.77% valid-frame coverage versus 68.63% for torso height, so shoulders were "
  "chosen as the reference.")
h("9.2 Applied transform", 2)
bullets([
    "Convert x, y to pixels using the true video width and height (aspect-ratio aware).",
    "Per frame: subtract the midpoint of the left and right shoulders (x, y) from every present component.",
    "Per sequence: divide x, y, z by ONE median shoulder width (pixels) over frames with a valid reference — not frame-by-frame, to avoid scale jitter.",
    "z is scale-normalized but not shoulder-centred (pose and face/hand z use different depth conventions); z is multiplied by W before scaling because MediaPipe z is on the x scale.",
    "Missing components remain exactly zero; a direct-reference mask records frames where the shoulders were directly detected.",
])
p("Details taken from the original PSL script 23_apply_shoulder_normalization.py (not stated in the report text): "
  "a frame is a direct reference when pose is detected, both shoulders are finite, both shoulder visibilities are "
  ">= 0.50 and the width is > 1e-8. For non-direct frames only the shoulder-centre reference trajectory is linearly "
  "interpolated in time (np.interp, nearest value at the ends); landmark data is never interpolated. Arithmetic is "
  "float64, stored as float32.", "Implementation details. ")
p("PSL outcome: median shoulder width 269.77 px (range 134.46–420.52), normalized median shoulder width 1.000000, "
  "maximum centring error 0.")

h("10. Normalization QC")
p("Checks: shapes, NaN/Inf, mask agreement with the trimmed source, frame/timestamp mapping, missing ⇒ zero, present ⇒ "
  "non-zero, shoulder midpoint = 0, normalized shoulder width = 1, and coordinate range screening (absolute P99, count of "
  "values > 10).")

h("11. Master H5 and integrity audit")
p("One group per sample containing pose, pose_visibility, face, left_hand, right_hand, detection_mask, frame_index, "
  "timestamp_ms, source_frame_index, source_timestamp_ms and normalization_reference_direct_mask, with attributes for gloss, "
  "label ID, sequence length, video size, shoulder scale and trim metadata. The file is then reopened and every group, "
  "shape, value, mask, attribute and index entry is re-verified. The master H5 is immutable; derivatives go to new files.")

h("12. Steps the PSL methodology deliberately does NOT apply")
table(["Technique", "PSL decision", "Reason"], [
    ["Frame resizing", "Not applied", "No measurable benefit; native resolution kept"],
    ["Frame sampling / FPS change / fixed length", "Not applied in master", "Deferred to model-specific derivatives"],
    ["Hand interpolation / smoothing", "Rejected", "Unsafe reconstructions in independent validation"],
    ["Data augmentation", "Not applied in master", "Deferred to model stage; must not alter sign meaning"],
    ["Image enhancement / denoising of video", "Not applied", "Raw video untouched"],
    ["Reuse of legacy NPY arrays", "Rejected", "Inconsistent hand-missingness pattern"],
])

h("13. Label encoding and splitting")
p("Labels are canonical gloss strings mapped to integer label IDs stored as H5 attributes and in an index table. "
  "PSL could not form a meaningful train/validation/test split because 1,021 of 1,026 glosses had only one sample; the "
  "report explicitly forbids duplicating a sequence across splits to hide this.")

h("14. Verification that the BSL implementation reproduces PSL exactly")
p("The BSL scripts were run on PSL inputs and compared with the original PSL outputs (scripts/00_verify_against_psl.py, "
  "reports/00_psl_equivalence.json):")
table(["Stage", "Test", "Result"], [
    ["Extraction (stage 04)", "PSL_0001 video re-extracted; 8 arrays compared", "8/8 bit-identical"],
    ["Trimming (stage 06)", "25 random PSL samples, start/end and all component arrays", "25/25 identical"],
    ["Normalization (stage 07)", "25 random PSL samples, all landmarks and reference mask", "25/25 bit-identical (max diff 0.0)"],
])

h("15. Implications for the BSL (BdSLW60) pipeline")
bullets([
    "Reuse the same Python version, MediaPipe model (identical SHA-256), parameters and array layout.",
    "Reuse SHA-256 duplicate detection, leaf-folder labelling and mask-based missing data handling unchanged.",
    "Re-audit the 30-frame trim on BSL clips before applying it: BdSLW60 clips are short, pre-segmented trials, so the margin may retain almost every frame.",
    "Keep native resolution and all real frames (confirmed by the user on 2026-11-24).",
    "Unlike PSL, BdSLW60 has many trials per word from 18 signers, so a signer-independent split is possible and must keep each signer in exactly one split.",
])

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(OUT)
