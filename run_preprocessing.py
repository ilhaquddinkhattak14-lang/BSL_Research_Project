"""Run the complete BSL (BdSLW60) preprocessing pipeline, stage by stage.

Usage (PowerShell, from D:\\BSL_Research_Project):
    .\\bsl_env\\Scripts\\python.exe run_preprocessing.py                 # all stages
    .\\bsl_env\\Scripts\\python.exe run_preprocessing.py --from 05       # resume from a stage
    .\\bsl_env\\Scripts\\python.exe run_preprocessing.py --only 04       # one stage

Every stage is idempotent: completed outputs are detected and skipped (download, extraction, inventory, master H5)
or rebuilt deterministically from immutable inputs (reports, splits, figures). Keypoint stages skip any valid NPZ,
so an interrupted run continues where it stopped. The original dataset is never modified.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
STAGES = [
    ("01", "01_download_and_extract.py", "Download + extract BdSLW60 clips"),
    ("02", "02_dataset_inventory.py", "Inventory, hashing, full decode check"),
    ("03", "03_cleaning_and_label_audit.py", "Cleaning, duplicate and label audit"),
    ("04", "04_extract_keypoints.py", "MediaPipe Holistic keypoint extraction"),
    ("05", "05_extraction_qc_and_temporal.py", "Extraction QC + temporal analysis"),
    ("06", "06_trim_audit_and_apply.py", "Trim-margin audit + 30-frame trim"),
    ("07", "07_normalization.py", "Shoulder reference audit + normalization"),
    ("08", "08_normalization_qc.py", "Normalization QC"),
    ("09", "09_build_master_h5.py", "Build master H5"),
    ("10", "10_h5_integrity_audit.py", "Master H5 integrity audit"),
    ("11", "11_split_dataset.py", "Signer-independent split"),
    ("12", "12_dataset_statistics.py", "Dataset statistics"),
    ("13", "13_visualizations.py", "Before/after visualizations"),
    ("14", "14_research_report.py", "Research report (.docx)"),
]

ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="start", default="01")
ap.add_argument("--only")
ap.add_argument("--to", default="14")
args, extra = ap.parse_known_args()

for code, script, desc in STAGES:
    if args.only and code != args.only:
        continue
    if not args.only and not (args.start <= code <= args.to):
        continue
    print(f"\n=== Stage {code}: {desc} ===", flush=True)
    t0 = time.time()
    rc = subprocess.call([sys.executable, str(SCRIPTS / script), *extra], cwd=SCRIPTS)
    print(f"=== Stage {code} finished in {time.time() - t0:.1f}s (exit {rc}) ===", flush=True)
    if rc != 0:
        sys.exit(f"Stage {code} failed; fix the problem and rerun with --from {code}")
