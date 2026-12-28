# BSL (BdSLW60) preprocessing with the PSL methodology

**BSL here means Bangla Sign Language (Bangladesh).** The dataset is BdSLW60. It is not British Sign Language.

This project applies the preprocessing methodology documented in `psl.docx` (Pakistan Sign Language project) to the BdSLW60 word-level video clips. Only the methodology is transferred: no PSL sign, gloss or label is mapped to BdSL.

## Sign production models: results

Five sign language production models were trained on the preprocessed data and scored against clips of three signers whose videos were not used for training. The best trained model, **GNN-LSTM, reaches 97.9% back-translation accuracy** (real clips: 93.1%). **The mean training pose of each sign reaches 100% without any training**, so this score does not show an advantage of the model. These are development results: the test signers influenced one design decision and were scored more than once.

| Model | Accuracy (BT-B top-1) | Parameters | Training time |
|---|---|---|---|
| **GNN-LSTM** | **97.9%** | 0.86 M | 3.4 h |
| GCDM (diffusion) | 75.1% | 0.67 M | 1.9 h |
| GCDM + MiniLM | 57.3% | 0.73 M | 1.3 h |
| GCDM + CLIP | 53.8% | 0.75 M | 1.5 h |
| SignLLM-style Transformer (corrected rollout; originally 45.5%) | 53.3% | 0.64 M | 4.6 h |
| *Class mean of the training clips* | *100%* | *0* | *none* |

All tables (data split, model parameters, training settings and losses, test metrics, per-sign and per-signer accuracy, recognizers) are in [MODEL_RESULTS.md](MODEL_RESULTS.md). The code is in [training/](training/).

## Dataset

| | |
|---|---|
| Source | Kaggle `hasaniut/bdslw60videoclips`, version 2: the authors' per-repetition clips, frame rate corrected to 30 FPS. The parent dataset is `hasaniut/bdslw60` (full-length session videos plus the word list PDF). |
| Content | 60 Bangla sign words, about 9,300 clips, 18 signers |
| License | CC BY-NC-ND 4.0. Non-commercial research use only. Do not redistribute derived files. |

## Methodology (same as PSL)

1. **Raw data is read-only.** `original_dataset/` holds the archive exactly as downloaded, with `SHA256SUMS.txt`. Every later step writes to a new folder.
2. **Inventory.** Each clip is fully decoded, and the pipeline records its SHA-256, FPS, resolution and frame count.
3. **Cleaning.** Labels come from the leaf folder name. Exact SHA-256 duplicates are reduced to one copy. Cross-label duplicates and filename/folder conflicts are logged for manual review. Nothing is deleted.
4. **Keypoint extraction.** Uses the MediaPipe Tasks `HolisticLandmarker` in VIDEO mode with the same `.task` model (checked by SHA-256) and all confidence thresholds at 0.5. Every frame is processed at native resolution. Each video gets a fresh landmarker. A missing component is stored as zeros and flagged in the detection mask.
5. **QC.** Checks shapes, NaN/Inf values, the frame count against the decoded count, timestamps, and mask/zero consistency.
6. **Trimming.** Keeps 30 frames before the first detected hand and 30 frames after the last one. The margin is also audited from 0 to 30 frames.
7. **No interpolation or smoothing** of hand landmarks. PSL rejected these after visual validation.
8. **Normalization.** Each frame is centred on its shoulder midpoint. Coordinates are divided by the sequence-median shoulder width in pixels.
9. **Master H5.** Sequences keep their variable length, and an integrity audit runs against the NPZ sources.
10. **Signer-independent split (70/15/15).** Each signer appears in exactly one split. PSL could not be split this way (it had one sample per gloss), but BdSLW60 can.

`documentation/PSL_Preprocessing_Methodology_Analysis.docx` describes the reference methodology. `reports/BSL_Preprocessing_Research_Report.docx` contains the results.

## Running

From PowerShell in `D:\BSL_Research_Project`:

```powershell
.\bsl_env\Scripts\python.exe run_preprocessing.py            # all stages 01-14
.\bsl_env\Scripts\python.exe run_preprocessing.py --from 05  # resume from a stage
.\bsl_env\Scripts\python.exe run_preprocessing.py --only 13  # one stage
.\bsl_env\Scripts\python.exe scripts\00_verify_against_psl.py   # re-check equivalence with PSL code
```

The pipeline is safe to re-run:

- The download, extraction, inventory and master H5 stages are skipped when their output already exists.
- Keypoint stages skip any NPZ that is already valid, so an interrupted extraction resumes where it stopped.
- Reports, splits and figures are rebuilt deterministically.

Processing runs on the CPU with parallel worker processes. This machine has no CUDA GPU, and MediaPipe's GPU delegate is not available on Windows. Settings are in `configuration/preprocessing_config.yaml`.

## Folders

| Folder | Content |
|---|---|
| `original_dataset/` | Downloaded archive, `BdSLW60.pdf`, Kaggle metadata, `SHA256SUMS.txt`. Never modified. |
| `extracted_dataset/` | Unzipped clips (`<gloss>/U<signer>W<word>F_trial_<n>_<L|R>.mp4`). Treated as read-only. |
| `annotations/` | `inventory.csv`, `sample_index.csv`, `label_map.csv`, `splits.csv` |
| `keypoints/` | NPZ per sample: `clean_extraction_raw`, `clean_extraction_trimmed_30`, `clean_extraction_normalized_shoulder` |
| `preprocessed_dataset/` | `bsl_preprocessed_master.h5` |
| `train/`, `validation/`, `test/` | `bsl_<split>.h5` and `<split>_index.csv` |
| `extracted_frames/` | Sample original frames used in the visual checks. Not published, because they show the signers. |
| `visualizations/` | Statistics charts. The before/after figures and trim review sheets show the signers and are not published. |
| `reports/` | QC/audit JSON and CSV files, plus the research report (not published, because it contains images of the signers) |
| `logs/` | `pipeline.log`, `cleaning_log.csv`, `extraction_log.csv` |
| `scripts/` | Pipeline stages 00-14 and `common.py` |
| `models/` | `holistic_landmarker.task` (the same file the PSL project used) |

## H5 layout

`/samples/<sample_id>/` contains:

- `pose [T,33,3]`
- `pose_visibility [T,33]`
- `face [T,478,3]`
- `left_hand [T,21,3]` and `right_hand [T,21,3]`
- `detection_mask [T,4]`, in the order pose, face, left, right
- `frame_index`, `timestamp_ms`, `source_frame_index`, `source_timestamp_ms`
- `normalization_reference_direct_mask`

Attributes: `gloss`, `label_id`, `signer`, `trial`, `dominant_hand`, and trim and source metadata.

Root datasets: `/index` and `/labels`.

## Loading for training

```python
import h5py, numpy as np
with h5py.File(r"D:\BSL_Research_Project\train\bsl_train.h5") as f:
    for sid, g in f["samples"].items():
        x = np.concatenate([g["pose"][()][:, :, :3].reshape(len(g["pose"]), -1),
                            g["left_hand"][()].reshape(-1, 63), g["right_hand"][()].reshape(-1, 63)], axis=1)
        mask = g["detection_mask"][()]
        y = int(g.attrs["label_id"])
```

Before you train:

- Build fixed-length or padded inputs inside your training code. Do not change the master H5.
- Pass the detection mask to the model.
- Use only meaning-preserving augmentation, in training only. A horizontal flip must also swap the left and right hand arrays.
- Keep the test split for one final evaluation. The generators in `training/` did not follow this rule (see [MODEL_RESULTS.md](MODEL_RESULTS.md)).
