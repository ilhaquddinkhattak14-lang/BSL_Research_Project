# BSL sign production: the five G2 PSL models on BdSLW60

This folder trains the five sign-language-production models from the G2 PSL 35K work on the BSL (BdSLW60) data, and compares them on one test set.

| Key | Model | Source paper |
|---|---|---|
| `gcdm` | GCDM, gloss-conditioned diffusion | Tang et al., ACM TOMM 2025 |
| `gcdm_minilm` | GCDM + MiniLM (frozen all-MiniLM-L6-v2 text condition) | Wang et al., NeurIPS 2020 |
| `gcdm_clip` | GCDM + CLIP (frozen ViT-B/32 text condition) | Radford et al., ICML 2021 |
| `gnn_lstm` | GNN-LSTM, inspired by Neural Sign Actors | Baltatzis et al., CVPR 2024 |
| `signllm` | Autoregressive Transformer, inspired by SignLLM | Fang et al., ICCVW 2025 |

## Same training for every model

All five models use identical settings, taken from the PSL training code (`psl_rerun/training`):

- **Features:** 271 values per frame, 64 frames per clip.
- **Augmentation:** the PSL settings.
- **Optimiser:** AdamW, learning rate 4e-4, batch size 64, 10-epoch warm-up then cosine decay, gradient clipping at 1.0.
- **Length:** 126 epochs. That is the same number of training samples the PSL diffusion run saw.
- **Diffusion models:** DDIM sampling with 50 steps and classifier-free guidance 2.0.

Left-dominant clips are mirrored to right-dominant in every split.

## How the models are evaluated

Evaluation uses the test split, which contains three signers who never appear in training.

- **Back-translation accuracy (top-1 and top-5).** This is the main score. A BiGRU recognizer (the best model from the PSL training) is trained on real BSL clips, then reads each generated sequence. The score is how often it recognises the intended sign.
- **DTW-MJE.** Mean joint error after dynamic time warping, reported for all joints and for the hands only.
- **FID.** Measured in the recognizer's feature space.
- **Diversity.** How different two generated sequences of the same sign are.

## Running

From `D:\BSL_Research_Project\training`:

```powershell
..\train_env\Scripts\python.exe run_all.py --smoke     # 5-minute pipeline test (outputs_smoke\)
..\train_env\Scripts\python.exe run_all.py             # full run, about 10 h on the CPU (outputs\)
..\train_env\Scripts\python.exe run_all.py --only gcdm,signllm
```

The run can be resumed. If it is interrupted, run the same command again and it continues from the last checkpoint, which is saved after every epoch. A finished model is not retrained. To retrain one, delete its folder under `outputs\checkpoints\` along with `outputs\generated\<model>.npz` and `outputs\results\<model>.json`.

## Outputs

| Path | Contents |
|---|---|
| `outputs\reports\comparison_report.md` | Comparison table, best model, notes |
| `outputs\results\*.json`, `comparison.csv` | All metrics, per-sign accuracy, training curves |
| `outputs\reports\figures\` | Skeleton frames of real and generated signs |
| `outputs\checkpoints\` | Model weights (not in git) |
| `outputs\generated\` | Generated test sequences (not in git) |
| `outputs\logs\run_all.log` | Full log |

## Environment

`..\train_env` uses Python 3.12.10, PyTorch 2.15 (CPU), transformers and sentence-transformers. On first use it downloads the text encoders from Hugging Face: MiniLM (about 90 MB) and CLIP (about 600 MB).
