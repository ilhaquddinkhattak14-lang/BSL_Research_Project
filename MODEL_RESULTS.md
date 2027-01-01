# Model training results: sign language production on BdSLW60

Five sign language production (SLP) models were trained to generate Bangla Sign Language poses from a sign label, and compared with clips of three signers whose videos were not used for training. Every number below comes from the result files in [`training/outputs/results/`](training/outputs/results/).

> **Correction, 28 December 2026.** Earlier versions of this file said that nothing was tuned on the test signers and that they were used once. That was wrong. The noise-prediction run was scored on the test signers on 13 December 2026, and that score led to the change of diffusion target; pilot checkpoints and the later tests below were also scored on them. **All results are therefore development results, not an independent test.** A class-mean baseline without any training scores as well as the best model (section 13).

| | |
|---|---|
| **Best trained model** | **GNN-LSTM**: 97.9% back-translation accuracy (95% CI [93.7, 100.0]). The mean training pose of each sign, without training, reaches 100% |
| Real test videos, same recognizer | 93.1% |
| Chance level | 1.7% (1 in 60) |
| Run finished | 2026-12-14 05:01, CPU only (Intel i7-8550U, 4 threads) |

**How to read "accuracy".** A generator cannot be scored like a classifier, so a sign *recognizer* (trained only on real videos) watches each generated sequence and names the sign. Accuracy (back-translation, BT) is how often it names the intended sign. BT-B is the stronger recognizer and the main score; BT-A is the original PSL BiGRU recognizer.

## 1. Dataset and split

| Split | Signers | Clips | Use |
|---|---|---|---|
| Train | U1, U2, U3, U6, U8, U9, U10, U11, U13, U14, U16, U17 (12) | 6,510 | Training all models |
| Validation | U5, U12, U18 (3) | 1,396 | Model and evaluator selection; 19 clips of U18 are outliers (section 14) |
| Test | U4, U7, U15 (3) | 1,399 | Development results; scored more than once and used in one design decision |
| **Total** | **18** | **9,305** | 9,307 videos, 2 exact duplicates removed (SHA-256) |

| Item | Value |
|---|---|
| Dataset | BdSLW60, 60 Bangla sign words, 30 fps (CC BY-NC-ND 4.0) |
| Landmarks | MediaPipe Holistic: 7 upper-body pose + 40 lip/eyebrow + 2 × 21 hand points = 89 joints |
| Values per frame | 89 joints × 3 (x, y, z) + 4 detection flags (pose, face, left hand, right hand) = 271 |
| Frames per sign | 64 (nearest-frame resampling) |
| Normalisation | Centred on the shoulder midpoint, scaled by the median shoulder width, standardised per value |
| Handedness | Left-handed clips mirrored to right-handed in every split |

## 2. Models and parameters

| Model | Key | Inspired by | Type | Architecture | Input condition | Trainable parameters | Training objective |
|---|---|---|---|---|---|---|---|
| **GNN-LSTM** | `gnn_lstm` | Neural Sign Actors (Baltatzis et al., CVPR 2024) | Deterministic regression | Sign embedding (128) + time code → 2-layer LSTM (192) → per-joint features (16) → 2 residual graph-convolution layers over the skeleton | Sign label (gloss ID) | 861,879 | Masked MSE on coordinates + BCE on detection flags |
| **GCDM** | `gcdm` | Gloss-conditioned diffusion (Tang et al., ACM TOMM 2025) | Diffusion (stochastic) | Transformer denoiser: width 128, 4 layers, 4 heads, feed-forward 256 | Sign label (gloss ID) | 673,551 | MSE on the clean pose (x0 prediction) |
| **GCDM + MiniLM** | `gcdm_minilm` | GCDM + MiniLM (Wang et al., NeurIPS 2020) | Diffusion (stochastic) | Same denoiser as GCDM | Frozen all-MiniLM-L6-v2 embedding of the English meaning | 731,663 | MSE on the clean pose (x0 prediction) |
| **GCDM + CLIP** | `gcdm_clip` | GCDM + CLIP (Radford et al., ICML 2021) | Diffusion (stochastic) | Same denoiser as GCDM | Frozen CLIP ViT-B/32 text embedding of the English meaning | 748,047 | MSE on the clean pose (x0 prediction) |
| **SignLLM-style Transformer** | `signllm` | SignLLM (Fang et al.) | Autoregressive (deterministic) | Causal Transformer: width 128, 4 layers, 4 heads, feed-forward 256; sign token as prompt, one frame per step | Sign label (gloss ID) | 640,527 | Masked MSE + BCE, teacher forcing with input noise 0.1 |

Parameter counts exclude the frozen text encoders (their embeddings are computed once).

### Model-specific settings

| Setting | GCDM / + MiniLM / + CLIP | GNN-LSTM | SignLLM-style |
|---|---|---|---|
| Hidden width | 128 | 192 (LSTM), 128 (condition), 16 per joint | 128 |
| Layers | 4 Transformer layers | 2 LSTM + 2 graph-conv | 4 Transformer layers |
| Attention heads | 4 | – | 4 |
| Dropout | – (label dropout 0.1 for guidance) | 0.1 | 0.1 |
| Diffusion steps (train / sample) | 1,000 cosine / 50 DDIM | – | – |
| Classifier-free guidance | 2.0 | – | – |
| Outputs per sign | Different every time | One fixed sequence | One fixed sequence |

## 3. Training settings (identical for all five models)

| Setting | Value |
|---|---|
| Epochs | 126 (same number of training samples as the PSL diffusion run: 820,260) |
| Batch size | 64 |
| Optimiser | AdamW, learning rate 4 × 10⁻⁴, weight decay 0 |
| Schedule | 10-epoch linear warm-up, then cosine decay |
| Gradient clipping | 1.0 |
| Augmentation (training only) | rotation ±15°, scale 0.9–1.1, shift 0.1, speed 0.8–1.2, noise 0.01, frame drop ≤ 10% |
| Validation | every 5 epochs on 512 validation clips |
| Random seed | 0 (one run per model) |
| Hardware | CPU only, Intel i7-8550U, 4 threads |

### Training time and loss

| Model | Training time | Train loss, epoch 1 | Train loss, epoch 126 | Validation loss, epoch 126 | Best validation loss (epoch) |
|---|---|---|---|---|---|
| GNN-LSTM | 3.40 h | 3.145 | 2.217 | 1.850 | 1.812 (25) |
| GCDM | 1.85 h | 2.038 | 0.154 | 0.399 | 0.398 (115) |
| GCDM + MiniLM | 1.31 h | 1.899 | 0.146 | 0.382 | 0.382 (115) |
| GCDM + CLIP | 1.52 h | 1.887 | 0.146 | 0.384 | 0.384 (120) |
| SignLLM-style Transformer | 4.63 h | 2.823 | 0.705 | 0.545 | 0.541 (70) |
| **Total** | **12.7 h** | | | | |

Each model family has its own loss, so losses can be compared within a row, not between rows. The SignLLM-style validation loss is measured with teacher forcing (the real previous frame is given).

### Loss during training

| Model | Train, ep 1 | Train, ep 25 | Train, ep 50 | Train, ep 75 | Train, ep 100 | Train, ep 126 |
|---|---|---|---|---|---|---|
| GNN-LSTM | 3.145 | 2.248 | 2.213 | 2.241 | 2.224 | 2.217 |
| GCDM | 2.038 | 0.207 | 0.178 | 0.172 | 0.160 | 0.154 |
| GCDM + MiniLM | 1.899 | 0.190 | 0.169 | 0.164 | 0.151 | 0.146 |
| GCDM + CLIP | 1.887 | 0.190 | 0.169 | 0.164 | 0.151 | 0.146 |
| SignLLM-style Transformer | 2.823 | 0.730 | 0.715 | 0.709 | 0.705 | 0.705 |

| Model | Val, ep 5 | Val, ep 25 | Val, ep 50 | Val, ep 75 | Val, ep 100 | Val, ep 126 |
|---|---|---|---|---|---|---|
| GNN-LSTM | 1.840 | 1.812 | 1.844 | 1.852 | 1.855 | 1.850 |
| GCDM | 1.073 | 0.462 | 0.424 | 0.405 | 0.402 | 0.399 |
| GCDM + MiniLM | 1.036 | 0.437 | 0.408 | 0.390 | 0.385 | 0.382 |
| GCDM + CLIP | 1.062 | 0.437 | 0.408 | 0.392 | 0.387 | 0.384 |
| SignLLM-style Transformer | 0.913 | 0.583 | 0.548 | 0.542 | 0.544 | 0.545 |

## 4. Development results (3 signers not used for training, 1,399 clips, seed 0)

The SignLLM-style row uses the original rollout, which contained an error. The corrected score is 53.3% (section 13).

| Rank | Model | BT-B top-1 [95% CI] | BT-B top-5 | BT-A top-1 [95% CI] | BT-A top-5 | DTW-MJE all ↓ | DTW-MJE hands ↓ | FID ↓ | Diversity | Right hand shown | Left hand shown |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **GNN-LSTM** | 97.9% [93.7, 100.0] | 100.0% | 100.0% [100.0, 100.0] | 100.0% | 0.123 | 0.136 | 7.45 | 0.000 | 96.7% | 43.8% |
| 2 | GCDM | 75.1% [66.9, 82.8] | 94.0% | 86.5% [80.6, 91.9] | 97.9% | 0.200 | 0.193 | 7.67 | 0.187 | 75.6% | 40.0% |
| 3 | GCDM + MiniLM | 57.3% [48.3, 65.9] | 83.6% | 70.8% [62.8, 78.4] | 92.1% | 0.207 | 0.224 | 8.13 | 0.191 | 76.8% | 42.9% |
| 4 | GCDM + CLIP | 53.8% [44.8, 62.4] | 82.6% | 66.7% [58.0, 74.9] | 89.5% | 0.208 | 0.224 | 8.32 | 0.192 | 72.6% | 44.0% |
| 5 | SignLLM-style Transformer | 45.5% [31.9, 58.2] | 73.0% | 50.0% [37.1, 63.0] | 76.1% | 0.195 | 0.203 | 18.22 | 0.000 | 96.9% | 44.4% |
| – | *Real test videos (reference)* | 93.1% [89.6, 96.0] | 98.5% | 84.9% | 94.1% | 0.176* | 0.185* | 3.83** | 0.104 | 65.3% | 31.1% |

| Metric | Meaning |
|---|---|
| BT-B / BT-A top-1 | Share of generated sequences the recognizer names correctly (top-5: correct sign among its 5 best guesses). Higher is better. |
| 95% CI | Bootstrap over signs, 5,000 resamples |
| DTW-MJE | Average joint position error after time alignment, in shoulder widths. Lower is better. |
| FID | Distance between generated and real feature distributions. Lower is better. |
| Diversity | Average difference between two generated sequences of the same sign. 0 = always the same output. Real signers: 0.104. |
| Hand shown | Share of frames in which the model marks the hand as visible |

\* Real-to-real: a test clip against a training clip of the same sign by another signer. \*\* Real validation clips against real test clips.

- **GNN-LSTM vs GCDM:** the BT-B difference is 22.9 points, 95% CI [13.6, 32.2], so the difference is not explained by the choice of signs. GNN-LSTM is not better than the class mean (section 13).
- **GNN-LSTM above real videos (97.9% vs 93.1%)** does not mean it signs better than people: it produces one clean, average sequence per sign (diversity 0), which is easy to recognise. Real people sign with variation.
- The ranking is the same under both recognizers.

## 5. Signs each model gets wrong (BT-B)

| Model | Signs below 50% | Signs at 0% | Weakest signs |
|---|---|---|---|
| GNN-LSTM | 1 / 60 | 1 | Bandage 0% |
| GCDM | 14 / 60 | 1 | AIDS 0%, Twin baby 5%, Television 5%, Toothpaste 14%, Daughter 20% |
| GCDM + MiniLM | 26 / 60 | 3 | Father 0%, Rice 0%, Twin baby 0%, AIDS 3%, Shoe 4% |
| GCDM + CLIP | 26 / 60 | 3 | AIDS 0%, Twin baby 0%, Mother 0%, Rice 4%, Shoe 4% |
| SignLLM-style Transformer | 34 / 60 | 34 | Apple 0%, Air conditioner 0%, AIDS 0%, Pineapple 0%, Audio cassette 0% |
| *Real test videos* | – | – | Sister 45%, Apartment 46%, Cream 56%, Grandmother 64%, Biscuits 73% |

GNN-LSTM and the SignLLM-style model are deterministic: all test clips of a sign get the same output, so each sign scores either 0% or 100%.

## 6. Real test videos by signer (BT-B recognizer)

| Test signer | Clips | Top-1 | Top-5 | Frames with a hand detected |
|---|---|---|---|---|
| U4 | 637 | 91.5% | 98.6% | 61.1% |
| U7 | 107 | 88.8% | 98.1% | 96.7% |
| U15 | 655 | 95.3% | 98.5% | 80.8% |
| **All** | **1,399** | **93.1%** | **98.5%** | |

## 7. The recognizers used to score the models

Both recognizers were trained on real videos only, and no test signer was in their training data.

| Recognizer | Used for | Architecture | Parameters | Trained on | Epochs | Validation top-1 | Training time |
|---|---|---|---|---|---|---|---|
| BiGRU (PSL experiment A) | BT-A | Linear 271→128, 2-layer bidirectional GRU (128), mean pooling, classifier | 545,340 | 12 training signers | 50 (best at 48) | 69.1% | 0.55 h |
| Ensemble: GRU + Transformer, hand dropout | BT-B (main score) | Average of the two members below, on hand-shape, hand-position and velocity features | 1,154,168 | 12 training + 3 validation signers | 40 per member | 78.1% (ensemble, chosen on validation before retraining) | 1.21 h + 2.53 h |

### Recognizer selection study (validation signers only)

| Variant | Features | Model | Hand dropout | Parameters | Epochs | Best val top-1 | Best val top-5 | Best epoch | Time |
|---|---|---|---|---|---|---|---|---|---|
| `hands_gru` | hands | GRU | no | 547,004 | 40 | 74.2% | 85.1% | 28 | 49 min |
| `hands_face_gru` | hands + face | GRU | no | 557,244 | 40 | 73.0% | 83.9% | 22 | 51 min |
| `hands_gru_drop` (chosen) | hands | GRU | yes | 547,004 | 40 | 76.2% | 87.5% | 30 | 58 min |
| `hands_tf_drop` (chosen) | hands | Transformer | yes | 607,164 | 40 | 76.1% | 85.8% | 36 | 109 min |
| **Ensemble of the two chosen** | | | | | | **78.1%** | | | |

## 8. Diffusion: noise prediction vs clean-pose prediction

GCDM was first trained with the original PSL recipe (predict the noise, "ε"). It failed completely, so the three diffusion models predict the clean pose ("x0") instead. Everything else is unchanged.

| GCDM target | BT-A top-1 | BT-A top-5 | DTW-MJE all | FID | Final train loss | Training time |
|---|---|---|---|---|---|---|
| ε, noise (PSL recipe) | 1.7% | 8.4% | 0.855 | 26.27 | 0.570 | 1.78 h |
| **x0, clean pose (used)** | **86.5%** | **97.9%** | **0.200** | **7.67** | 0.154 | 1.85 h |

Why the ε loss gets stuck: the denoiser is 128 wide but each frame has 271 values, so it cannot represent 143 of the 271 noise directions. This explains the loss, but not by itself the failed samples (section 14). The loss cannot fall below 143/271 ≈ 0.53, and the observed floor was 0.54. Clean poses fit easily: 64 directions explain 99.9% of their variance.

## 9. Text conditioning (MiniLM, CLIP)

| Condition | BT-B top-1 | Change vs gloss ID | Mean similarity to the closest other meaning | Does similarity predict failures? (Spearman ρ, p) |
|---|---|---|---|---|
| Gloss ID (GCDM) | 75.1% | – | – | – |
| MiniLM text | 57.3% | -17.7 points | 0.50 | No (ρ = -0.02, p = 0.90) |
| CLIP text | 53.8% | -21.2 points | 0.87 | No (ρ = 0.14, p = 0.29) |

Text conditioning lowered accuracy, and signs with similar meanings were not the ones that failed, so the cause is still open. The two kinds of condition also differ in scale by a factor of about 14 (section 14), so this comparison does not show that pretrained text is worse.

## 10. Accuracy for every sign (BT-B top-1, %)

| # | Sign | Meaning | GNN-LSTM | GCDM | GCDM + MiniLM | GCDM + CLIP | SignLLM-style Transformer |
|---|---|---|---|---|---|---|---|
| 1 | baba | Father | 100 | 90 | 0 | 10 | 0 |
| 2 | attio | Relatives | 100 | 82 | 18 | 14 | 100 |
| 3 | bhai | Brother | 100 | 86 | 50 | 14 | 0 |
| 4 | bon | Sister | 100 | 32 | 18 | 9 | 0 |
| 5 | bou | Wife | 100 | 48 | 48 | 43 | 0 |
| 6 | chacha | Paternal uncle | 100 | 100 | 100 | 61 | 100 |
| 7 | chachi | Paternal aunt | 100 | 52 | 39 | 43 | 0 |
| 8 | dada | Grandfather | 100 | 100 | 100 | 43 | 100 |
| 9 | dadi | Grandmother | 100 | 100 | 91 | 95 | 0 |
| 10 | daeitto | Responsibility | 100 | 100 | 100 | 100 | 100 |
| 11 | debor | Husband's younger brother | 100 | 43 | 67 | 33 | 0 |
| 12 | dulavai | Sister's husband | 100 | 87 | 74 | 78 | 0 |
| 13 | konna | Daughter | 100 | 20 | 70 | 50 | 0 |
| 14 | maa | Mother | 100 | 95 | 14 | 0 | 0 |
| 15 | aam | Mango | 100 | 100 | 91 | 91 | 100 |
| 16 | alu | Potato | 100 | 100 | 100 | 100 | 100 |
| 17 | anaros | Pineapple | 100 | 96 | 87 | 87 | 0 |
| 18 | angur | Grapes | 100 | 89 | 100 | 95 | 100 |
| 19 | aaple | Apple | 100 | 94 | 89 | 83 | 0 |
| 20 | biscuts | Biscuits | 100 | 100 | 68 | 50 | 100 |
| 21 | boroi | Jujube | 100 | 77 | 32 | 23 | 0 |
| 22 | cake | Cake | 100 | 75 | 30 | 50 | 100 |
| 23 | cha | Tea | 100 | 95 | 86 | 95 | 100 |
| 24 | chal | Rice | 100 | 100 | 0 | 4 | 0 |
| 25 | chini | Sugar | 100 | 100 | 100 | 95 | 0 |
| 26 | chips | Chips | 100 | 26 | 13 | 9 | 0 |
| 27 | chocolate | Chocolate | 100 | 100 | 13 | 13 | 100 |
| 28 | dal | Lentils | 100 | 60 | 8 | 20 | 0 |
| 29 | bottam | Button | 100 | 100 | 95 | 100 | 0 |
| 30 | tupi | Cap | 100 | 24 | 55 | 52 | 0 |
| 31 | chadar | Shawl | 100 | 90 | 95 | 90 | 100 |
| 32 | chiruni | Comb | 100 | 90 | 40 | 70 | 0 |
| 33 | chosma | Spectacles | 100 | 90 | 90 | 76 | 100 |
| 34 | churi | Bangles | 100 | 100 | 70 | 75 | 100 |
| 35 | clip | Clip | 100 | 100 | 100 | 100 | 0 |
| 36 | cream | Cream | 100 | 61 | 28 | 33 | 0 |
| 37 | tattha | Data | 100 | 57 | 29 | 29 | 0 |
| 38 | denadar | Indebted | 100 | 29 | 19 | 24 | 0 |
| 39 | jomoj | Twin baby | 100 | 5 | 0 | 0 | 0 |
| 40 | juta | Shoe | 100 | 100 | 4 | 4 | 100 |
| 41 | toothpaste | Toothpaste | 100 | 14 | 10 | 5 | 0 |
| 42 | tshirt | T-shirt | 100 | 100 | 75 | 75 | 100 |
| 43 | tubelight | Tubelight | 100 | 32 | 32 | 55 | 100 |
| 44 | tv | Television | 100 | 5 | 20 | 5 | 0 |
| 45 | ac | Air conditioner | 100 | 100 | 90 | 75 | 0 |
| 46 | apartment | Apartment | 100 | 100 | 75 | 50 | 100 |
| 47 | audio cassette | Audio cassette | 100 | 52 | 5 | 10 | 0 |
| 48 | ayna | Mirror | 100 | 100 | 93 | 100 | 100 |
| 49 | balti | Water bucket | 100 | 33 | 29 | 38 | 0 |
| 50 | balu | Sand | 100 | 100 | 100 | 86 | 100 |
| 51 | aids | AIDS | 100 | 0 | 3 | 0 | 0 |
| 52 | baat | Arthritis | 100 | 91 | 82 | 94 | 100 |
| 53 | baandej | Bandage | 0 | 100 | 59 | 52 | 0 |
| 54 | capsule | Capsule | 100 | 61 | 68 | 65 | 100 |
| 55 | chikissha | Treatment | 100 | 29 | 32 | 46 | 0 |
| 56 | chokh utha | Conjunctivitis | 100 | 100 | 97 | 69 | 100 |
| 57 | dengue | Dengue | 100 | 85 | 48 | 67 | 0 |
| 58 | doctor | Doctor | 100 | 100 | 94 | 100 | 100 |
| 59 | dongson | Bite | 100 | 100 | 100 | 97 | 100 |
| 60 | durbol | Weak | 100 | 91 | 61 | 36 | 100 |

## 11. Files

| Path | Contents |
|---|---|
| `training/config.toml` | All settings used for the run |
| `training/run_all.py, training/slp/` | Training and evaluation code for the five models |
| `training/recognizer_study.py, training/train_final_recognizer.py` | Recognizer selection and final recognizer |
| `training/outputs/results/*.json` | Full metrics, per-sign accuracy and per-epoch loss for every model |
| `training/outputs/results/comparison.csv` | Main comparison as a spreadsheet |
| `training/outputs/results/reference.json` | Real-video reference and BT-A recognizer |
| `training/outputs/recognizer_study/` | Recognizer study results and log |
| `training/outputs_psl_recipe/` | The failed noise-prediction (ε) GCDM run |
| `training/outputs/reports/comparison_report.md` | Run report with sample skeleton figures |
| `training/outputs/reports/figures/` | Skeleton frames of real and generated signs |

Model weights, generated sequences and landmark files are not included: the dataset licence (CC BY-NC-ND 4.0) does not allow redistributing derived files, and they can be recreated with `training/run_all.py`.

## 12. Limitations

- Sections 4 to 10 use one training run (seed 0) per model and three test signers; small differences between the lower-ranked models may not be meaningful.
- Word level only (60 signs). Results are not comparable with the original papers, which use other datasets and metrics.
- Accuracy is automatic. No Deaf signers have rated the generated signing yet.
- The recognizers use the same MediaPipe landmarks as the generators, so they share their errors.

## 13. Baselines and later tests (28 December 2026)

Sources: [`training/outputs/baselines/`](training/outputs/baselines/) and [`training/outputs_seeds/`](training/outputs_seeds/). Each script states its protocol at the top.

| Sequence | BT-B top-1 | BT-A top-1 | DTW-MJE all | FID |
|---|---|---|---|---|
| Class mean of the training clips (no training) | 100.0% | 100.0% | 0.120 | 7.54 |
| Central training clip (no training)* | 100.0% | 100.0% | 0.139 | 6.36 |
| Random training clip (no training)* | 100.0% | 100.0% | 0.176 | 3.96 |
| GNN-LSTM | 97.9% | 100.0% | 0.123 | 7.45 |
| SignLLM-style, corrected rollout | 53.3% [40.3, 66.0] | 66.1% | 0.164 | 10.88 |

\* Optimistic: the recognizers were trained on these clips.

- **GNN-LSTM is close to the class mean** (0.015 shoulder widths on average; real training clips: 0.142). It shows no benefit over averaging.
- **Rollout error.** `ARTransformer.generate` feeds back unconstrained coordinates of absent joints. `run_fixes.py` and `run_seeds.py` contain the corrected rollout; the original function is kept so that the first results can be reproduced.
- **Averaging** the stored diffusion samples of each sign raises BT-B (GCDM 75.1 to 83.6%) and lowers DTW-MJE (0.200 to 0.155) but worsens FID (7.67 to 11.26).
- **Guidance** selected on validation labels (3 for GCDM, 2.5 for the text variants) changes BT-B by +0.9, +3.9 and +1.1 points and worsens DTW-MJE and FID.
- **Noise prediction** stays at chance when sampling starts at t = 980, 950 or 900 instead of 999.

### Three training seeds

Mean ± standard deviation over seeds 0, 1 and 2. Interval: 95% bootstrap over signs, for the seed mean. Source: `training/outputs_seeds/seeds_stats.json`.

| Model | BT-B, seeds 0 / 1 / 2 | BT-B mean [95% interval] | BT-A mean | DTW-MJE all | FID |
|---|---|---|---|---|---|
| GNN-LSTM | 97.9 / 97.9 / 97.9 | 97.9 ± 0.0 [93.7, 100.0] | 100.0 ± 0.0 | 0.123 ± 0.000 | 7.45 ± 0.00 |
| GCDM | 75.1 / 75.1 / 75.8 | 75.3 ± 0.5 [67.4, 82.7] | 85.5 ± 1.1 | 0.201 ± 0.002 | 7.65 ± 0.02 |
| GCDM + MiniLM | 57.3 / 56.7 / 56.1 | 56.7 ± 0.6 [47.8, 65.3] | 70.6 ± 1.7 | 0.208 ± 0.002 | 8.10 ± 0.19 |
| GCDM + CLIP | 53.8 / 50.6 / 50.3 | 51.6 ± 1.9 [42.7, 60.2] | 65.8 ± 1.5 | 0.209 ± 0.002 | 8.11 ± 0.25 |
| SignLLM-style, corrected rollout | 53.3 / 62.6 / 56.7 | 57.5 ± 4.7 [48.0, 66.6] | 69.6 ± 4.1 | 0.162 ± 0.002 | 11.45 ± 0.93 |
| SignLLM-style, original rollout | 45.5 / 52.2 / 45.2 | 47.6 ± 3.9 [37.0, 58.0] | 52.6 ± 2.8 | 0.198 ± 0.018 | 17.10 ± 1.54 |

- GNN-LSTM is first and GCDM second in every seed. GCDM + MiniLM is ahead of GCDM + CLIP by 5.1 points [2.1, 8.7] and in every seed.
- The SignLLM-style model varies most between seeds and cannot be separated from the text-conditioned variants.
- Averaging the samples raises BT-B in every seed: by 7.7 [1.3, 14.0], 10.2 [3.8, 16.5] and 7.4 [1.1, 13.6] points (`training/outputs_seeds/seed_averaging.json`).

## 14. Checks after internal reviews (28 and 29 December 2026)

**Recognizer without shared signers (BT-C).** Same design as BT-B, trained only on the six signers no generator has seen (U4, U5, U7, U12, U15, U18; 2,795 clips). It reads 82.7% of the 6,510 real clips of the other 12 signers. Source: `training/run_disjoint_recognizer.py`, `training/outputs_disjoint/`.

| System | BT-C top-1 [95% interval] |
|---|---|
| Class mean (no training) | 96.6 [91.4, 100.0] |
| Central training clip | 90.4 [82.1, 97.0] |
| Random training clip (20 draws) | 83.7 [79.7, 87.2] |
| GNN-LSTM | 91.5 [83.5, 98.3] |
| GCDM | 67.7 [59.5, 75.7] |
| GCDM + MiniLM | 51.9 [43.6, 59.8] |
| GCDM + CLIP | 45.7 [37.2, 53.9] |
| SignLLM-style, corrected rollout | 49.2 [38.6, 59.7] |
| SignLLM-style, original rollout | 45.0 [34.1, 56.2] |

**Why averaging helps.** BT-B top-1 in %, means over three seeds. Source: `training/run_averaging_control.py`, `training/outputs/baselines/averaging_control.json`; the same test with BT-C is in `training/outputs_disjoint/`.

| Model | Samples | Averaged | One sample repeated | Smoothed over time |
|---|---|---|---|---|
| GCDM | 75.3 | 83.1 | 76.0 | 77.4 |
| GCDM + MiniLM | 56.7 | 66.9 | 55.0 | 55.5 |
| GCDM + CLIP | 51.6 | 58.9 | 50.5 | 50.5 |

- Removing variation alone hardly changes BT-B but worsens FID (GCDM 7.65 to 11.48). FID reacts to lost variation within one model, yet systems without any variation score as well as varied models.
- **Rollout of the SignLLM-style model:** the gain comes from setting the coordinates of absent joints to zero (61.8%), not from thresholding the flags (45.2%); both together give 57.5%. Under BT-C the gain of the corrected rollout is only 4.2 points [-3.2, 11.8].
- **Outliers:** in 19 validation clips of U18 (signs AIDS and Arthritis) the shoulders are detected unreliably. They dominate the validation losses in section 3. No training or test clip is affected.
- **Condition scale:** learned sign codes have a mean norm of about 11, projected text embeddings about 0.75.
- Sources of the last three points: `training/run_review_checks.py`, `training/outputs/baselines/review_checks.json`.

**Hand presence when samples are averaged.** Averaging also changes how often the hands are marked present. The presence flags were therefore exchanged between single samples and averages. BT-B top-1 in %, means over three seeds. The dominant hand is present in 65.3% of real test frames. Source: `training/run_averaging_flags.py`, `training/run_smoothed_hands.py`, `training/outputs/baselines/averaging_flags.json`, `smoothed_hands.json`.

| Model | Dominant hand present, samples / averaged (%) | Samples | Averaged | Averaged, flags of the samples | Samples, flags of the average |
|---|---|---|---|---|---|
| GCDM | 72.4 / 76.3 | 75.3 | 83.1 | 85.3 | 73.7 |
| GCDM + MiniLM | 74.6 / 79.2 | 56.7 | 66.9 | 67.3 | 56.3 |
| GCDM + CLIP | 71.9 / 76.7 | 51.5 | 58.9 | 59.9 | 52.1 |

The value 51.5 for GCDM + CLIP differs from 51.6 in section 13 because two clips of seed 2 are read differently when the stored sequences are scored again (50.18% instead of 50.32%).

**Prediction target and network width.** One seed, reduced budget (32 epochs), validation labels only; BT-B was trained on the validation signers, so BT-A is the main score. Top-1 in %. Compare the rows only with each other. Source: `training/run_width.py`, `training/run_width_check.py`, `training/outputs_width/`.

| Variant | Parameters | BT-A | BT-B |
|---|---|---|---|
| Noise, width 128 | 0.67 M | 2.0 | 1.9 |
| Clean pose, width 128 | 0.67 M | 64.3 | 59.2 |
| Noise, width 128, skip path | 0.71 M | 22.2 | 4.7 |
| Noise, width 288 | 3.08 M | 8.5 | 2.9 |
| Clean pose, width 288 | 3.08 M | 79.4 | 74.7 |

**Text conditions at equal scale.** Seed 0, test labels, top-1 in % with 95% intervals over signs. "Normalized" means that the text condition has the norm of the learned sign codes. Source: `training/run_text_scale.py`, `training/run_text_scale_ci.py`, `training/run_text_scale_share.py`, `training/outputs_textscale/`.

| Condition | BT-B | BT-C |
|---|---|---|
| GCDM (learned codes) | 75.1 [66.9, 82.8] | 67.3 [59.0, 75.4] |
| MiniLM, original | 57.3 [48.3, 65.9] | 52.5 [44.1, 60.5] |
| MiniLM, normalized | 68.1 [59.3, 76.3] | 61.0 [52.2, 69.2] |
| CLIP, original | 53.8 [44.8, 62.4] | 47.7 [38.8, 56.4] |
| CLIP, normalized | 66.4 [58.3, 74.0] | 59.8 [51.0, 68.0] |
| Fixed random vectors | 57.8 [48.9, 66.5] | 54.9 [46.9, 62.5] |

- Normalizing closes about 60% of the BT-B gap to the learned codes: 0.61 [0.38, 0.92] for MiniLM and 0.59 [0.39, 0.84] for CLIP. A gap of 6.9 and 8.6 points remains.

**Recognizers without the 19 outlier clips.** BT-B and BT-C were trained with the 19 clips of U18 named above. Both were trained once more without them, with the same settings and seeds, and scored on the same stored sequences. No generator was trained again. The protocol was fixed before the new scores were known, but after the scores above were known. Top-1 in %, means over three seeds, 95% intervals over signs. Source: `training/run_recognizers_no_outliers.py`, `training/run_no_outliers_rollout.py`, `training/run_no_outliers_controls.py`, `training/outputs_no_outliers/`.

| System | BT-B, all clips | BT-B, without | BT-C, all clips | BT-C, without |
|---|---|---|---|---|
| Class mean (no training) | 100.0 [100.0, 100.0] | 97.9 [93.7, 100.0] | 96.6 [91.4, 100.0] | 98.4 [94.9, 100.0] |
| Central training clip | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] | 90.4 [82.1, 97.0] | 95.6 [90.0, 100.0] |
| GNN-LSTM | 97.9 [93.7, 100.0] | 96.9 [92.0, 100.0] | 91.5 [83.5, 98.3] | 93.8 [87.2, 99.0] |
| GCDM | 75.3 [67.5, 82.7] | 76.3 [68.6, 83.5] | 67.7 [59.5, 75.7] | 68.8 [60.4, 76.9] |
| GCDM, averaged | 83.1 [74.3, 90.5] | 85.7 [78.1, 92.1] | 82.4 [73.3, 90.2] | 77.1 [67.2, 86.3] |
| GCDM + MiniLM | 56.7 [47.8, 65.3] | 58.8 [50.0, 67.1] | 51.9 [43.6, 59.8] | 51.3 [43.0, 59.2] |
| GCDM + MiniLM, averaged | 66.9 [56.0, 77.2] | 68.3 [57.5, 78.5] | 65.1 [54.0, 75.4] | 60.9 [50.1, 71.4] |
| GCDM + CLIP | 51.5 [42.6, 60.2] | 52.8 [44.2, 61.1] | 45.7 [37.2, 53.9] | 44.2 [36.2, 52.2] |
| GCDM + CLIP, averaged | 58.9 [47.4, 70.3] | 66.9 [56.3, 77.0] | 55.6 [43.8, 66.4] | 52.4 [41.1, 63.3] |
| SignLLM-style, corrected rollout | 57.5 [48.0, 66.6] | 60.6 [50.8, 69.8] | 49.2 [38.6, 59.7] | 55.1 [45.0, 64.9] |
| SignLLM-style, original rollout | 47.6 [37.0, 58.0] | 43.7 [33.1, 54.4] | 45.0 [34.1, 56.2] | 42.6 [31.6, 53.8] |
| Real clips | 93.1 [89.6, 96.0] | 92.8 [89.5, 95.7] | 82.7 [78.5, 86.5] | 82.8 [78.9, 86.3] |
| Gain of the corrected rollout | 9.9 [2.4, 17.9] | 17.0 [7.4, 26.4] | 4.2 [-3.2, 11.8] | 12.5 [4.0, 21.3] |

- The class mean no longer reaches 100% under BT-B: it misses one sign, Bandage. It is still not below the GNN-LSTM.
- The gain of the corrected rollout has an interval above zero with both new recognizers.
- Averaging raises BT-B and BT-C for every model and seed, as before.
- Each recognizer was trained once, so the changes also contain the variation between two trainings. The first scores remain the main results.
