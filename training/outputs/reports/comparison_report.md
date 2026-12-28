# BSL (BdSLW60) sign language production: comparison of the five G2 PSL models

> Added 28 December 2026: these are development results, because the test signers influenced the choice of the diffusion target. The SignLLM-inspired score contains a rollout error (corrected: 53.3%), and a class-mean baseline without training scores 100%. See `MODEL_RESULTS.md`, section 13.

Generated 2026-12-14 05:01. Config: `training/config.toml`.

## Setup

- Data: BdSLW60, 60 Bangla signs. Signer-independent split: train 6510 clips (signers [1, 2, 3, 6, 8, 9, 10, 11, 13, 14, 16, 17]), validation 1396 (signers [5, 12, 18]), test 1399 (signers [4, 7, 15]).
- Task: produce the pose sequence of a sign from its gloss (or its English meaning for MiniLM/CLIP). One sequence is generated for every test clip and compared with that clip.
- Features per frame (same as PSL): 89 joints x 3 (7 upper-body pose, 40 lip/eyebrow, 2 x 21 hand) + 4 detection-mask channels = 271 values; 64 frames by nearest-frame resampling. Left-dominant clips are mirrored to right-dominant in all splits.
- Training (identical for all five, PSL diffusion settings): AdamW lr 0.0004, batch 64, 126 epochs (= the 820,800 training samples the PSL diffusion run saw), 10-epoch warm-up + cosine decay, gradient clip 1.0, PSL augmentation. Diffusion: 1000-step cosine DDPM, DDIM 50 steps, classifier-free guidance 2.0, denoiser predicts the clean sequence (x0) (see below).
- Hardware: CPU only (Intel i7-8550U, 4 threads).

## Metrics

- **BT top-1 / top-5 (back-translation accuracy)** - the PSL evaluator. A recognizer trained only on real BSL training clips (PSL experiment A, BiGRU) reads each generated sequence; the score is how often it recognises the intended sign. Higher is better.
- **Final BT top-1 / top-5** - the same test with a stronger recognizer, chosen on the validation signers only (ensemble of a BiGRU and a Transformer on hand-shape, hand-position and velocity features, trained with simulated hand-tracking dropout; 78.1% validation top-1 against 69.1% for the PSL BiGRU), then retrained on the training + validation signers (train, validation). It never saw the test signers. Models are ranked by this score.
- **DTW-MJE** - mean joint error after dynamic time warping against the real test clip, in shoulder widths (x/y). All joints, and hands only. Lower is better.
- **FID** - Frechet distance between generated and real test clips in the recognizer's feature space. Lower is better.
- **Diversity** - mean distance between two generated sequences of the same sign. 0 means the model always produces the same sequence. Real test clips are the reference.

## Results (test set: 3 unseen signers)

| Model | Params | Train time | Final BT top-1 | Final BT top-5 | BT top-1 | BT top-5 | DTW-MJE all | DTW-MJE hands | FID | Diversity |
|---|---|---|---|---|---|---|---|---|---|---|
| GNN-LSTM (Neural Sign Actors-inspired) **(best)** | 0.86 M | 3.40 h | 97.9% | 100.0% | 100.0% | 100.0% | 0.123 | 0.136 | 7.45 | 0.000 |
| GCDM (gloss-conditioned diffusion) | 0.67 M | 1.85 h | 75.1% | 94.0% | 86.5% | 97.9% | 0.200 | 0.193 | 7.67 | 0.187 |
| GCDM + MiniLM | 0.73 M | 1.31 h | 57.3% | 83.6% | 70.8% | 92.1% | 0.207 | 0.224 | 8.13 | 0.191 |
| GCDM + CLIP | 0.75 M | 1.52 h | 53.8% | 82.6% | 66.7% | 89.5% | 0.208 | 0.224 | 8.32 | 0.192 |
| SignLLM-inspired Transformer | 0.64 M | 4.63 h | 45.5% | 73.0% | 50.0% | 76.1% | 0.195 | 0.203 | 18.22 | 0.000 |
| *Real test clips (reference)* | | | 93.1% | 98.5% | 84.9% | 94.1% | 0.176* | 0.185* | 3.83** | 0.104 |

\* DTW-MJE between each test clip and a real training clip of the same sign by another signer. \*\* FID between real validation and real test clips (different signers). Chance level: 1.7% top-1, 8.3% top-5.

The recognizer's best validation top-1 was 69.1% (epoch 48).

**Best model on BSL: GNN-LSTM (Neural Sign Actors-inspired)**, ranked by final back-translation top-1 (ties broken by DTW-MJE).

### GCDM with the unchanged PSL diffusion recipe (noise prediction)

Trained first exactly as in PSL: BT top-1 1.7%, top-5 8.4% (chance 1.7% / 8.3%), DTW-MJE 0.855, FID 26.27. The PSL denoiser is 128 wide but each frame has 271 values, so it cannot output the 271-value noise it is asked to predict: the noise-prediction loss stayed at about 0.54 even at the last timestep, where a working model scores close to 0; the sign label had no effect on its output; and 69% of generated coordinates were more than 5 standard deviations out (the sampler clips at 6). The PSL run itself shows the same failure (the nearest real video was the same sign for 0.1% of its samples, chance level for 1026 signs). The three diffusion models above therefore predict the clean sequence instead (x0 prediction, as in MDM, Tevet et al., ICLR 2023); everything else, including the denoiser, is unchanged. Files: `training/outputs_psl_recipe/`.

## Models and source papers

- **GNN-LSTM (Neural Sign Actors-inspired)** - Baltatzis et al., Neural Sign Actors, CVPR 2024.
- **SignLLM-inspired Transformer** - Fang et al., SignLLM, ICCV Workshops 2025.
- **GCDM (gloss-conditioned diffusion)** - Tang et al., Gloss-driven Conditional Diffusion Models for Sign Language Production, ACM TOMM 2025.
- **GCDM + MiniLM** - Wang et al., MiniLM, NeurIPS 2020 (all-MiniLM-L6-v2 text encoder, frozen).
- **GCDM + CLIP** - Radford et al., CLIP, ICML 2021 (ViT-B/32 text encoder, frozen).

## Notes and limitations

- These are adaptations, not exact reproductions: BdSLW60 is word level, so each model is conditioned on a single sign. GCDM's gloss-sequence encoder reduces to a gloss embedding; GNN-LSTM and the SignLLM-style Transformer are deterministic (one output per sign).
- GNN-LSTM and the SignLLM-style Transformer produce exactly one sequence per sign (diversity 0), so all test clips of a sign get the same output and their back-translation score is in effect the share of the 60 signs whose single sequence is recognised. A clean, average sequence is easy to recognise, so a high score here shows the sign is right, not that the model captures how different people sign.
- MiniLM and CLIP are frozen text encoders. The test signs are the same 60 signs seen in training (only the signers are new), so text conditioning cannot show its main advantage, which is producing unseen words.
- Back-translation accuracy depends on the recognizer, which itself reads real test clips at the accuracy shown in the reference row. A generator that produces clean, typical signing can score above that row, so BT above it does not mean the generated signing is better than real signing.
- Numbers are from one training run per model (seed 0); small differences between models may not be significant.
- These BSL results are not comparable with numbers in the original papers, which use other datasets (PHOENIX14T, How2Sign, Prompt2Sign) and other metrics.

## Sample figures

![real](figures/real_test.png)

![gnn_lstm](figures/gnn_lstm.png)

![gcdm](figures/gcdm.png)

![gcdm_minilm](figures/gcdm_minilm.png)

![gcdm_clip](figures/gcdm_clip.png)

![signllm](figures/signllm.png)
