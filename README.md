# V-JEPA for Ultrasound: Domain Adaptation and Future-Frame Prediction

Adapting Meta's V-JEPA video model to ultrasound, then forecasting future frames in latent space and decoding them back to pixels with an adapter and the Stable Diffusion VAE decoder.

> Course project (final evaluation). Part of a larger study on vision-language models for ultrasound imaging; this repository covers only the V-JEPA work.

## Overview

Predicting what an ultrasound scan will show next is hard: speckle is largely random, the next frame depends on unobserved probe motion, anatomy moves in and out of the scan plane, and labelled data is scarce. If it works, it could help recover missing views, guide the probe, or flag unexpected frames. These are potential applications and are not demonstrated here.

We ask: **can a general video foundation model be adapted to ultrasound and learn to forecast what comes next?**

The work has four steps:

1. **Future prediction on the original V-JEPA** with 8→8 and 12→4 context→future splits.
2. **Domain adaptation** of V-JEPA on maternal-fetal and lung ultrasound clips (JEPA loss only, no labels).
3. **Future prediction on the adapted V-JEPA** with 10→6 and 14→2 splits.
4. **Pixel decoding**: an adapter plus the SD-VAE decoder turns predicted latents into frames, compared against a copy-last-frame baseline.

## Pipeline

```
context frames ──► V-JEPA encoder ──► V-JEPA predictor ──► future tokens (1024-d, 14×14 per tubelet)
                       (frozen in decoding experiments)              │
                                                                     ▼
                                              adapter (small conv net, trained)
                                                                     │  4×28×28 latent per future frame
                                                                     ▼
                                              SD-VAE decoder ──► future frames (224×224)
```

- V-JEPA predicts in **feature space**, so no pixels are used in its loss.
- The adapter translates V-JEPA features into the VAE's latent format; V-JEPA does the forecasting.
- The revised decoder predicts a change on top of the VAE latent of the last context frame, and adds back the real last frame's detail after decoding. Part of its sharpness therefore comes from reusing the last observed frame.

## Experiments

| Config | Initialisation | Encoder blocks tuned | Purpose |
|---|---|---|---|
| 8→8 | Original V-JEPA | see notebook | Baseline: equal context and horizon |
| 12→4 | Original V-JEPA | all 24 | Does more context help? |
| 10→6 | Ultrasound-adapted | last 6 | Does adaptation help on a longer horizon? |
| 14→2 | Ultrasound-adapted | last 6 | Most context, shortest horizon |

Context + future = 16 frames, so a longer context always means a shorter horizon.

## Results

**Domain adaptation** (last 16 of 24 encoder blocks tuned, 1,080 clips): best validation JEPA loss 0.287 at epoch 13; held-out test JEPA loss 0.461.

**Future-latent prediction** (same first 100 unique test videos for all runs; lower MAE/MSE and higher cosine are better):

| Config | Best val MAE | Test MAE | Test MSE | Test cosine |
|---|---|---|---|---|
| 8→8 (original) | 0.412 | not re-run | not re-run | not re-run |
| 12→4 (original) | 0.413 | 0.501 | 0.474 | 0.727 |
| 10→6 (adapted) | 0.464 | 0.505 | 0.483 | 0.718 |
| 14→2 (adapted) | 0.436 | 0.488 | 0.441 | 0.749 |

Over all 300 unique test videos: 10→6 MAE 0.509, 14→2 MAE 0.496.

**How to read this.** 14→2 scored best, but the runs differ in horizon, initialisation (original vs adapted) and tuned depth (24 vs 6 blocks), with one run each. The results suggest a trend; they do not show that context length alone drives the gain. Validation scores (cosine up to about 0.82) are higher than test scores (up to about 0.75); we have not yet separated data shift, a small validation set and overfitting.

**Pixel decoding.** Metrics differ between experiments, so the numbers below are not directly comparable. The 8→8 scores are over the whole frame; the 10→6 scores are inside the ultrasound fan region and include a copy-last-frame baseline.

| Experiment | Metrics |
|---|---|
| 8→8, original V-JEPA (blurry) | MAE 0.046, PSNR 21.4 dB, SSIM 0.653 (300 test videos) |
| 10→6, adapted | SSIM 0.564, LPIPS 0.136, sharpness 0.96 |
| 10→6, copy-last-frame baseline | SSIM 0.560, LPIPS 0.136, sharpness 0.97 |

The adapted model beats copy-last-frame by only about 0.003 to 0.005 SSIM per frame. Pixel metrics such as MAE, PSNR and SSIM reward blur on random speckle, so LPIPS and the sharpness ratio are reported as well.

## Data

| Source | Use | Size and split |
|---|---|---|
| Maternal-fetal ultrasound clips | Adaptation | 783 clips (771 videos + 12 frame sequences); predefined train/val/test folders: 443 / 40 / 300 |
| Lung ultrasound clips | Adaptation | 297 clips; seeded random clip-level split, 70/15/15: 207 / 44 / 46 |
| IUGC2024 (Intrapartum Ultrasound Grand Challenge) | Future-frame prediction | 434 / 40 / 452 train / val / test videos; test deduplicated by SHA-256 to 300 unique |

<!-- TODO: add the original source or citation for the maternal-fetal and lung clips, and the licence/terms for each dataset. -->

**No data is included in this repository.** Place the datasets locally and set the paths at the top of each notebook.

**Leakage controls:** splits are by whole clip or video, never by frame; checkpoints are chosen on validation only; duplicate test files were removed by hash. **Not guaranteed:** the lung split is random per clip and does not use patient identifiers, so clips from one patient could fall in different splits.

## Repository structure

```
.
├── notebooks/
│   ├── 01_domain_adaptation_maternal_fetal_lung.ipynb
│   ├── 02_future_prediction_original_12to4.ipynb
│   ├── 03_future_prediction_adapted_10to6.ipynb
│   ├── 04_future_prediction_adapted_14to2.ipynb
│   ├── 05_decoder_original_8to8.ipynb
│   ├── 06_decoder_adapted_10to6.ipynb
│   └── 07_decoder_adapted_14to2.ipynb      # run interrupted, no results yet
├── docs/
│   └── final_evaluation.pptx
└── README.md
```

## Setup

Requirements (see the imports at the top of each notebook for exact versions):

- Python 3, PyTorch with a CUDA GPU
- The official V-JEPA code and the pretrained ViT-L/16 checkpoint from Meta
- `diffusers` (SD-VAE: `stabilityai/sd-vae-ft-mse`), `lpips`, `opencv-python` or `decord`, `numpy`, `matplotlib`

Run the notebooks in order. The decoder notebooks need the future-prediction checkpoint from the matching step.

## Limitations and next steps

- Short runs (at most 12 epochs of 200 steps), one run per configuration, small validation set (50 clips).
- 12→4 was tested on 100 videos only; the 14→2 decoder run is unfinished.
- Patient-level separation is not verified for lung clips.
- Next: compare original and adapted models at the same horizon, re-run all decoders with one metric set, ablate the skip path (tokens only), use patient-grouped splits with repeated seeds, and test frozen features on downstream tasks.

## Authors

Ananya Gawade (B23309), Rajsi Sangra (B23285)

## Acknowledgements

- [V-JEPA](https://github.com/facebookresearch/jepa) by Meta AI (Bardes et al., 2024)
- Stable Diffusion VAE (`stabilityai/sd-vae-ft-mse`)

## License

<!-- TODO: add a license. Check the V-JEPA and dataset licences before choosing one. -->
