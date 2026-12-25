# pakistan-flood-segmentation

Sentinel-1 flood-water segmentation with a U-Net, trained on Sen1Floods11 with **every Pakistan chip held out of training and validation**, then tested on Pakistan: the Sen1Floods11 Pakistan chips, the 2022 Sindh floods (reference: Copernicus EMS EMSR629/631) and the August 2025 Swat flash flood (reference: UNOSAT).

Work in progress, built in three steps with a stop after each:

1. **Data** (`notebooks/01_data.ipynb`): download Sen1Floods11, rebuild the split with Pakistan held out, check chips, compute normalisation from training chips only. *Sen1Floods11 part done; Sindh and Swat scenes still to do.*
2. **Training** (`notebooks/02_train.ipynb`): U-Net (ResNet-34 encoder) on VV/VH, with threshold baselines. *Done.*
3. Evaluation (next): IoU, F1, precision and recall on every test set, plus failure analysis.

## Data step results (18 Dec 2026)
All 446 hand-labelled chips downloaded and checked: 0 problems, S1 and label grids identical.

| Split | Chips | Water (% of labelled pixels) |
|---|---|---|
| train | 236 | 9.8 |
| valid | 83 | 11.3 |
| test | 84 | 12.2 |
| bolivia | 15 | 15.9 |
| **test_pakistan** | **28** | **7.5** |

The official split had Pakistan chips in train (16), valid (6) and test (6). All 28 were moved to `test_pakistan`, so the model never sees Pakistan during training or model selection. Normalisation (training chips only): VV −10.4 ± 4.0 dB, VH −17.2 ± 4.8 dB.

**Two findings that shape the model:**
- **Pakistan's water is brighter to the radar.** Water pixels in the Pakistan chips sit about 2–3 dB higher in VV than in the training events (`results/figures/water_vv_hist.png`), so a model that learns fixed brightness levels will miss Pakistan water.
- **Many labelled-water pixels are not dark in radar:** 43 % of them in 60 random training chips and 52 % in Pakistan have VV above −15 dB. The labels were drawn on Sentinel-2, so this likely reflects timing between the two satellites and water under vegetation. It caps what any Sentinel-1 model can score, and thresholding cannot recover these pixels at all.

Also: 2.2 % of radar pixels have no data (46 chips; at least one chip has none at all). These pixels are ignored in training and scoring.

Files: `results/01_data_run.html` (executed notebook), `results/data_summary.json`, `results/norm_stats.json`, `results/figures/`.

## Training step results (26 Dec 2026)
**Validation chips only. No test chip, Pakistan included, has been scored yet.** Pixels of all 83 validation chips are pooled.

| Method | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| **U-Net** (epoch 58 of 60, probability cut 0.795) | **0.689** | **0.816** | **0.828** | **0.804** |
| Best threshold learned on the train labels (VH below -23.5 dB) | 0.504 | 0.671 | 0.729 | 0.621 |
| Otsu, one threshold for all chips (VH) | 0.444 | 0.615 | 0.510 | 0.775 |
| Otsu, a new threshold per chip (VH) | 0.209 | 0.346 | 0.226 | 0.730 |

- **These U-Net scores are slightly too good:** the epoch and the probability cut were both chosen on these chips. At the standard cut of 0.50 the IoU is 0.661.
- This is one training run with one random seed.
- In the example chips (`results/figures/valid_examples.png`) the U-Net misses a large part of a flood in Ghana and a thin river in Sri Lanka.

Files: `results/training_summary.json` (all scores and settings), `results/training_history.csv`, `results/figures/`.

Run the notebooks in free Google Colab. Results will be reported as measured, including where the model fails.

Data: Sen1Floods11 (Bonafilia et al., 2020, CVPR Workshops), public bucket `gs://sen1floods11`.
