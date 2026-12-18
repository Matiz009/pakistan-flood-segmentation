# pakistan-flood-segmentation

Sentinel-1 flood-water segmentation with a U-Net, trained on Sen1Floods11 with **every Pakistan chip held out of training and validation**, then tested on Pakistan: the Sen1Floods11 Pakistan chips, the 2022 Sindh floods (reference: Copernicus EMS EMSR629/631) and the August 2025 Swat flash flood (reference: UNOSAT).

Work in progress, built in three steps with a stop after each:

1. **Data** (`notebooks/01_data.ipynb`): download Sen1Floods11, rebuild the split with Pakistan held out, check chips, compute normalisation from training chips only.
2. Training: U-Net (ResNet-34 encoder) on VV/VH, with an Otsu threshold as the baseline.
3. Evaluation: IoU, F1, precision and recall on every test set, plus failure analysis.

Run the notebooks in free Google Colab. Results will be reported as measured, including where the model fails.

Data: Sen1Floods11 (Bonafilia et al., 2020, CVPR Workshops), public bucket `gs://sen1floods11`.
