# Crop calendar shift and confidence calibration in crop type mapping between Indian regions

Code for the paper *Crop calendar shift and confidence calibration in crop type mapping between Indian regions*.

The study transfers crop type classifiers between north India (AgriFieldNet) and the Cauvery Delta in Tamil Nadu (SICKLE), in both directions, and between spatial clusters within north India. Accuracy, calibration and conformal coverage are measured together, under zero-shot transfer, label-free corrections and training on a few local labels.

## Repository contents

```
data_preparation/
  sickle_extract.py                  SICKLE raw files -> plot-level tables (run on your own computer)
  agrifieldnet_kharif_gee.ipynb      AgriFieldNet kharif 2020 field time series from Google Earth Engine
  agrifieldnet_rabi_gee.ipynb        AgriFieldNet rabi 2020-21 field time series from Google Earth Engine
  requirements.txt
notebooks/
  01_sickle_in_region_reference.ipynb
  02_zero_shot_and_few_shot_transfer.ipynb
  03_calendar_mechanism_and_alignment.ipynb
  04_temporal_shift_augmentation.ipynb
  05_classifier_comparison.ipynb
  06_label_free_calendar_indicators.ipynb
  07_augmentation_choice.ipynb
  08_coverage_after_augmentation_choice.ipynb
  09_class_balance_em_presto_location.ipynb
  10_label_budget_and_sowing_window.ipynb
data/README.md                       how to obtain the data and the expected input files
requirements.txt
```

Feature families keep their code names in the notebooks: `F4` and `F4nl` (Presto with own and shared location) and `F5` (AlphaEarth) correspond to F3, F3nl and F4 in the paper; F1 and F2 are the same.

No data, model weights or results are included. Each notebook is self-contained: sections 0 to 4 are the same in notebooks 02 to 10 (loading, the feature families, the tasks and the shared model, calibration and conformal functions), followed by the experiment of that notebook.

## Notebooks and paper results

| Notebook | Paper results | Target splits (seeds) | Compute |
| --- | --- | --- | --- |
| 01 In-region reference on SICKLE | Results 3.1 | plot-grouped 5-fold CV | GPU optional, Internet on |
| 02 Zero-shot and few-shot transfer | Tables 4, 5, 9; Figure 4; Tables S8, S9, S10 | 1000 + r, r = 0..2 | GPU optional, Internet on |
| 03 Calendar mechanism and alignment | Figure 2; Table S5 | 1000 + r | CPU |
| 04 Temporal-shift augmentation | Table 6 | 1000 + r | GPU |
| 05 Classifiers trained on local labels | Table 8; Figure 5 | 7000 + r, r = 0..4 | GPU |
| 06 Label-free calendar indicators | Results 3.3; Figure 3 | 1000 + r | CPU, a few minutes |
| 07 Choosing augmentation on calibration fields | Table 7 | 9000 + r, r = 0..4 | CPU, about 30–45 min |
| 08 Coverage after the augmentation choice | Table S7 | 12000 + r, r = 0..9 | CPU, about 60–90 min |
| 09 Class-balanced scoring, EM correction, Presto location | Tables S3, S4, S6 | 1000 + r | CPU, Internet on, about 20–30 min |
| 10 Local label budget, prediction sets, sowing window | Table S11; sowing-window results (3.2, 3.5) | 14000 + r, r = 0..9 | CPU, about 85 min |

Notebook 06 compares its indicators with the augmentation effects of notebook 04, so add `table_aug_and_model_effects.csv` from the output of notebook 04 to its input dataset. Tables 1, 2, 3 and 10 of the paper are compiled from the literature, the dataset descriptions and the results above.

## Splits and leakage control

All splits are generated in the code from the seeds above, so no split files are needed. Target samples are grouped by field (AgriFieldNet) or by plot (SICKLE, where one plot appears in several seasons), and the groups are shuffled and split into test (40%), calibration (20%, at most 100 fields) and an adaptation pool (40%). Few-shot labels are drawn only from the pool, calibration and conformal thresholds use only the calibration fields, and the test fields are used only for scoring. Every split, label draw and model seed is set explicitly in the notebooks.

## How to run

1. Prepare the data as described in [`data/README.md`](data/README.md) and upload the resulting tables to Kaggle as one **private** dataset. The SICKLE licence does not allow redistribution, so the SICKLE tables must never be shared publicly.
2. Open a notebook on Kaggle, attach the dataset, choose the accelerator from the table above and run all cells. Outputs (CSV tables and figures) are written to `/kaggle/working/outputs_XX/`. Long notebooks save each finished task to a `*_parts/` folder, so a re-run continues where it stopped.
3. Outside Kaggle, set the environment variables `INPUT_ROOT` (folder with the tables) and `OUT_DIR`; notebook 01 looks for its inputs under `/kaggle/input`. For a quick functional test, smaller settings can be passed as environment variables (for example `STEPS`, `FT_STEPS`, `DEEP_SEEDS`, `CONF_REPEATS`, `SEL_REPEATS`, `COV_REPEATS`, `B_REPEATS`); the defaults are the settings used for the paper.

Presto (Tseng et al., 2023) is cloned from https://github.com/nasaharvest/presto and checked out at commit `11e207a668a34336ced1d8e492a1bd5849b96c4a` (10 June 2026), the version used for the paper; set `PRESTO_DIR` to use a local copy.

## Requirements

Python 3.10 or later with the packages in `requirements.txt` (the experiments) and `data_preparation/requirements.txt` (data preparation). The results in the paper were produced in Kaggle notebooks with the GPU T4 × 2 accelerator (two NVIDIA Tesla T4 GPUs with 16 GB each, four CPU cores, about 29 GB RAM) in the default Kaggle Python environment of November 2026; the networks use one GPU. Results computed on a GPU may differ slightly between runs and hardware, because some cuDNN operations are not deterministic.

## Licence

The code is released under the MIT licence (see `LICENSE`). The licence covers the code only; the datasets keep their own licences.
