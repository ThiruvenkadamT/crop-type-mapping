# Data

No data are included in this repository. The notebooks expect nine tables in one input folder (on Kaggle: one private dataset).

## SICKLE (Cauvery Delta, Tamil Nadu)

1. Request access to SICKLE from its authors (Sani et al., 2024) through the form linked from https://github.com/Depanshu-Sani/SICKLE. The SICKLE licence does not allow redistribution: keep the raw data and every table made from it private.
2. On your own computer, turn the downloaded zip file(s) into two small plot-level tables:

   ```
   pip install -r data_preparation/requirements.txt
   python data_preparation/sickle_extract.py PATH_TO_sickle.zip --out sickle_features
   ```

   Options: `--workers 2` (fewer parallel processes on a laptop), `--limit 50` (quick test), `--debug` (step-by-step output for the first sample).

| File | Content |
| --- | --- |
| `sickle_obs.csv.gz` | one row per sample, satellite and date: plot median of every Sentinel-1 and Sentinel-2 band |
| `sickle_samples.csv` | the SICKLE tabular file with crop code and pixel count per sample |

## AgriFieldNet (north India)

The AgriFieldNet training labels (Radiant Earth Foundation and IDinsight, 2022, doi: 10.34911/rdnt.wu92p1) are public and are downloaded by the two Earth Engine notebooks in `data_preparation/`. They are hosted on Source Cooperative (https://source.coop/radiantearth/agrifieldnet-competition) under a CC BY 4.0 licence. The notebooks need a Google Earth Engine account and your own Cloud project registered for Earth Engine; set it with the environment variable `EE_PROJECT`.

| Notebook | Season | Files |
| --- | --- | --- |
| `agrifieldnet_kharif_gee.ipynb` | 1 June to 1 December 2020 | `agrifieldnet_obs_kharif.csv.gz`, `agrifieldnet_samples_kharif.csv`, `agrifieldnet_aef_kharif.csv` |
| `agrifieldnet_rabi_gee.ipynb` | 1 November 2020 to early May 2021 | `agrifieldnet_obs.csv.gz`, `agrifieldnet_samples.csv`, `agrifieldnet_aef.csv` |

`*_obs*` holds the field median of every Sentinel-2 band (cloud-masked with Cloud Score+) and Sentinel-1 band per date, `*_samples*` the field crop, area, purity and centroid, and `*_aef*` the 64-dimensional AlphaEarth embedding per field (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`).

## Input folder

```
<input>/
  sickle_obs.csv.gz
  sickle_samples.csv
  agrifieldnet_obs.csv.gz
  agrifieldnet_samples.csv
  agrifieldnet_aef.csv
  agrifieldnet_obs_kharif.csv.gz
  agrifieldnet_samples_kharif.csv
  agrifieldnet_aef_kharif.csv
```

Sub-folders are allowed; the notebooks search the input folder recursively. For notebook 06, also add `table_aug_and_model_effects.csv` from the output of notebook 04.
