# Daily evapotranspiration at unseen sites: code

Code for

> Chen, M., Arteaga, J., & Gao, W. (2026). What data-driven models need to estimate daily evapotranspiration at
> unseen sites: Same-day Landsat imagery versus ecological memory. *Water Resources Research* (submitted).

Software archive: Chen (2026b), https://doi.org/10.5281/zenodo.25467012 (this repository, release v1.0.0).
Data archive: Chen (2026a), https://doi.org/10.5281/zenodo.25466929, which holds the extracted
predictors and targets, all predictions, the evaluation tables, and the trained models.

The repository contains only the code needed to reproduce the article: data extraction, preprocessing, the TFX
Transform and transformer training, the baselines, the ablations, the attributions, the SSEBop comparisons, and
the figures and tables.

## Layout

| Folder | Content |
|---|---|
| `pipeline/` | Data extraction and preparation, in order: `01_mswep_to_geotiff.py` (MSWEP NetCDF to GeoTIFF), `01b_nldas_daily_avg_geotiff.py` (hourly NLDAS-2 Mosaic soil moisture to daily GeoTIFF), `02a_gee_export.py` (Earth Engine exports per station: Landsat, Daymet, gridMET, ERA5-Land, MSWEP, NLDAS-2, SoilGrids, WorldClim, AlphaEarth), `02b_merge_records.py` (one record per station, overpass date, and sensor with 32-day sequences and the target ET), `03a_label_exclusions.py` (gap-filled labels to exclude), `03_split_and_filter.py` (station split and label exclusions), `04_tfx_transform_train.py` (TFX ExampleGen, Transform, Trainer, Pusher for seeds 142-144) |
| `src/` | Library modules: model (`model_baseline_TRFM_ResMLP_LF_CGF_LMM_TDL.py`, `model_layers.py`), Transform (`preprocessing_fn.py`), training (`train_run_fn.py`, `train_direct.py`, `inputs.py`, adaptive robust loss `rl_*.py`), GRU baseline, evaluation (`eval_metrics.py`, `eval_site_bootstrap.py`), attributions (`model_ig_interpretation.py`), ablations (`ablation.py`), tabular baselines (`baselines_tabular.py`), SSEBop (`benchmark_ssebop.py`, `benchmark_ssebop_official.py`) |
| `experiments/` | Drivers: `run_baseline_gru.py`, `run_baselines_tabular.py` (ridge, random forest, gradient boosting and its ablations), `run_ablations.py`, `run_attributions.py`, `run_ssebop_train_towers.py`, `run_ssebop.py local|official` |
| `analysis/` | Figures, tables, and numbers of the article (see `analysis/README.md`) |
| `publication/` | `build_data_record.py`, which builds the data archive |
| `config/` | Training and model configuration (`train_config.json`, `model_config.json`) |
| `data/` | Station metadata (`station_info.csv`, `station_info_lu.csv` with aridity index), frozen station split, label exclusion list, AlphaEarth domain labels, Landsat band centres and widths, and the partition-function spline of the adaptive loss |

## Environments

- **Training** (`requirements-training.txt`): Linux with an NVIDIA GPU; TensorFlow 2.15, TFX 1.15,
  TensorFlow Transform 1.15. Used by `pipeline/04`, `experiments/`, and the evaluation in `src/eval_metrics.py`.
  Install in two steps (see the file header); a C/C++ compiler and the Python headers are needed to build
  `pyfarmhash`. The system time-zone database (`tzdata`, i.e. `/usr/share/zoneinfo`) must be installed: the
  query engine of ML Metadata, used by the TFX `LocalDagRunner` in `pipeline/04`, aborts without it (alternatively,
  `pip install tzdata` and point the `TZDIR` environment variable to its `zoneinfo` folder).
- **Extraction**: `earthengine-api` with an Earth Engine project (`EE_PROJECT`) and a Google Cloud Storage bucket
  for the exports (`GCS_BUCKET`); `openet-ssebop==0.7.1` for the local SSEBop; xarray, rioxarray, netCDF4, and
  dask for the `01` scripts (plus fsspec/gcsfs to write to `gs://` directly).
- **Analysis** (`requirements-analysis.txt`): no GPU; `analysis/` and `publication/`.

Environment variables: `ET_DATA_ROOT` (data and output root; default: the parent folder of the repository),
`EE_PROJECT`, `GCS_BUCKET`, and `OPENET_API_KEY` for the official OpenET values (`run_ssebop.py official`; or
entered at the prompt; never stored). The modules in `src/` import each other by name; the drivers and analysis
scripts put `src/` on `sys.path`.

## Reproducing the article

1. **Inputs.** Daily flux ET from Volk et al. (2023), https://doi.org/10.5281/zenodo.7636781 (files
   `<Site_ID>_daily_data.csv` in `ET_DATA_ROOT/data/ET_records`); MSWEP v2 daily NetCDF (GloH2O,
   https://www.gloh2o.org); NLDAS-2 Mosaic hourly soil moisture (NASA GES DISC, NLDAS_MOS0125_H 2.0). The other
   inputs are read from the Earth Engine catalog.
2. **Extraction and merge**: `pipeline/01_*`, `01b_*` (upload the GeoTIFFs to the bucket), `02a_gee_export.py`,
   `02b_merge_records.py` → `ET_DATA_ROOT/data/merged/seq_ET_v3/`.
3. **Split and label exclusions**: `pipeline/03a_label_exclusions.py` lists the gap-filled days whose ET fraction
   was interpolated over a segment with negative values (`data/label_exclusions_ruleD.csv`, 1,300 days);
   `pipeline/03_split_and_filter.py` → `data/merged_sitesplit/seq_ET_v4/` (108/29/23 training/validation/test
   stations from `data/site_assignments_frozen.csv`; `--resplit` regenerates the split) removes these days and the
   station-years US-WCr 2007-2010 and US-Ro1 2014-2015.
4. **Transform and transformer**: `pipeline/04_tfx_transform_train.py` (GPU; one TFX pipeline run by
   `LocalDagRunner`, cached in its ML Metadata store, `--no-cache` to retrain). Then enter the three model
   timestamps and the Transform artifact id in `EMBFIX3` in `src/eval_metrics.py` (the published values point to
   the models of the data archive; copy `model_weights/transformer/seed14x/` to `serving/<pipeline>/<id>/` and
   `transform_graph/` to `local_pipeline/<pipeline>/Transform/transform_graph/6/` to evaluate them without
   retraining).
5. **Evaluation of the transformer**:
   `python src/eval_metrics.py --run-tag embfix_ens --split train eval test --baseline` (record tables, smearing,
   conformal intervals).
6. **Baselines, ablations, attributions, SSEBop**: `experiments/run_baselines_tabular.py`,
   `run_baseline_gru.py`, `run_ablations.py`, `run_attributions.py`, `run_ssebop_train_towers.py`,
   `run_ssebop.py local`, `run_ssebop.py official`.
7. **Figures and tables**: the scripts in `analysis/` (order in `analysis/README.md`).

The data archive contains the outputs of steps 2-6, so `analysis/` can be rerun without retraining.
The WorldClim climate normals are not included in the data archive (redistribution requires permission) and must
be re-extracted with `02a_gee_export.py` to retrain the models.

## Reproducibility notes

- The Earth Engine collections (in particular gridMET and the Landsat Collection 2 reprocessing) can change over
  time, so re-exported inputs need not be identical to those of the article. The extracted predictors and targets
  of all records are archived in the data record, which is the reference.
- The AlphaEarth embedding is averaged over the annual composites 2017-2024, the years available when the data
  set was built (`02a_gee_export.py` pins them).
- `02b_merge_records.py` reads Cloud Storage paths through `tf.io.gfile`; where TensorFlow has no GCS file
  system, copy the exports locally and pass `--export-root`.
- Model training is not bitwise deterministic on GPUs; retrained models reproduce the article's results within
  the seed-to-seed variability reported there.

## License

Apache License 2.0 (`LICENSE`). `src/rl_*.py` and `data/partition_spline/partition_spline.npz` are adapted from
google-research/robust_loss (Apache-2.0); see `NOTICE`. Data sources keep their own licenses (see the data archive).

## Citation

See `CITATION.cff`.
