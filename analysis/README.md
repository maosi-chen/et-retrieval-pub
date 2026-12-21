# Analysis scripts (figures, tables, and numbers of the article)

Post-hoc analyses of the outputs of `experiments/` (record tables, attributions, ablation runs, SSEBop records).
Nothing here trains a model; the scripts run in the analysis environment (`requirements-analysis.txt`).
Run them from this folder, e.g. `python subgroup_analysis.py`.

Paths come from `_paths.py`: the data root is `ET_DATA_ROOT` (default: the parent folder of the repository);
outputs go to `{ET_DATA_ROOT}/metrics/model_eval/<folder>/`. `_paths.py` also puts `../src` on `sys.path`.

| Script | Output folder | Content |
|---|---|---|
| `benchmark_summary.py` | `baselines_summary/` | Benchmark metrics of the transformer and the baselines, paired bootstrap vs the transformer (Table 1, Figure 2) |
| `openet_ensemble_compare.py` | `baselines_summary/` | Comparison with the official OpenET SSEBop and ensemble, 2016-2021 (Table S6) |
| `subgroup_analysis.py` | `subgroups/` | Benchmark by land use; interval coverage by land use, aridity, observed ET, and season |
| `performance_nse.py` | `results_main/` | Per-station NSE by aridity class and its Spearman correlation with the aridity index |
| `aridity_analysis.py` | `aridity/` | Per-station accuracy vs aridity, monthly errors, SSEBop at all stations |
| `alphaearth_period.py` | `aridity/` | Accuracy before and after 2017 (AlphaEarth period) |
| `heldout_checks.py` | `heldout_checks/` | Distance of each held-out station to the nearest training station and accuracy after excluding nearby stations, per-station interval coverage, transformer vs gradient boosting by period (needs `subgroup_analysis.py` and `eval_metrics`) |
| `attribution_analysis.py` | `aridity/` | Per-station attribution group shares (transformer EG/IG, gradient boosting SHAP); helper module of the scripts below |
| `feature_shares.py` | `results_main/` | Input-group shares by station and aridity |
| `lag_bins.py` | `results_main/` | Lag-bin attributions and memory contribution |
| `ig_baseline_sensitivity.py` | `aridity/` | Integrated gradients with mean vs median baseline |
| `run_ablation_bootstrap.py` | `ablations/` | Paired station-and-run bootstrap of every ablation vs its control (`--model transformer`, `gbm`, `review`) |
| `cropland_bias_ablations.py` | `ablations/` | Bias for observed cropland ET above 5 mm/day of the transformer ablations and its change vs the retrained full model (station bootstrap) |
| `cell_effects.py`, `cell_effects_review.py` | `cell_effects/` | Lag and overpass-day Landsat effects per ecosystem and aridity class, attribution and retraining |
| `manuscript_checks.py` | `manuscript_checks/` | Record counts, split composition, residual diagnostics, cropland bias |
| `manuscript_tables.py` | `manuscript_tables/` | Formatted Tables 1, S6, and S7 |
| `pubstyle.py`, `pub_a.py`, `pub_b.py`, `pub_c.py`, `pub_timeseries.py`, `pub_arch.py` | `figures_pub/` | Figures of the article and the Supporting Information |

Order: run the producers (`benchmark_summary`, `openet_ensemble_compare`, `subgroup_analysis`,
`performance_nse`, `aridity_analysis`, `alphaearth_period`, `heldout_checks`, `attribution_analysis`, `feature_shares`, `lag_bins`,
`run_ablation_bootstrap --model transformer|gbm|review`, `cropland_bias_ablations`, `cell_effects`, `cell_effects_review`, `manuscript_checks`)
before `manuscript_tables` and the `pub_*` figure scripts.
