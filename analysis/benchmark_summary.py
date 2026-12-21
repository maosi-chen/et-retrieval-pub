# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Benchmark summary of the transformer and the data-driven baselines at the held-out stations (Table 1, Figure 2).

Per model and split (validation, test): number of stations, MSE in transformed space, R^2 = 1 - SSE/SST, RMSE with
95% station-bootstrap interval, bias, and KGE of the smearing-corrected mm/day predictions, 90% interval coverage
(validation recalibrated leaving each station out, test calibrated on validation) and median width; and the paired
station-and-run bootstrap difference in transformed MSE of each baseline minus the transformer (validation, test,
pooled), with 95% interval.
Output: metrics/model_eval/baselines_summary/baselines_summary.csv
"""
import os

import numpy as np
import pandas as pd

import _paths as P
import run_ablation_bootstrap as rab
import subgroup_analysis as sga
import eval_metrics as evm   # noqa: E402  (src/ on sys.path via _paths)

OUT = P.out_dir('baselines_summary')
MODELS = [('EMBFIX (transformer)', 'transformer', 'embfix_ens', 'embfix'),
          ('Gradient boosting', 'gbm', 'gbm_ens', 'gbm'),
          ('Random forest', 'rf', 'rf_ens', 'rf'),
          ('GRU', 'gru', 'gru_ens', 'gru'),
          ('Ridge (linear)', 'ridge', 'ridge_ens', None)]
SEEDS = (142, 143, 144)
TRANSFORMER = [f'embfix_s{s}' for s in SEEDS]


def model_table(name, split):
  """Transformed and smearing-corrected predictions of one model family (as subgroup_analysis.model_mm)."""
  tag = sga.MODELS[name][0]
  t = pd.read_parquet(sga.newest(tag, split))
  mm = sga.model_mm(tag, split)
  t = t[['site_id', 'date', 'landsat', 'y_true', 'y_pred']].assign(date=lambda d: d.date.astype('int64'))
  return t.merge(mm, on=['site_id', 'date', 'landsat'], validate='one_to_one')


def main():
  rows = []
  for label, name, run, tag in MODELS:
    cal = evm.load_intervals(os.path.join(P.EVAL_DIR, run, f'intervals_{run}.json'))
    for split in ('eval', 'test'):
      t = model_table(name, split)
      m = evm.compute_metrics(t.y_true_mm, t.y_pred_mmsm)
      ci = evm.site_bootstrap_ci(t.site_id, t.y_true_mm, t.y_pred_mmsm, metrics=('rmse',), n_boot=1000, seed=0)
      cov = evm.interval_coverage(t, cal, split, loso=(split == 'eval'), n_boot=0)
      cov = cov[(cov.level == 0.9) & (cov.scope == 'All')].iloc[0]
      rows.append({'model': label, 'split': split, 'n_sites': t.site_id.nunique(),
                   'mse_trfm': float(np.mean((t.y_pred - t.y_true) ** 2)), 'r2': m['nse'], 'rmse_mm': m['rmse'],
                   'rmse_mm_lo': ci['rmse'][0], 'rmse_mm_hi': ci['rmse'][1], 'bias_mm': m['mbe'], 'kge': m['kge'],
                   'pi90_coverage': cov.coverage, 'pi90_width_mm': cov.width_median_mm})
    if tag is not None and name != 'transformer':
      members = [f'{tag}_s{s}' for s in SEEDS]
    elif name == 'ridge':
      members = ['ridge']
    else:
      continue
    for split in ('eval', 'test', 'pooled'):
      r = rab.run(f'{name}_vs_transformer', members, TRANSFORMER, split)
      row = {'model': label, 'split': 'pooled eval+test' if split == 'pooled' else split,
             'delta_mse_vs_embfix': r.get('delta'), 'delta_lo': r.get('lo'), 'delta_hi': r.get('hi')}
      hit = [x for x in rows if x['model'] == label and x['split'] == split]
      if hit:
        hit[0].update({k: row[k] for k in ('delta_mse_vs_embfix', 'delta_lo', 'delta_hi')})
      else:
        rows.append({**{k: np.nan for k in rows[0]}, **row})
  out = pd.DataFrame(rows)
  path = os.path.join(OUT, 'baselines_summary.csv')
  out.to_csv(path, index=False)
  print(out.round(4).to_string())
  print('->', path)


if __name__ == '__main__':
  main()
