# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Data-driven models vs the official OpenET products on the held-out 2016-2021 records (Table S6).

Matches, on the held-out stations with records in 2016-2021, the observed ET, the transformer and gradient
boosting (smearing-corrected mm/day), the local SSEBop, and the official OpenET SSEBop and Ensemble (overpass
days, from benchmark_ssebop_official.py: official/raw/ and official/raw_ensemble/). Reports RMSE, bias, and
R^2 = 1 - SSE/SST, and station-bootstrap 95% intervals of the RMSE difference of each product minus the transformer.
Output: metrics/model_eval/baselines_summary/openet_ensemble_comparison.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import _paths as P
import subgroup_analysis as sga

sys.path.insert(0, P.SRC)
import benchmark_ssebop_official as bso   # noqa: E402

RNG = np.random.default_rng(13)
N_BOOT = 2000
OFF = os.path.join(P.DATA, 'openet_benchmark', 'official')


def official(sub):
  frames = []
  for f in os.listdir(os.path.join(OFF, sub)):
    with open(os.path.join(OFF, sub, f)) as fh:
      o = bso.parse_response(json.load(fh))
    o['site_id'] = f[:-5]
    frames.append(o)
  return pd.concat(frames, ignore_index=True)


def main():
  rec = pd.read_csv(os.path.join(OFF, 'official_vs_local_records.csv'), parse_dates=['date'])
  rec = rec[rec.held_out].rename(columns={'Site_ID': 'site_id', 'ssebop_et': 'ssebop_local',
                                          'official_et': 'ssebop_official'})
  ens = official('raw_ensemble').rename(columns={'official_et': 'ensemble'})
  m = rec.merge(ens, on=['site_id', 'date'], how='inner')
  models = []
  for split in ('eval', 'test'):
    w = None
    for name in ('transformer', 'gbm'):
      t = sga.model_mm(sga.MODELS[name][0], split).rename(columns={'y_pred_mmsm': name})
      w = t if w is None else w.merge(t[['site_id', 'date', 'landsat', name]], on=['site_id', 'date', 'landsat'])
    models.append(w)
  mm = pd.concat(models)
  mm['date'] = pd.to_datetime(mm.date, unit='ms').dt.normalize()
  j = m.merge(mm[['site_id', 'date', 'y_true_mm', 'transformer', 'gbm']], on=['site_id', 'date'], how='inner')
  assert np.allclose(j.ET_corr, j.y_true_mm)
  sites = j.site_id.unique()
  idx = RNG.integers(0, len(sites), (N_BOOT, len(sites)))
  y = j.y_true_mm

  def boot_rmse(c):
    g = ((j[c] - y) ** 2).groupby(j.site_id).agg(['sum', 'count']).reindex(sites)
    return np.sqrt(g['sum'].to_numpy()[idx].sum(1) / g['count'].to_numpy()[idx].sum(1))

  ref = boot_rmse('transformer')
  rows = []
  for c in ('transformer', 'gbm', 'ensemble', 'ssebop_official', 'ssebop_local'):
    e = j[c] - y
    rmse = float(np.sqrt((e ** 2).mean()))
    d = boot_rmse(c) - ref
    rows.append({'product': c, 'n_records': len(j), 'n_stations': len(sites), 'rmse': rmse, 'bias': e.mean(),
                 'r2': 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2),
                 'd_rmse_vs_transformer': rmse - float(np.sqrt(((j.transformer - y) ** 2).mean())),
                 'lo': np.percentile(d, 2.5), 'hi': np.percentile(d, 97.5)})
  out = pd.DataFrame(rows)
  path = os.path.join(P.out_dir('baselines_summary'), 'openet_ensemble_comparison.csv')
  out.to_csv(path, index=False)
  print(out.round(3).to_string())
  print('->', path)


if __name__ == '__main__':
  main()
