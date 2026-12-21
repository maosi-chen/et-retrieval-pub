# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Cropland peak-ET bias of the transformer ablations (review: causes of the cropland underestimation).

For each configuration, the mean bias (smearing-corrected 3-seed ensemble minus observed ET, mm/day) on cropland
records with observed ET above 5 mm/day, validation and test stations pooled, and its change relative to the
retrained full model (abl_FULL) with a 95% station-bootstrap interval (stations resampled with replacement,
2000 resamples, seed 0; the change is the record-weighted mean over the resampled stations).

Inputs : metrics/site_bootstrap/record_table_abl_{name}_ens_{eval,test}_*.parquet (newest per split)
Output : metrics/model_eval/ablations/cropland_bias_ablations.csv
Configurations without record tables are skipped.
"""
import glob
import os

import numpy as np
import pandas as pd

import _paths as P

CONFIGS = ['FULL', 'L2loss', 'noLMM', 'LMMstrong', 'noSTRAT', 'noSiteReg']
THRESHOLD = 5.0
N_BOOT, SEED = 2000, 0


def high_cropland(name):
  """Cropland records with observed ET > THRESHOLD of the eval and test splits, indexed by record key."""
  frames = []
  for split in ('eval', 'test'):
    files = sorted(glob.glob(os.path.join(P.SB_DIR, f'record_table_abl_{name}_ens_{split}_*.parquet')))
    if not files:
      return None
    frames.append(pd.read_parquet(files[-1]))
  d = pd.concat(frames, ignore_index=True)
  d = d[(d.land_use_type == 'Croplands') & (d.y_true_mm > THRESHOLD)]
  return d.assign(bias=d.y_pred_mmsm - d.y_true_mm).set_index('key')


def station_bootstrap_change(a, b):
  """Mean of (bias_a - bias_b) over shared records and its station-bootstrap 95% interval."""
  j = pd.DataFrame({'site': b.site_id, 'd': a.bias - b.bias}).dropna()
  g = j.groupby('site').d.agg(['sum', 'count'])
  idx = np.random.default_rng(SEED).integers(0, len(g), (N_BOOT, len(g)))
  boot = g['sum'].values[idx].sum(1) / g['count'].values[idx].sum(1)
  lo, hi = np.percentile(boot, [2.5, 97.5])
  return j.d.mean(), lo, hi


if __name__ == '__main__':
  full = high_cropland('FULL')
  rows = []
  for name in CONFIGS:
    d = high_cropland(name)
    if d is None:
      print(f'  [skip] {name}: no record tables')
      continue
    row = {'config': name, 'n_records': len(d), 'n_sites': d.site_id.nunique(), 'bias_mm': d.bias.mean()}
    if name != 'FULL':
      row['change_vs_full'], row['change_lo'], row['change_hi'] = station_bootstrap_change(d, full)
    rows.append(row)
  out = pd.DataFrame(rows)
  path = os.path.join(P.out_dir('ablations'), 'cropland_bias_ablations.csv')
  out.to_csv(path, index=False)
  print(out.round(3).to_string(index=False))
  print('saved', path)
