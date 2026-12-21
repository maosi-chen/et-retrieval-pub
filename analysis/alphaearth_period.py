# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""AlphaEarth embeddings (annual, 2017-2024) are averaged to one static vector per station, so they postdate
most flux records. Check whether accuracy, and the effect of removing AlphaEarth, differ between records
before 2017 and from 2017 on (held-out stations, validation and test pooled).

MSE in transformed space (as in the ablations); three-seed ensembles (mean of members in transformed space).
Station-bootstrap 95% intervals for the ablation effect (ablated minus retrained full model).
Output: metrics/model_eval/aridity/alphaearth_period.csv
"""
import glob
import os

import numpy as np
import pandas as pd

import _paths as P

RNG = np.random.default_rng(3)
N_BOOT = 2000
KEYS = ['site_id', 'date', 'landsat']


def table(tag, split):
  fs = sorted(glob.glob(os.path.join(P.SB_DIR, f'record_table_{tag}_{split}_*.parquet')))
  if fs:
    return pd.read_parquet(fs[-1])
  members = [pd.read_parquet(sorted(glob.glob(os.path.join(P.SB_DIR, f'record_table_{tag}_s{s}_{split}_*.parquet')))[-1])
             for s in (142, 143, 144)]
  t = members[0][KEYS + ['datetime', 'y_true']].copy()
  t['y_pred'] = np.mean([m.set_index(KEYS).loc[t.set_index(KEYS).index, 'y_pred'].to_numpy() for m in members], axis=0)
  return t


def held_out(tag):
  t = pd.concat([table(tag, s) for s in ('eval', 'test')], ignore_index=True)
  t['period'] = np.where(pd.to_datetime(t.datetime).dt.year >= 2017, '2017-2021', '1995-2016')
  return t.set_index(KEYS)


def effect(full, abl):
  d = full[['y_true', 'period']].copy()
  d['e_full'] = (full.y_pred - full.y_true) ** 2
  d['e_abl'] = (abl.loc[full.index, 'y_pred'] - full.y_true) ** 2
  d = d.reset_index()
  rows = []
  for per, g in d.groupby('period'):
    s = g.groupby('site_id')[['e_full', 'e_abl']].agg(['sum', 'count'])
    sites = s.index.to_numpy()
    idx = RNG.integers(0, len(sites), (N_BOOT, len(sites)))
    n = s[('e_full', 'count')].to_numpy()
    f, a = s[('e_full', 'sum')].to_numpy(), s[('e_abl', 'sum')].to_numpy()
    boot = (a[idx].sum(1) - f[idx].sum(1)) / n[idx].sum(1)
    mf = g.e_full.mean()
    rows.append({'period': per, 'n_records': len(g), 'n_stations': len(sites), 'mse_full': mf,
                 'd_mse': g.e_abl.mean() - mf, 'lo': np.percentile(boot, 2.5), 'hi': np.percentile(boot, 97.5),
                 'd_pct': 100 * (g.e_abl.mean() - mf) / mf})
  return pd.DataFrame(rows)


if __name__ == '__main__':
  out = []
  for model, ftag, atag in (('transformer', 'abl_FULL', 'abl_AE'), ('gbm', 'abl_gbm_FULL_ens', 'abl_gbm_AE_ens')):
    e = effect(held_out(ftag), held_out(atag))
    e.insert(0, 'model', model)
    out.append(e)
  out = pd.concat(out, ignore_index=True)
  path = os.path.join(P.out_dir('aridity'), 'alphaearth_period.csv')
  out.to_csv(path, index=False)
  print(out.round(4).to_string())
  print('->', path)
