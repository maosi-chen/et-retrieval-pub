# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Held-out station checks: distance to the nearest training station, per-station interval coverage, and the
transformer vs gradient boosting comparison by period (review: spatial independence of the site split, conditional
coverage, AlphaEarth period).

  heldout_stations.csv   per held-out station: split, land use, nearest training station and great-circle distance
                         (km), records, RMSE of the transformer and gradient boosting (mm/day, smearing-corrected),
                         transformed-space MSE of both, coverage of the transformer 90% interval (validation intervals
                         recalibrated leaving the station out, as in subgroup_analysis.py)
  heldout_distance.csv   pooled validation + test metrics after excluding stations closer than 0, 10, 25, 50 km to a
                         training station; delta MSE = gradient boosting minus transformer (transformed space) with a
                         95% station-bootstrap interval; Spearman correlations of distance with the per-station metrics
                         (95% station-bootstrap interval)
  heldout_coverage.csv   record-level and per-station (mean, median, min, max, stations < 0.80) 90% coverage by split
  heldout_period.csv     delta MSE (gradient boosting minus transformer) for records before 2017 and 2017-2021

Delta MSE is defined as in the paired bootstrap of Table 1 (eval_site_bootstrap.grouped_site_bootstrap): each model's
MSE is the mean over its three runs (seeds 142-144) of the run MSE, in transformed space; RMSE in mm/day is that of
the smearing-corrected ensemble. Station bootstrap: 2000 resamples, seed 0, runs fixed; the delta MSE is the
record-weighted mean over the resampled stations.
Inputs : record_table_{embfix_ens,gbm_ens}_{train,eval,test}_*.parquet (newest), station_info_lu.csv,
         embfix_ens/intervals_embfix_ens.json
Output : metrics/model_eval/heldout_checks/
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import _paths as P
import subgroup_analysis as sa

OUT = P.out_dir('heldout_checks')
N_BOOT, SEED = 2000, 0
SEEDS = (142, 143, 144)
THRESHOLDS_KM = (0, 10, 25, 50)
EARTH_RADIUS_KM = 6371.0


def great_circle_km(lat1, lon1, lat2, lon2):
  lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
  a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
  return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def records():
  """Held-out records with transformer and gradient boosting predictions and the transformer 90% interval."""
  cal = sa.evm.load_intervals(os.path.join(P.EVAL_DIR, 'embfix_ens', 'intervals_embfix_ens.json'))
  out = []
  for split in ('eval', 'test'):
    t = pd.read_parquet(sa.newest('embfix_ens', split))
    lo, hi = sa.bounds(t, cal, 0.9, loso=(split == 'eval'))
    t = t.assign(inside=(t.y_true_mm >= lo) & (t.y_true_mm <= hi), split=split)
    g = pd.read_parquet(sa.newest('gbm_ens', split))[['key', 'y_pred_mmsm'] + [f'pred_gbm_s{s}' for s in SEEDS]]
    t = t.merge(g.rename(columns={'y_pred_mmsm': 'g_mm'}), on='key', validate='one_to_one')
    # transformed-space squared error, averaged over the three runs of each model
    t['sq_t'] = np.mean([(t[f'pred_embfix_s{s}'] - t.y_true) ** 2 for s in SEEDS], axis=0)
    t['sq_g'] = np.mean([(t[f'pred_gbm_s{s}'] - t.y_true) ** 2 for s in SEEDS], axis=0)
    out.append(t[['key', 'site_id', 'split', 'year', 'y_true', 'y_true_mm', 'y_pred_mmsm', 'g_mm', 'sq_t', 'sq_g',
                  'inside']])
  d = pd.concat(out, ignore_index=True)
  return d.assign(se_t=(d.y_pred_mmsm - d.y_true_mm) ** 2, se_g=(d.g_mm - d.y_true_mm) ** 2,
                  dd=lambda x: x.sq_g - x.sq_t)


def stations(d):
  st = pd.read_csv(P.STATIONS, index_col='Site ID')
  train = pd.read_parquet(sa.newest('embfix_ens', 'train'), columns=['site_id']).site_id.unique()
  tr = st.loc[train]
  rows = []
  for (site, split), x in d.groupby(['site_id', 'split']):
    dist = great_circle_km(st.Latitude[site], st.Longitude[site], tr.Latitude.values, tr.Longitude.values)
    rows.append({'site_id': site, 'split': split, 'land_use': st['General classification'][site],
                 'nearest_training_station': tr.index[dist.argmin()], 'distance_km': dist.min(),
                 'n_records': len(x), 'rmse_transformer': np.sqrt(x.se_t.mean()),
                 'rmse_gbm': np.sqrt(x.se_g.mean()), 'mse_transformer': x.sq_t.mean(), 'mse_gbm': x.sq_g.mean(),
                 'delta_mse': x.dd.mean(), 'coverage90': x.inside.mean()})
  return pd.DataFrame(rows).sort_values(['split', 'distance_km'])


def station_bootstrap_mean(d, col, rng):
  g = d.groupby('site_id')[col].agg(['sum', 'count'])
  idx = rng.integers(0, len(g), (N_BOOT, len(g)))
  boot = g['sum'].values[idx].sum(1) / g['count'].values[idx].sum(1)
  return d[col].mean(), *np.percentile(boot, [2.5, 97.5])


def distance_table(d, s, rng):
  rows = []
  for thr in THRESHOLDS_KM:
    keep = s[s.distance_km >= thr]
    x = d[d.site_id.isin(keep.site_id)]
    xt = x[x.split == 'test']
    dm, lo, hi = station_bootstrap_mean(x, 'dd', rng)
    rows.append({'statistic': f'distance >= {thr} km', 'n_stations': len(keep),
                 'n_test_stations': int((keep.split == 'test').sum()), 'n_records': len(x),
                 'rmse_transformer': np.sqrt(x.se_t.mean()), 'rmse_transformer_test': np.sqrt(xt.se_t.mean()),
                 'rmse_gbm': np.sqrt(x.se_g.mean()), 'rmse_gbm_test': np.sqrt(xt.se_g.mean()),
                 'value': dm, 'lo': lo, 'hi': hi})
  for col in ('rmse_transformer', 'rmse_gbm', 'delta_mse'):
    rho, p = spearmanr(s.distance_km, s[col])
    idx = rng.integers(0, len(s), (N_BOOT, len(s)))
    boot = [spearmanr(s.distance_km.values[i], s[col].values[i])[0] for i in idx]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    rows.append({'statistic': f'spearman distance vs {col}', 'n_stations': len(s), 'value': rho, 'lo': lo,
                 'hi': hi, 'p_value': p})
  return pd.DataFrame(rows)


def coverage_table(d, s):
  rows = []
  for split in ('eval', 'test'):
    c = s[s.split == split].coverage90
    rows.append({'split': split, 'n_stations': len(c), 'record_coverage': d[d.split == split].inside.mean(),
                 'station_mean': c.mean(), 'station_median': c.median(), 'station_min': c.min(),
                 'station_max': c.max(), 'stations_below_0.80': int((c < 0.8).sum())})
  return pd.DataFrame(rows)


def period_table(d, rng):
  rows = []
  for name, x in (('1995-2016', d[d.year < 2017]), ('2017-2021', d[d.year >= 2017])):
    dm, lo, hi = station_bootstrap_mean(x, 'dd', rng)
    rows.append({'period': name, 'n_records': len(x), 'n_stations': x.site_id.nunique(),
                 'mse_transformer': x.sq_t.mean(), 'mse_gbm': x.sq_g.mean(), 'delta_mse': dm, 'lo': lo, 'hi': hi})
  return pd.DataFrame(rows)


if __name__ == '__main__':
  rng = np.random.default_rng(SEED)
  d = records()
  s = stations(d)
  tables = {'heldout_stations': s, 'heldout_distance': distance_table(d, s, rng),
            'heldout_coverage': coverage_table(d, s), 'heldout_period': period_table(d, rng)}
  for name, t in tables.items():
    t.to_csv(os.path.join(OUT, f'{name}.csv'), index=False)
    print(f'\n{name}\n' + t.round(3).to_string(index=False))
  print('\nsaved in', OUT)
