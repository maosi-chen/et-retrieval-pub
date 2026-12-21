# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Model evaluation metrics for one model or a seed ensemble.

Works on per-record prediction tables ("record tables", one per model and
split: site_id, date, landsat, y_true, y_pred, err, sq, datetime, year, key).
A model's table is either read from disk (looked up by tag) or built by
predict_records(model_uri, split): a forward pass straight from a pushed
SavedModel. It feeds the RAW seq_ET_v4 TFRecords to the model's own
`transform_features` and `serving_default` signatures, so the model is always
paired with the Transform it was trained with.

combine_members() merges 1..n model tables record by record (n > 1 adds the
ensemble mean); slice_metrics() scores each model (and the ensemble) by
land-use slice in transformed ('trfm') and mm/day ('orig') space, with a
site-clustered bootstrap CI.

'orig_smear' adds the retransformation (smearing) correction: back-transforming
a transformed-space prediction gives roughly the conditional median of ET, not
its mean; fit_smearing / apply_smearing correct that with train residuals.

mm/day: tables built by predict_records() carry the raw ET_corr (y_true_mm)
and the model's own target scaling (yj_mean / yj_std, recovered exactly from
the transform_features output). Tables without them fall back to the module
constants.

Outputs (under PROJECT_ROOT):
  record tables : metrics/site_bootstrap/record_table_{tag}_{split}_{date}.parquet
                  (read by eval_site_bootstrap.py --compare / --group-a / --group-b)
  metrics       : metrics/model_eval/{run_tag}/metrics_{run_tag}_{date}.csv
                  + member_summary_{run_tag}_{date}.csv (ensembles only)

CLI:
  python eval_metrics.py --run-tag embfix_ens --split train eval test --baseline
  python eval_metrics.py --run-tag <tag> --split eval test --model-uri <serving dir>

TensorFlow is imported lazily, so the metric functions run without it.
"""

import argparse
import datetime
import glob
import os

import numpy as np
import pandas as pd

import project_paths


# ==============================================================================
# Configuration
# ==============================================================================
PROJECT_ROOT = project_paths.PROJECT_ROOT
SB_DIR = os.path.join(PROJECT_ROOT, 'metrics', 'site_bootstrap')
EVAL_DIR = os.path.join(PROJECT_ROOT, 'metrics', 'model_eval')
V4_ROOT = os.path.join(PROJECT_ROOT, 'data', 'merged_sitesplit', 'seq_ET_v4')

# ET_corr target transform: Yeo-Johnson (fixed lambda, preprocessing_fn.py)
# then z-score of the YJ values with train-split statistics.
ET_CORR_LAMBDA = -0.277053987874681
ET_CORR_MEAN_POST_YJ = 0.8073816895484924
ET_CORR_STDEV_POST_YJ = 0.4498158395290375

# Pinned ensemble: tag -> (pipeline, model id, Transform artifact id).
# EMBFIX3: the transformer of the paper, seeds 142/143/144.
EMBFIX3 = {
  'embfix_s142': ('seq_ET_TRFM_ResMLP_LF_CGF_LMM_TDL_EMBFIX', '1791958932', '6'),
  'embfix_s143': ('seq_ET_TRFM_ResMLP_LF_CGF_LMM_TDL_EMBFIX', '1791963610', '6'),
  'embfix_s144': ('seq_ET_TRFM_ResMLP_LF_CGF_LMM_TDL_EMBFIX', '1791970617', '6'),
}
BASELINE = EMBFIX3
BASELINE_TAG = 'embfix_ens'

# Land-use slices, by class name (None = all records).
LUT_SLICES = {
  'Croplands': ['Croplands'],
  'Grasslands': ['Grasslands'],
  'Shrublands': ['Shrublands'],
  'Forests': ['Evergreen Forests', 'Mixed Forests'],
  'Wetland/Riparian': ['Wetland/Riparian'],
  'All': None,
}

METRIC_NAMES = ('r2', 'nse', 'mse', 'rmse', 'rrmse', 'mae', 'mbe',
                'kge', 'kge_r', 'kge_beta', 'kge_gamma')
CI_METRICS = ('rmse', 'r2', 'nse', 'kge', 'mbe')
# divide by the observed mean, which is ~0 in transformed space
MEAN_RATIO_METRICS = ('rrmse', 'kge', 'kge_beta')
ENSEMBLE = 'ensemble'


def member_paths(project_root=PROJECT_ROOT, members=None):
  """tag -> {'pipeline', 'model_uri', 'tft_dir', 'examples'} for pinned models
  (default: the current BASELINE)."""
  members = BASELINE if members is None else members
  out = {}
  for tag, (pipe, model_id, tf_id) in members.items():
    transform = os.path.join(project_root, 'local_pipeline', pipe, 'Transform')
    out[tag] = {
      'pipeline': pipe,
      'model_uri': os.path.join(project_root, 'serving', pipe, model_id),
      'tft_dir': os.path.join(transform, 'transform_graph', tf_id),
      'examples': os.path.join(transform, 'transformed_examples', tf_id),
    }
  return out


def latest_model_uri(pipeline_name, project_root=PROJECT_ROOT):
  """Newest pushed SavedModel of a pipeline (same rule as eval_site_bootstrap)."""
  served = glob.glob(os.path.join(project_root, 'serving', pipeline_name, '*'))
  if not served:
    raise FileNotFoundError(f'no pushed model under serving/{pipeline_name}')
  return max(served, key=os.path.getctime)


# ==============================================================================
# Target transform
# ==============================================================================
def yeo_johnson(x, lmbda):
  """Forward Yeo-Johnson for a fixed lambda (numpy, matches scipy)."""
  x = np.asarray(x, dtype=float)
  pos = x >= 0
  y = np.empty_like(x)
  y[pos] = (np.log1p(x[pos]) if abs(lmbda) < 1e-12
            else (np.power(x[pos] + 1.0, lmbda) - 1.0) / lmbda)
  y[~pos] = (-np.log1p(-x[~pos]) if abs(lmbda - 2.0) < 1e-12
             else -(np.power(1.0 - x[~pos], 2.0 - lmbda) - 1.0) / (2.0 - lmbda))
  return y


def inverse_yeo_johnson(y, lmbda):
  """Inverse of yeo_johnson for a fixed lambda (numpy)."""
  y = np.asarray(y, dtype=float)
  pos = y >= 0
  x = np.empty_like(y)
  x[pos] = (np.expm1(y[pos]) if abs(lmbda) < 1e-12
            else np.power(y[pos] * lmbda + 1.0, 1.0 / lmbda) - 1.0)
  x[~pos] = (-np.expm1(-y[~pos]) if abs(lmbda - 2.0) < 1e-12
             else 1.0 - np.power(1.0 - y[~pos] * (2.0 - lmbda), 1.0 / (2.0 - lmbda)))
  return x


def to_mm_per_day(z, mean=ET_CORR_MEAN_POST_YJ, stdev=ET_CORR_STDEV_POST_YJ,
                  lmbda=ET_CORR_LAMBDA):
  """Transformed (z-scored YJ) ET_corr -> original units."""
  return inverse_yeo_johnson(np.asarray(z, dtype=float) * stdev + mean, lmbda)


def fit_target_scaling(y_mm, z, lmbda=ET_CORR_LAMBDA):
  """Recover a model's (yj_mean, yj_stdev) from paired raw / transformed labels.

  z = (YJ(y_mm) - mean) / stdev is linear in YJ(y_mm), so a least-squares fit
  is exact up to float32 rounding. Returns (mean, stdev, max abs residual).
  """
  yj = yeo_johnson(y_mm, lmbda)
  a = np.column_stack([np.asarray(z, dtype=float), np.ones(len(yj))])
  (stdev, mean), *_ = np.linalg.lstsq(a, yj, rcond=None)
  resid = float(np.max(np.abs(a @ np.array([stdev, mean]) - yj)))
  return float(mean), float(stdev), resid


# ==============================================================================
# Retransformation (smearing) correction for mm/day
# ==============================================================================
# The model predicts z ~ E[g(ET) | x] in transformed space. Back-transforming
# that point, g^-1(z), is exact as a conversion but estimates (roughly) the
# conditional MEDIAN of ET, not its mean: g^-1 is convex here, so by Jensen
# g^-1(E[g(ET)]) < E[ET] and mm/day predictions come out low, most at high ET.
# Duan's smearing estimates the mean instead: E[ET | x] ~ mean_i g^-1(z + r_i),
# over the model's residuals r_i in transformed space. Residuals are taken from
# the TRAIN split only, binned by predicted level (their spread grows with ET),
# and stored as quantiles, so the correction is a small constant table that
# applies to any site, including unseen ones.
SMEAR_QUANTILES = np.linspace(0.0025, 0.9975, 200)


def fit_smearing(table, n_bins=5, quantiles=SMEAR_QUANTILES, source=''):
  """Smearing correction from a TRAIN-split table (combine_members output or a
  single record table): residual quantiles per bin of predicted z.

  Returns a JSON-serialisable dict: edges (bin edges on predicted z),
  residual_quantiles [n_bins][n_q], target scaling (mean, stdev, lambda),
  n_records and source.
  """
  z = table['y_pred'].to_numpy(dtype=float)
  r = table['y_true'].to_numpy(dtype=float) - z
  edges = np.quantile(z, np.linspace(0, 1, n_bins + 1))
  edges[0], edges[-1] = -np.inf, np.inf
  qs = []
  for i in range(n_bins):
    m = (z >= edges[i]) & (z < edges[i + 1])
    qs.append(np.quantile(r[m], quantiles).tolist())
  mean, stdev = (float(table['yj_mean'].iloc[0]), float(table['yj_std'].iloc[0])) \
    if 'yj_mean' in table else (ET_CORR_MEAN_POST_YJ, ET_CORR_STDEV_POST_YJ)
  return {
    'method': 'binned empirical smearing (Duan 1983) on transformed-space residuals',
    'edges': [float(e) for e in edges],
    'residual_quantiles': qs,
    'yj_mean': mean, 'yj_std': stdev, 'lambda': ET_CORR_LAMBDA,
    'n_records': int(len(z)), 'source': source,
  }


def apply_smearing(z, smearing, chunk=200_000):
  """Transformed predictions -> bias-corrected mm/day (estimate of E[ET | x]).
  Works chunk-wise, so it can be used on gridded predictions of any size."""
  z = np.asarray(z, dtype=float).reshape(-1)
  edges = np.asarray(smearing['edges'], dtype=float)
  qs = [np.asarray(q, dtype=float) for q in smearing['residual_quantiles']]
  mean, stdev, lmbda = smearing['yj_mean'], smearing['yj_std'], smearing['lambda']
  out = np.empty_like(z)
  bins = np.clip(np.searchsorted(edges, z, side='right') - 1, 0, len(qs) - 1)
  for start in range(0, len(z), chunk):
    sl = slice(start, start + chunk)
    zb, bb = z[sl], bins[sl]
    res = np.empty_like(zb)
    for i, q in enumerate(qs):
      m = bb == i
      if m.any():
        res[m] = to_mm_per_day(zb[m][:, None] + q[None, :], mean, stdev, lmbda).mean(axis=1)
    out[sl] = res
  return out


def save_smearing(smearing, path):
  import json
  os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
  with open(path, 'w') as f:
    json.dump(smearing, f, indent=1)
  print(f'  [saved] {path}')
  return path


def load_smearing(path):
  import json
  with open(path) as f:
    return json.load(f)


# ==============================================================================
# Prediction intervals (split conformal on held-out sites)
# ==============================================================================
# Intervals must hold at UNSEEN sites, where most of the error is a site-level
# offset the models cannot know about. So they are calibrated on residuals of
# held-out sites (the eval split), not on train residuals (too narrow) and
# not on the seed spread.
# The band is a pair of residual quantiles in transformed space, where errors
# are roughly homoscedastic; its endpoints are back-transformed exactly
# (quantiles survive a monotone transform), which makes the mm/day interval
# asymmetric and wider at high ET by itself.
# Guarantee: marginal coverage at new sites exchangeable with the calibration
# sites; per-site coverage still varies with each site's label offset.
PI_LEVELS = (0.8, 0.9, 0.95)


def _pi_key(level):
  return f'{float(level):.2f}'


def _conformal_bounds(r, level):
  """Finite-sample split-conformal lower/upper residual quantiles."""
  r = np.asarray(r, dtype=float)
  n, a = len(r), 1.0 - float(level)
  lo = np.quantile(r, max(np.floor((n + 1) * a / 2) / n, 0.0), method='lower')
  hi = np.quantile(r, min(np.ceil((n + 1) * (1 - a / 2)) / n, 1.0), method='higher')
  return float(lo), float(hi)


def fit_intervals(table, levels=PI_LEVELS, source=''):
  """Interval calibration from a HELD-OUT-SITE table (combine_members output of
  the eval split): transformed-space residual quantiles per level."""
  r = table['y_true'].to_numpy(dtype=float) - table['y_pred'].to_numpy(dtype=float)
  mean, stdev = (float(table['yj_mean'].iloc[0]), float(table['yj_std'].iloc[0])) \
    if 'yj_mean' in table else (ET_CORR_MEAN_POST_YJ, ET_CORR_STDEV_POST_YJ)
  return {
    'method': 'split conformal on transformed-space residuals of held-out sites',
    'levels': {_pi_key(l): list(_conformal_bounds(r, l)) for l in levels},
    'yj_mean': mean, 'yj_std': stdev, 'lambda': ET_CORR_LAMBDA,
    'n_records': int(len(r)), 'n_sites': int(table['site_id'].nunique()),
    'source': source,
  }


def apply_intervals(z, cal, level=0.9):
  """Transformed predictions -> (lower, upper) interval in mm/day."""
  z = np.asarray(z, dtype=float).reshape(-1)
  lo, hi = cal['levels'][_pi_key(level)]
  args = (cal['yj_mean'], cal['yj_std'], cal['lambda'])
  return to_mm_per_day(z + lo, *args), to_mm_per_day(z + hi, *args)


def add_interval_columns(table, cal):
  """Adds pi<level>_lo / pi<level>_hi (mm/day) for every calibrated level."""
  out = table.copy()
  for key in cal['levels']:
    lo, hi = apply_intervals(out['y_pred'], cal, float(key))
    tag = f'pi{int(round(float(key) * 100))}'
    out[f'{tag}_lo'], out[f'{tag}_hi'] = lo, hi
  return out


def interval_coverage(table, cal, split, land_use=None, loso=False, n_boot=1000,
                      seed=0, slices=LUT_SLICES):
  """Coverage report per level and scope (land-use slices + top 10% of ET).

  loso=True recalibrates leaving each site out (use it for the calibration
  split itself, otherwise its coverage is in-sample). Columns: level, scope,
  n_sites, n_records, coverage, coverage_lo/hi (site bootstrap), per-site
  coverage median / min, sites_below_70pct, median and mean width (mm/day).
  """
  df = table.reset_index(drop=True).copy()
  if land_use is not None:
    df['land_use_type'] = df['site_id'].map(land_use)
  elif 'land_use_type' not in df:
    df['land_use_type'] = np.nan
  y = df['y_true_mm'].to_numpy(dtype=float)
  z = df['y_pred'].to_numpy(dtype=float)
  r = df['y_true'].to_numpy(dtype=float) - z
  sites = df['site_id'].to_numpy()
  levels = [float(k) for k in cal['levels']]
  bounds = {}
  for lvl in levels:
    lo_mm, hi_mm = np.empty(len(df)), np.empty(len(df))
    if loso:
      args = (cal['yj_mean'], cal['yj_std'], cal['lambda'])
      for s in np.unique(sites):
        m = sites == s
        qlo, qhi = _conformal_bounds(r[~m], lvl)
        lo_mm[m], hi_mm[m] = to_mm_per_day(z[m] + qlo, *args), to_mm_per_day(z[m] + qhi, *args)
    else:
      lo_mm, hi_mm = apply_intervals(z, cal, lvl)
    bounds[lvl] = (lo_mm, hi_mm)

  scopes = {name: (df['land_use_type'].isin(c).to_numpy() if c is not None
                   else np.ones(len(df), bool)) for name, c in slices.items()}
  scopes['top 10% ET'] = y > np.quantile(y, 0.9)
  rng = np.random.default_rng(seed)
  rows = []
  for lvl, (lo_mm, hi_mm) in bounds.items():
    inside = (y >= lo_mm) & (y <= hi_mm)
    width = hi_mm - lo_mm
    for name, m in scopes.items():
      if not m.any():
        continue
      cov_site = pd.Series(inside[m]).groupby(sites[m]).agg(['sum', 'size'])
      row = {'tvt_split': split, 'level': lvl, 'scope': name,
             'n_sites': len(cov_site), 'n_records': int(m.sum()),
             'coverage': float(inside[m].mean()),
             'site_cov_median': float((cov_site['sum'] / cov_site['size']).median()),
             'site_cov_min': float((cov_site['sum'] / cov_site['size']).min()),
             'sites_below_70pct': int(((cov_site['sum'] / cov_site['size']) < 0.7).sum()),
             'width_median_mm': float(np.median(width[m])),
             'width_mean_mm': float(np.mean(width[m])),
             'loso': loso}
      if n_boot and len(cov_site) > 1:
        k, n = cov_site['sum'].to_numpy(), cov_site['size'].to_numpy()
        idx = rng.integers(0, len(k), (n_boot, len(k)))
        draws = k[idx].sum(1) / n[idx].sum(1)
        row['coverage_lo'], row['coverage_hi'] = np.percentile(draws, [2.5, 97.5])
      rows.append(row)
  return pd.DataFrame(rows)


def save_intervals(cal, path):
  return save_smearing(cal, path)


def load_intervals(path):
  return load_smearing(path)


# ==============================================================================
# Metrics
# ==============================================================================
def compute_metrics(y_true, y_pred):
  """r2 is the squared Pearson correlation; nse is
  1 - MSE / var(y_true). KGE uses the SD ratio for gamma (Gupta et al., 2009)."""
  y_true = np.asarray(y_true, dtype=float)
  y_pred = np.asarray(y_pred, dtype=float)
  n = len(y_true)
  out = {'n_records': n}
  if n < 2:
    return {**out, **{m: np.nan for m in METRIC_NAMES}}
  err = y_pred - y_true
  mse = float(np.mean(err ** 2))
  mean_t, mean_p = float(np.mean(y_true)), float(np.mean(y_pred))
  sd_t, sd_p = float(np.std(y_true)), float(np.std(y_pred))
  r = float(np.corrcoef(y_true, y_pred)[0, 1]) if sd_t > 0 and sd_p > 0 else np.nan
  beta = mean_p / mean_t if mean_t != 0 else np.nan
  gamma = sd_p / sd_t if sd_t > 0 else np.nan
  kge = (1.0 - np.sqrt((r - 1) ** 2 + (beta - 1) ** 2 + (gamma - 1) ** 2)
         if np.isfinite([r, beta, gamma]).all() else np.nan)
  out.update({
    'r2': r ** 2 if np.isfinite(r) else np.nan,
    'nse': 1.0 - mse / sd_t ** 2 if sd_t > 0 else np.nan,
    'mse': mse,
    'rmse': float(np.sqrt(mse)),
    # rrmse, kge_beta (and so kge) divide by the observed mean: only meaningful
    # in 'orig' space. slice_metrics() blanks them in 'trfm' space, where the
    # mean is ~0 by construction.
    'rrmse': float(np.sqrt(mse)) / mean_t if mean_t != 0 else np.nan,
    'mae': float(np.mean(np.abs(err))),
    'mbe': float(np.mean(err)),
    'kge': kge, 'kge_r': r, 'kge_beta': beta, 'kge_gamma': gamma,
  })
  return out


def site_bootstrap_ci(site_id, y_true, y_pred, metrics=CI_METRICS,
                      n_boot=1000, seed=0):
  """Percentile 95% CI of `metrics`, resampling whole sites with replacement."""
  site_id = np.asarray(site_id)
  y_true = np.asarray(y_true, dtype=float)
  y_pred = np.asarray(y_pred, dtype=float)
  groups = list(pd.Series(np.arange(len(site_id))).groupby(site_id).indices.values())
  if len(groups) < 2:
    return {m: (np.nan, np.nan) for m in metrics}
  rng = np.random.default_rng(seed)
  draws = {m: np.empty(n_boot) for m in metrics}
  for b in range(n_boot):
    idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
    res = compute_metrics(y_true[idx], y_pred[idx])
    for m in metrics:
      draws[m][b] = res[m]
  return {m: tuple(np.nanpercentile(draws[m], [2.5, 97.5])) for m in metrics}


# ==============================================================================
# Record tables
# ==============================================================================
def _signature_caller(fn):
  """Call a SavedModel signature with one positional string batch, whatever
  its keyword argument is named."""
  _, kwargs_spec = fn.structured_input_signature
  arg = next(iter(kwargs_spec)) if kwargs_spec else None
  return (lambda s: fn(**{arg: s})) if arg else fn


def _first(t, n):
  """[n, ...] tensor / SparseTensor -> 1-D numpy of the first value per row."""
  import tensorflow as tf
  if isinstance(t, tf.sparse.SparseTensor):
    t = tf.sparse.to_dense(t)
  return np.asarray(t).reshape(n, -1)[:, 0]


def _add_record_keys(df):
  """err / sq / datetime / year / key, exactly as eval_site_bootstrap.py, so
  tables from both sources join on `key`."""
  df['err'] = df['y_pred'] - df['y_true']
  df['sq'] = df['err'] ** 2
  df['datetime'] = pd.to_datetime(df['date'].astype('int64'), unit='ms')
  df['year'] = df['datetime'].dt.year.astype('Int64')
  occ = df.groupby(['site_id', 'date', 'landsat']).cumcount()
  df['key'] = (df['site_id'] + '|' + df['date'] + '|'
               + df['landsat'].astype(str) + '|' + occ.astype(str))
  if df['key'].duplicated().any():
    raise ValueError('record key is not unique')
  return df


def predict_records(model_uri, split, v4_root=V4_ROOT, batch_size=512):
  """Record table for one SavedModel and split, from the raw seq_ET_v4 files.

  y_true  : transformed label from the model's own `transform_features`
  y_pred  : `serving_default` et_output (transformed space)
  y_true_mm, land_use_type : read from the raw records
  yj_mean / yj_std : the model's target scaling, fitted from (y_true_mm, y_true)
  """
  import tensorflow as tf
  loaded = tf.saved_model.load(model_uri)
  for sig in ('serving_default', 'transform_features'):
    if sig not in loaded.signatures:
      raise KeyError(f'{model_uri} has no {sig!r} signature '
                     f'(has: {list(loaded.signatures)})')
  serve = _signature_caller(loaded.signatures['serving_default'])
  transform = _signature_caller(loaded.signatures['transform_features'])

  files = sorted(glob.glob(os.path.join(v4_root, split, '*.tfrecord.gz')))
  if not files:
    raise FileNotFoundError(f'no raw TFRecords under {os.path.join(v4_root, split)}')
  raw_spec = {'Site_ID': tf.io.FixedLenFeature([], tf.string),
              'land_use_type': tf.io.FixedLenFeature([], tf.string),
              'ET_corr': tf.io.FixedLenFeature([], tf.float32)}
  ds = tf.data.TFRecordDataset(files, compression_type='GZIP',
                               num_parallel_reads=8).batch(batch_size)
  print(f'  predicting {split}: {len(files)} file(s) with {model_uri}')
  frames = []
  for serialized in ds:
    n = int(serialized.shape[0])
    raw = tf.io.parse_example(serialized, raw_spec)
    feats = transform(serialized)
    if 'et_corr' not in feats:
      raise KeyError("transform_features returned no 'et_corr' (label); "
                     "cannot build y_true for this model")
    frames.append(pd.DataFrame({
      'site_id': [s.decode() for s in raw['Site_ID'].numpy()],
      'date': _first(feats['date_wo_hms'], n).astype('int64').astype(str),
      'landsat': _first(feats['landsat_type'], n).astype(int),
      'land_use_type': [s.decode() for s in raw['land_use_type'].numpy()],
      'y_true': _first(feats['et_corr'], n).astype(float),
      'y_true_mm': raw['ET_corr'].numpy().astype(float),
      'y_pred': _first(serve(serialized)['et_output'], n).astype(float),
    }))
  df = _add_record_keys(pd.concat(frames, ignore_index=True))
  mean, stdev, resid = fit_target_scaling(df['y_true_mm'], df['y_true'])
  if resid > 1e-3:
    print(f'  [warn] target scaling fit residual {resid:.2e} in YJ units: '
          f'the label transform is not the expected YJ(lambda)+z-score')
  df['yj_mean'], df['yj_std'] = mean, stdev
  df['model_uri'] = model_uri
  print(f'  {len(df)} records, {df["site_id"].nunique()} sites; '
        f'target scaling mean={mean:.6f} sd={stdev:.6f}')
  return df


def find_record_table(tag, split, sb_dir=SB_DIR):
  """Newest clean record table of a tag, or None.

  Only record_table_{tag}_{split}_{YYYYMMDD}.parquet matches exactly: a looser
  glob would also catch other tags that merely start with this one (e.g.
  'embfix_ens_test_test_...' for tag 'embfix_ens', split 'test'). Newest by
  the date stamp.
  """
  import re
  rx = re.compile(rf'record_table_{re.escape(tag)}_{re.escape(split)}_(\d{{8}})\.parquet$')
  hits = []
  for path in glob.glob(os.path.join(sb_dir, f'record_table_{tag}_{split}_*.parquet')):
    m = rx.search(os.path.basename(path))
    if m:
      hits.append((m.group(1), path))
  return max(hits)[1] if hits else None


def save_record_table(df, tag, split, sb_dir=SB_DIR, stamp=None):
  stamp = stamp or datetime.datetime.now().strftime('%Y%m%d')
  os.makedirs(sb_dir, exist_ok=True)
  path = os.path.join(sb_dir, f'record_table_{tag}_{split}_{stamp}.parquet')
  df.to_parquet(path, index=False)
  print(f'  [saved] {path}')
  return path


def member_table(tag, split, model_uri=None, sb_dir=SB_DIR, v4_root=V4_ROOT,
                 rebuild=False, save=True):
  """One model's record table for a split.

  Reuses the newest record_table_{tag}_{split}_*.parquet if there is one
  (unless rebuild=True). Otherwise predicts from `model_uri` and, with save,
  writes the table for reuse. Raises if there is neither a table nor a model.
  """
  path = None if rebuild else find_record_table(tag, split, sb_dir)
  if path:
    print(f'  {split:5s} {tag:28s} {os.path.basename(path)}')
    return pd.read_parquet(path)
  if model_uri is None:
    raise FileNotFoundError(
      f'no record table for tag={tag!r} split={split!r} in {sb_dir} and no '
      f'model_uri to predict from')
  df = predict_records(model_uri, split, v4_root)
  if save:
    save_record_table(df, tag, split, sb_dir)
  return df


def combine_members(tables, smearing=None):
  """Merge model tables record by record.

  With a smearing dict (fit_smearing), also adds the bias-corrected mm/day
  columns pred_mmsm_<tag> and y_pred_mmsm.

  tables: tag -> record table, all on the same records and target scale.
  Returns one frame with y_true, y_true_mm, pred_<tag> / pred_mm_<tag> per
  model and, for more than one model, the ensemble mean as y_pred / y_pred_mm
  (+ pred_sd, the member spread). For a single model y_pred is that model's.
  """
  tags = list(tables)
  ref = tables[tags[0]].set_index('key').sort_index()
  if ref.index.duplicated().any():
    raise ValueError(f'{tags[0]}: duplicate record keys')
  out = ref.drop(columns=[c for c in ('y_pred', 'err', 'sq') if c in ref]).copy()

  def _scaling(t):
    if 'yj_mean' in t:
      return float(t['yj_mean'].iloc[0]), float(t['yj_std'].iloc[0])
    return ET_CORR_MEAN_POST_YJ, ET_CORR_STDEV_POST_YJ

  zs = []
  for tag in tags:
    t = tables[tag].set_index('key').sort_index()
    if not t.index.equals(ref.index):
      raise ValueError(f'{tag}: records differ from {tags[0]}')
    gap = float(np.max(np.abs(t['y_true'].to_numpy() - ref['y_true'].to_numpy())))
    if gap > 1e-4:
      raise ValueError(
        f'{tag}: y_true differs from {tags[0]} by up to {gap:.2e} -- different '
        f'target scaling (data version). Score these models separately and '
        f'compare in orig space instead of combining them.')
    mean, stdev = _scaling(t)
    z = t['y_pred'].to_numpy(dtype=float)
    out[f'pred_{tag}'] = z
    out[f'pred_mm_{tag}'] = to_mm_per_day(z, mean, stdev)
    if smearing is not None:
      out[f'pred_mmsm_{tag}'] = apply_smearing(z, smearing)
    zs.append(z)

  mean, stdev = _scaling(ref)
  if 'y_true_mm' not in out:
    out['y_true_mm'] = to_mm_per_day(out['y_true'], mean, stdev)
  z = np.mean(zs, axis=0)
  out['y_pred'] = z                       # ensemble mean in transformed space
  out['y_pred_mm'] = to_mm_per_day(z, mean, stdev)
  if smearing is not None:
    out['y_pred_mmsm'] = apply_smearing(z, smearing)
  out['pred_sd'] = np.std(zs, axis=0, ddof=1) if len(zs) > 1 else 0.0
  out['err'] = out['y_pred'] - out['y_true']
  out['sq'] = out['err'] ** 2
  return out.reset_index()


def model_tags(table):
  """Model tags present in a combine_members() table."""
  return [c[len('pred_'):] for c in table.columns
          if c.startswith('pred_') and not c.startswith(('pred_mm_', 'pred_mmsm_'))
          and c != 'pred_sd']


def site_land_use(v4_root=V4_ROOT, splits=('train', 'eval', 'test')):
  """site_id -> land_use_type name, from the raw seq_ET_v4 TFRecords.

  Land use is constant per site; a site with more than one value raises
  because slicing would be ambiguous.
  """
  import tensorflow as tf
  spec = {'Site_ID': tf.io.FixedLenFeature([], tf.string),
          'land_use_type': tf.io.FixedLenFeature([], tf.string)}
  def _parse(serialized):   # named, not a lambda: AutoGraph cannot parse inline lambdas here
    return tf.io.parse_example(serialized, spec)

  rows = []
  for split in splits:
    files = glob.glob(os.path.join(v4_root, split, '*.tfrecord.gz'))
    if not files:
      print(f'  [warn] no raw files under {os.path.join(v4_root, split)}')
      continue
    ds = (tf.data.TFRecordDataset(files, compression_type='GZIP', num_parallel_reads=8)
          .batch(1024).map(_parse))
    for b in ds.as_numpy_iterator():
      rows.append(pd.DataFrame({'site_id': [s.decode() for s in b['Site_ID']],
                                'land_use_type': [s.decode() for s in b['land_use_type']]}))
  df = pd.concat(rows).drop_duplicates()
  multi = df.groupby('site_id')['land_use_type'].nunique()
  if (multi > 1).any():
    raise ValueError(f'sites with more than one land_use_type: {list(multi[multi > 1].index)}')
  return df.set_index('site_id')['land_use_type']


# ==============================================================================
# Sliced metrics
# ==============================================================================
# ft_space -> (observed column, prediction column for the ensemble / single
# model, prediction column prefix per member)
FT_SPACES = {
  'trfm': ('y_true', 'y_pred', 'pred_'),
  'orig': ('y_true_mm', 'y_pred_mm', 'pred_mm_'),
  'orig_smear': ('y_true_mm', 'y_pred_mmsm', 'pred_mmsm_'),   # smearing-corrected
}


def _model_columns(table, space):
  """label -> prediction column in `space`. The ensemble row only for n > 1."""
  _, ens_col, prefix = FT_SPACES[space]
  tags = model_tags(table)
  cols = {t: f'{prefix}{t}' for t in tags}
  if len(tags) > 1:
    cols = {ENSEMBLE: ens_col, **cols}
  return cols


def slice_metrics(table, split, land_use=None, slices=LUT_SLICES,
                  ft_spaces=('trfm', 'orig', 'orig_smear'), n_boot=1000, ci_models=None,
                  seed=0):
  """Metrics per land-use slice for every model in a combine_members() table.

  land_use  : site_id -> land_use_type; optional if the table already has a
              land_use_type column (tables from predict_records do)
  n_boot    : site-clustered bootstrap draws for <metric>_lo / _hi (0 = none)
  ci_models : models that get CIs; default the ensemble, or the single model
  Returns a long frame: model, tvt_split, lut_split, ft_space, n_sites,
  n_records, METRIC_NAMES, <metric>_lo, <metric>_hi.
  """
  df = table.copy()
  if land_use is not None:
    df['land_use_type'] = df['site_id'].map(land_use)
  elif 'land_use_type' not in df:
    df['land_use_type'] = np.nan
  missing = df.loc[df['land_use_type'].isna(), 'site_id'].unique()
  if len(missing):
    print(f'  [warn] {len(missing)} site(s) without land use, kept only in "All"')
  ft_spaces = [sp for sp in ft_spaces if sp != 'orig_smear' or 'y_pred_mmsm' in df]
  models_any = _model_columns(df, 'trfm')
  if ci_models is None:
    ci_models = (ENSEMBLE,) if ENSEMBLE in models_any else tuple(models_any)

  rows = []
  for lut_name, classes in slices.items():
    part = df if classes is None else df[df['land_use_type'].isin(classes)]
    if part.empty:
      continue
    for space in ft_spaces:
      y_true = part[FT_SPACES[space][0]].to_numpy(dtype=float)
      for model, col in _model_columns(df, space).items():
        y_pred = part[col].to_numpy(dtype=float)
        row = {'model': model, 'tvt_split': split, 'lut_split': lut_name,
               'ft_space': space, 'n_sites': int(part['site_id'].nunique()),
               **compute_metrics(y_true, y_pred)}
        if n_boot and model in ci_models:
          for m, (lo, hi) in site_bootstrap_ci(part['site_id'].to_numpy(), y_true, y_pred,
                                               n_boot=n_boot, seed=seed).items():
            row[f'{m}_lo'], row[f'{m}_hi'] = lo, hi
        if space == 'trfm':
          for m in MEAN_RATIO_METRICS:
            row[m] = np.nan
            if f'{m}_lo' in row:
              row[f'{m}_lo'] = row[f'{m}_hi'] = np.nan
        rows.append(row)
  return pd.DataFrame(rows)


def member_summary(metrics_df, metrics=('r2', 'nse', 'rmse', 'mae', 'mbe', 'kge')):
  """Ensemble value next to the member mean and SD, per split/slice/space."""
  keys = ['tvt_split', 'lut_split', 'ft_space']
  ens = metrics_df[metrics_df['model'] == ENSEMBLE].set_index(keys)
  mem = metrics_df[metrics_df['model'] != ENSEMBLE].groupby(keys)[list(metrics)]
  out = ens[['n_sites', 'n_records'] + list(metrics)].add_prefix('ens_')
  out = out.join(mem.mean().add_prefix('mem_mean_')).join(mem.std().add_prefix('mem_sd_'))
  return out.reset_index()


def evaluate(members, splits, run_tag, out_dir=None, sb_dir=SB_DIR, v4_root=V4_ROOT,
             n_boot=1000, land_use=None, rebuild=False, save=True, smearing='train',
             intervals='eval'):
  """End to end for one model or an ensemble.

  smearing : 'train' (default) fits the mm/day retransformation correction on
             these models' TRAIN split (predicting it if needed) and adds the
             'orig_smear' metrics; a dict / JSON path reuses a stored one;
             None skips it. Saved as smearing_{run_tag}.json in the output dir.
  intervals: 'eval' (default) calibrates prediction intervals on these models'
             EVAL split (held-out sites), adds pi80/pi90/pi95 _lo/_hi columns
             (mm/day) to every table and writes a coverage report per split
             (the eval split itself is scored leave-one-site-out); a dict / JSON
             path reuses a stored calibration; None skips it.
  Returns (metrics, tables); with intervals the coverage frame is in
  evaluate.last_coverage.

  members : tag -> model_uri or None. None = an existing record table must
            exist for that tag; a model_uri is used when no table exists yet
            (or rebuild=True). One entry = single-model evaluation.
  run_tag : name of this evaluation (e.g. 'embfix_ens', or the model tag)
  Returns (metrics frame, {split: combined table}). With save: model tables
  built here and (ensembles only) the combined table go to sb_dir as record
  tables; metrics go to {out_dir or EVAL_DIR/run_tag}/metrics_{run_tag}_{date}.csv.
  """
  stamp = datetime.datetime.now().strftime('%Y%m%d')
  out_dir = out_dir or os.path.join(EVAL_DIR, run_tag)
  if isinstance(smearing, str) and smearing != 'train':
    smearing = load_smearing(smearing)
  elif smearing == 'train':
    train_tables = {tag: member_table(tag, 'train', uri, sb_dir, v4_root, rebuild, save)
                    for tag, uri in members.items()}
    smearing = fit_smearing(combine_members(train_tables),
                            source=f'train split of {", ".join(members)}')
    if save:
      save_smearing(smearing, os.path.join(out_dir, f'smearing_{run_tag}.json'))
  if isinstance(intervals, str) and intervals != 'eval':
    intervals = load_intervals(intervals)
  elif intervals == 'eval':
    eval_tables = {tag: member_table(tag, 'eval', uri, sb_dir, v4_root, rebuild, save)
                   for tag, uri in members.items()}
    intervals = fit_intervals(combine_members(eval_tables),
                              source=f'eval split of {", ".join(members)}')
    if save:
      save_intervals(intervals, os.path.join(out_dir, f'intervals_{run_tag}.json'))
  frames, tables, coverage = [], {}, []
  for split in splits:
    member_tables = {tag: member_table(tag, split, uri, sb_dir, v4_root, rebuild, save)
                     for tag, uri in members.items()}
    table = combine_members(member_tables, smearing)
    if intervals is not None:
      table = add_interval_columns(table, intervals)
    tables[split] = table
    if save and len(members) > 1:
      save_record_table(table, run_tag, split, sb_dir, stamp)
    if land_use is None and 'land_use_type' not in table:
      land_use = site_land_use(v4_root)
    frames.append(slice_metrics(table, split, land_use, n_boot=n_boot))
    if intervals is not None:
      calib_split = intervals.get('source', '').startswith(f'{split} split')
      coverage.append(interval_coverage(table, intervals, split, land_use,
                                        loso=calib_split, n_boot=n_boot))
  metrics = pd.concat(frames, ignore_index=True)
  evaluate.last_coverage = pd.concat(coverage, ignore_index=True) if coverage else None
  if save and coverage:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'interval_coverage_{run_tag}_{stamp}.csv')
    evaluate.last_coverage.to_csv(path, index=False)
    print(f'  [saved] {path}')
  if save:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'metrics_{run_tag}_{stamp}.csv')
    metrics.to_csv(path, index=False)
    print(f'  [saved] {path}')
    if len(members) > 1:
      path = os.path.join(out_dir, f'member_summary_{run_tag}_{stamp}.csv')
      member_summary(metrics).to_csv(path, index=False)
      print(f'  [saved] {path}')
  return metrics, tables


# ==============================================================================
# CLI
# ==============================================================================
def main():
  parser = argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--run-tag', required=True,
                      help='name of this evaluation (output folder and file names)')
  parser.add_argument('--split', nargs='+', default=['eval', 'test'],
                      choices=['train', 'eval', 'test'])
  src = parser.add_mutually_exclusive_group(required=True)
  src.add_argument('--member', nargs='+', metavar='TAG',
                   help='models with existing record tables (several = ensemble); '
                        'EMBFIX3 tags also know their model_uri as a fallback')
  src.add_argument('--baseline', action='store_true',
                   help='the current pinned baseline ensemble (EMBFIX3)')
  src.add_argument('--model-uri', help='one pushed SavedModel dir (single model)')
  src.add_argument('--latest', metavar='PIPELINE',
                   help='the newest pushed model of this pipeline (single model)')
  parser.add_argument('--sb-dir', default=SB_DIR)
  parser.add_argument('--out-dir', default=None)
  parser.add_argument('--v4-root', default=V4_ROOT)
  parser.add_argument('-B', '--n-boot', type=int, default=1000)
  parser.add_argument('--rebuild', action='store_true',
                      help='predict again even if a record table exists')
  parser.add_argument('--intervals', default='eval',
                      help="prediction intervals: 'eval' (calibrate on the models' eval "
                           "split, default), an intervals_*.json path, or 'none'")
  parser.add_argument('--smearing', default='train',
                      help="mm/day retransformation correction: 'train' (fit on the "
                           "models' train split, default), a smearing_*.json path, or 'none'")
  parser.add_argument('--no-save', action='store_true')
  args = parser.parse_args()

  if args.member or args.baseline:
    known = member_paths(members=EMBFIX3)
    tags = list(BASELINE) if args.baseline else args.member
    members = {t: known[t]['model_uri'] if t in known else None for t in tags}
  else:
    uri = args.model_uri or latest_model_uri(args.latest)
    members = {args.run_tag: uri}

  metrics, _ = evaluate(members, args.split, args.run_tag, args.out_dir, args.sb_dir,
                        args.v4_root, args.n_boot, rebuild=args.rebuild,
                        save=not args.no_save,
                        smearing=None if args.smearing == 'none' else args.smearing,
                        intervals=None if args.intervals == 'none' else args.intervals)
  pd.set_option('display.width', 220)
  head = ENSEMBLE if len(members) > 1 else next(iter(members))
  show = ['tvt_split', 'lut_split', 'ft_space', 'n_sites', 'n_records',
          'r2', 'nse', 'rmse', 'rmse_lo', 'rmse_hi', 'mbe', 'kge']
  print(metrics[metrics['model'] == head][show].to_string(
    index=False, float_format=lambda v: f'{v:.4f}'))
  if len(members) > 1:
    print('\n' + member_summary(metrics).to_string(index=False,
                                                   float_format=lambda v: f'{v:.4f}'))


if __name__ == '__main__':
  main()
