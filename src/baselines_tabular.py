# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Tabular baselines (linear, random forest, gradient boosting) for the benchmark.

Inputs are the SAME transformed examples the main model trains on (default:
the EMBFIX Transform output), with the 31-day sequences flattened into lagged
columns: 654 numeric inputs (the main model's float inputs) + a one-hot
landsat_type. The target is the transformed ET_corr, exactly as for the neural
models, so predictions go through the same eval_metrics path (mm/day
back-transform, smearing correction, intervals) and record tables share keys.

Protocol (documented for fairness):
  - hyper-parameters are chosen on the EVAL split (sites unseen in training),
    the same split the neural models use for early stopping;
  - small, fixed grids (TUNING_GRIDS), evaluated with one seed;
  - the chosen configuration is refit with seeds 142/143/144 (ridge is
    deterministic: one fit);
  - every fit writes record tables for train/eval/test to SB_DIR as
    record_table_{tag}_{split}_{date}.parquet, and the model + config to
    BASELINE_DIR/{tag}/.

No stratified land-use sampling or jitter (the neural pipeline uses both).
"""

import datetime
import itertools
import json
import os
import time

import numpy as np
import pandas as pd

import eval_metrics as evm


PROJECT_ROOT = evm.PROJECT_ROOT
BASELINE_DIR = os.path.join(PROJECT_ROOT, 'baselines')
SEEDS = (142, 143, 144)
SPLITS = ('train', 'eval', 'test')

TUNING_GRIDS = {
  'ridge': {'alpha': [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0]},
  'rf': {'n_estimators': [500], 'max_features': [0.33, 'sqrt'],
         'min_samples_leaf': [1, 5, 20]},
  # LightGBM; n_estimators is the cap, early stopping on eval picks the number of rounds
  'gbm': {'learning_rate': [0.03], 'num_leaves': [31, 63], 'min_child_samples': [20, 50],
          'colsample_bytree': [0.5, 0.8], 'subsample': [0.8], 'subsample_freq': [1],
          'reg_lambda': [1.0], 'n_estimators': [5000]},
}
EARLY_STOP_ROUNDS = 100


# ==============================================================================
# Data
# ==============================================================================
def model_feature_names():
  """The main model's float inputs, in its own order (lower-case names)."""
  from utility_common_vars import (
    prior_days, soil_layers, landsat_vars, vegetation_indices,
    site_meta_AlphaEarth_vars, site_meta_loc_clim_vars, site_meta_soil_var_types,
    datetime_var_names, metvar_names)
  soil = [f'{t}{l}' for t in site_meta_soil_var_types for l in range(soil_layers)]
  dt = [f'{v}_{d}' for v in datetime_var_names for d in range(prior_days + 1)]
  met = [f'{v}_{d}' for v in metvar_names for d in range(prior_days + 1)]
  names = (landsat_vars + vegetation_indices + site_meta_loc_clim_vars
           + site_meta_AlphaEarth_vars + soil + dt + met)
  return [n.lower() for n in names]


def load_split(split, examples_dir=None, tft_dir=None, batch_size=4096):
  """Transformed examples of one split -> (X frame, meta frame).

  meta: site_id, date (ms, str), landsat (int id), y_true (transformed ET).
  X: model float inputs + landsat_type one-hot (lt_0..lt_{vocab-1}).
  """
  import tensorflow as tf
  import tensorflow_transform as tft
  if examples_dir is None or tft_dir is None:
    p = next(iter(evm.member_paths().values()))
    examples_dir, tft_dir = p['examples'], p['tft_dir']
  spec_all = tft.TFTransformOutput(tft_dir).transformed_feature_spec()
  feats = model_feature_names()
  keys = feats + ['site_id', 'date_wo_hms', 'landsat_type', 'et_corr']
  missing = [k for k in keys if k not in spec_all]
  if missing:
    raise KeyError(f'not in the transformed spec: {missing[:10]}')
  spec = {k: spec_all[k] for k in keys}
  files = tf.io.gfile.glob(os.path.join(examples_dir, f'Split-{split}', '*'))
  ds = tf.data.TFRecordDataset(files, compression_type='GZIP').batch(batch_size)
  cols = {k: [] for k in keys}
  for raw in ds:
    parsed = tf.io.parse_example(raw, spec)
    n = int(raw.shape[0])
    for k in keys:
      cols[k].append(evm._first(parsed[k], n))
  data = {k: np.concatenate(v) for k, v in cols.items()}
  X = pd.DataFrame({k: data[k].astype(np.float32) for k in feats})
  lt = data['landsat_type'].astype(int)
  for v in range(3):                       # embed_landsat_type.vocab_limit = 3
    X[f'lt_{v}'] = (lt == v).astype(np.float32)
  meta = pd.DataFrame({
    'site_id': [s.decode() if isinstance(s, bytes) else s for s in data['site_id']],
    'date': data['date_wo_hms'].astype('int64').astype(str),
    'landsat': lt,
    'y_true': data['et_corr'].astype(float),
  })
  bad = ~np.isfinite(X.to_numpy()).all(axis=1)
  if bad.any():
    print(f'  [warn] {split}: {int(bad.sum())} rows with non-finite inputs set to 0')
    X = X.fillna(0.0).replace([np.inf, -np.inf], 0.0)
  print(f'  {split}: {len(X)} records x {X.shape[1]} inputs, {meta.site_id.nunique()} sites')
  return X, meta


def load_all(examples_dir=None, tft_dir=None):
  """{split: (X, meta)} for train / eval / test."""
  return {s: load_split(s, examples_dir, tft_dir) for s in SPLITS}


# ==============================================================================
# Models
# ==============================================================================
def make_model(kind, params, seed=0, n_jobs=-1):
  if kind == 'ridge':
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), Ridge(alpha=params['alpha']))
  if kind == 'rf':
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **params)
  if kind == 'gbm':
    import lightgbm as lgb
    return lgb.LGBMRegressor(random_state=seed, n_jobs=n_jobs, verbose=-1, **params)
  raise ValueError(kind)


def fit_model(kind, params, data, seed=0, n_jobs=-1):
  """Fit on train (GBM: early stopping on eval). Returns (model, info)."""
  Xtr, mtr = data['train']
  model = make_model(kind, params, seed, n_jobs)
  t0 = time.time()
  info = {}
  if kind == 'gbm':
    import lightgbm as lgb
    Xev, mev = data['eval']
    model.fit(Xtr, mtr['y_true'], eval_set=[(Xev, mev['y_true'])], eval_metric='l2',
              callbacks=[lgb.early_stopping(EARLY_STOP_ROUNDS, verbose=False)])
    info['best_iteration'] = int(model.best_iteration_ or params['n_estimators'])
  else:
    model.fit(Xtr, mtr['y_true'])
  info['fit_seconds'] = round(time.time() - t0, 1)
  return model, info


def predict_table(model, X, meta):
  """Record table in eval_metrics / eval_site_bootstrap format."""
  df = meta.copy()
  df['y_pred'] = model.predict(X).astype(float)
  return evm._add_record_keys(df)


def record_shap(model, X, meta):
  """Exact TreeSHAP per record for a LightGBM model (pred_contrib), in
  transformed space: one column per input (same names as X) plus
  expected_value; per record the row sums to the prediction. Keys
  site_id / date / landsat match the record tables."""
  c = model.predict(X, pred_contrib=True)
  df = pd.DataFrame(c[:, :-1], columns=X.columns)
  df.insert(0, 'expected_value', c[:, -1])
  for col in ('landsat', 'date', 'site_id'):
    df.insert(0, col, meta[col].to_numpy())
  return df


def record_shap_interventional(model, X, meta, background):
  """Interventional TreeSHAP (shap.TreeExplainer with a background sample), the
  tree-model counterpart of Expected Gradients: attributions are relative to
  the mean prediction over the same reference records, not to the tree's
  internal path statistics (record_shap). Needs the `shap` package. Columns as
  record_shap; per record the row sums to the prediction up to float error."""
  import shap
  explainer = shap.TreeExplainer(model, data=background, feature_perturbation='interventional',
                                 model_output='raw')
  values = explainer.shap_values(X, check_additivity=False)
  df = pd.DataFrame(np.asarray(values), columns=X.columns)
  df.insert(0, 'expected_value', float(np.ravel(explainer.expected_value)[0]))
  for col in ('landsat', 'date', 'site_id'):
    df.insert(0, col, meta[col].to_numpy())
  return df


def eval_mse(model, data):
  Xev, mev = data['eval']
  return float(np.mean((model.predict(Xev) - mev['y_true'].to_numpy()) ** 2))


# ==============================================================================
# Protocol: tune on eval, refit with seeds, write record tables
# ==============================================================================
def tune(kind, data, grid=None, seed=SEEDS[0], n_jobs=-1, out_dir=BASELINE_DIR):
  """Grid search on the eval split. Returns (best params, results frame)."""
  grid = grid or TUNING_GRIDS[kind]
  names = list(grid)
  rows, trials = [], []
  for values in itertools.product(*(grid[n] for n in names)):
    params = dict(zip(names, values))
    model, info = fit_model(kind, params, data, seed, n_jobs)
    mse = eval_mse(model, data)
    rows.append({**params, **info, 'eval_mse': mse})
    trials.append((mse, params, info))
    print(f'  {kind} {params} -> eval MSE {mse:.4f} ({info["fit_seconds"]} s)')
  res = pd.DataFrame(rows).sort_values('eval_mse')
  _, best, best_info = min(trials, key=lambda t: t[0])   # original Python types (int stays int)
  best = dict(best)
  if kind == 'gbm':                        # refits use the early-stopped number of rounds
    best['n_estimators'] = int(best_info['best_iteration'])
  os.makedirs(out_dir, exist_ok=True)
  res.to_csv(os.path.join(out_dir, f'tuning_{kind}.csv'), index=False)
  with open(os.path.join(out_dir, f'best_params_{kind}.json'), 'w') as f:
    json.dump(best, f, indent=1)
  print(f'  best {kind}: {best}')
  return best, res


def train_and_write(kind, params, data, seeds=SEEDS, n_jobs=-1, sb_dir=evm.SB_DIR,
                    out_dir=BASELINE_DIR, save_model=True):
  """Refit with each seed and write record tables for all splits.

  GBM refits use the tuned number of rounds without early stopping, so the
  eval split is not used again for fitting. Returns the list of tags.
  """
  stamp = datetime.datetime.now().strftime('%Y%m%d')
  seeds = (None,) if kind == 'ridge' else seeds
  tags = []
  for seed in seeds:
    tag = kind if seed is None else f'{kind}_s{seed}'
    p = dict(params)
    model = make_model(kind, p, seed or 0, n_jobs)
    t0 = time.time()
    Xtr, mtr = data['train']
    model.fit(Xtr, mtr['y_true'])
    secs = round(time.time() - t0, 1)
    for split in SPLITS:
      evm.save_record_table(predict_table(model, *data[split]), tag, split, sb_dir, stamp)
    if save_model:
      import joblib
      d = os.path.join(out_dir, tag)
      os.makedirs(d, exist_ok=True)
      joblib.dump(model, os.path.join(d, 'model.joblib'))
      with open(os.path.join(d, 'config.json'), 'w') as f:
        json.dump({'kind': kind, 'params': p, 'seed': seed, 'fit_seconds': secs,
                   'n_inputs': int(Xtr.shape[1]), 'feature_names': list(Xtr.columns)},
                  f, indent=1)
    print(f'  {tag}: fitted in {secs} s, eval MSE {eval_mse(model, data):.4f}')
    tags.append(tag)
  return tags


def neutralize(data, columns, ref='train'):
  """Copy of `data` with `columns` set to their `ref`-split mean in every split
  (input ablation; a constant column is never split on, so this equals
  dropping it, and matches the transformer ablations in ablation.py)."""
  missing = [c for c in columns if c not in data[ref][0].columns]
  if missing:
    raise KeyError(f'not tabular inputs: {missing[:10]}')
  means = data[ref][0][list(columns)].mean()
  out = {}
  for split, (X, meta) in data.items():
    X2 = X.copy()
    for c in columns:
      X2[c] = np.float32(means[c])
    out[split] = (X2, meta)
  return out


def gbm_ablations(data, names=None, params=None, seeds=SEEDS, n_jobs=-1, sb_dir=evm.SB_DIR):
  """Retrain the tuned GBM without input groups, as the transformer ablations
  (ablation.INPUT_ABLATIONS), 3 seeds each, plus a FULL control refit the same
  way. Writes record tables abl_gbm_{name}_s{seed}_{split}; configurations
  whose tables already exist are skipped. Returns {name: [tags]}."""
  import ablation as abl
  if params is None:
    with open(os.path.join(BASELINE_DIR, 'best_params_gbm.json')) as f:
      params = json.load(f)
  names = names or ['FULL'] + list(abl.INPUT_ABLATIONS)
  stamp = datetime.datetime.now().strftime('%Y%m%d')
  out = {}
  for name in names:
    d = data if name == 'FULL' else neutralize(data, abl.INPUT_ABLATIONS[name])
    out[name] = []
    for seed in seeds:
      tag = f'abl_gbm_{name}_s{seed}'
      out[name].append(tag)
      if all(evm.find_record_table(tag, s, sb_dir) for s in SPLITS):
        print(f'  [skip] {tag}')
        continue
      model = make_model('gbm', dict(params), seed, n_jobs)
      t0 = time.time()
      Xtr, mtr = d['train']
      model.fit(Xtr, mtr['y_true'])
      for split in SPLITS:
        evm.save_record_table(predict_table(model, *d[split]), tag, split, sb_dir, stamp)
      print(f'  {tag}: fitted in {time.time() - t0:.0f} s, eval MSE {eval_mse(model, d):.4f}')
  return out


def family_tags(kind, seeds=SEEDS):
  return [kind] if kind == 'ridge' else [f'{kind}_s{s}' for s in seeds]
