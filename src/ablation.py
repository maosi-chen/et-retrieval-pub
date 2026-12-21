# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Ablation study by retraining the EMBFIX transformer (3 seeds per config).

Two kinds of ablation, each compared against FULL (the unablated model
retrained through the same path, which also serves as a negative control vs
the pinned EMBFIX ensemble):

  input ablations (INPUT_ABLATIONS): the listed inputs are replaced inside the
      model by their train-split mean in transformed space (ConstantFill, see
      the hook in get_model_TRFM_ResMLP_LF_CGF_LMM_TDL). Architecture, sequence
      length, loss, Transform and serving signature stay identical; only the
      information is removed. Day-of-year inputs (dt_cos/dt_sin) are kept at
      every lag in the window ablations: they carry the date, not weather.
  component ablations (COMPONENT_ABLATIONS): model_config overrides that switch
      a component off (mixup, temporal-derivative loss, context gating), plus a
      stronger-mixup sensitivity run (LMMstrong). DANN is not ablated: its loss
      weight is already 0.0 in the current config. With AlphaEarth ablated (AE)
      the context gate, which is computed from it, becomes constant too.
  combined ablations (COMBINED_ABLATIONS): an input ablation plus model_config
      overrides (look-back windows with the temporal-derivative loss
      restricted to the kept days via loss.tdl_max_lag, and their all-input
      controls).

Training goes through train_direct.run_training on the EMBFIX Transform outputs
(no Transform rerun). Each config gets its own pipeline name
(seq_ET_TRFM_ResMLP_LF_CGF_LMM_TDL_EMBFIX_ABL_{name}); runs are recorded in
ABL_DIR/ablation_runs.json so an interrupted study resumes where it stopped.
Member tags for record tables / bootstrap: abl_{name}_s{seed}.
"""

import copy
import json
import os
import subprocess

import numpy as np
import pandas as pd

import eval_metrics as evm
from utility_common_vars import (
  NLDAS_variables,
  landsat_vars,
  metvar_names,
  prior_days,
  site_meta_AlphaEarth_vars,
  site_meta_soil_var_types,
  soil_layers,
  vegetation_indices,
)

PROJECT_ROOT = evm.PROJECT_ROOT
ABL_DIR = os.path.join(PROJECT_ROOT, 'ablations')
RUNS_JSON = os.path.join(ABL_DIR, 'ablation_runs.json')
MEANS_JSON = os.path.join(ABL_DIR, 'train_means.json')
SEEDS = (142, 143, 144)
DESC_MODEL = 'TRFM_ResMLP_LF_CGF_LMM_TDL_EMBFIX_ABL_{name}'

METVARS = [v.lower() for v in metvar_names]        # 14 incl. precipitation and soil moisture
SOILM = [v.lower() for v in NLDAS_variables]       # 3 NLDAS layers
SOIL = [f'{t}{l}' for t in site_meta_soil_var_types for l in range(soil_layers)]   # 54
ALPHAEARTH = [v.lower() for v in site_meta_AlphaEarth_vars]                       # 64
# day-0 Landsat observation: 7 bands incl. surface temperature + 3 VIs; the
# per-band central wavelengths (*_lambda) and the sensor embedding are kept
LANDSAT_OBS = ([v.lower() for v in landsat_vars if not v.endswith('_lambda')]
               + [v.lower() for v in vegetation_indices])                          # 10


def _lags(variables, first, last=prior_days):
  return [f'{v}_{d}' for v in variables for d in range(first, last + 1)]


INPUT_ABLATIONS = {
  # look-back window: keep day 0..k of all weather / soil-moisture variables
  'W21': _lags(METVARS, 22),
  'W14': _lags(METVARS, 15),
  'W7': _lags(METVARS, 8),
  'W3': _lags(METVARS, 4),
  'W1': _lags(METVARS, 2),
  'W0': _lags(METVARS, 1),
  # input groups (all 32 days for the dynamic ones)
  'SM': _lags(SOILM, 0),
  'S': list(SOIL),
  'S_SM': SOIL + _lags(SOILM, 0),
  'S_SM_W': SOIL + _lags(METVARS, 0),
  # remote-sensing groups
  'AE': list(ALPHAEARTH),
  'L': list(LANDSAT_OBS),
  'LST': ['surface_temperature'],
  # overpass-day weather only AND no soil moisture at any lag (day-0 NLDAS soil moisture is a
  # land-surface-model state that integrates antecedent weather, so W0 alone may not remove all memory)
  'W0_SM': sorted(set(_lags(METVARS, 1) + _lags(SOILM, 0))),
}

# (model_config path, value) overrides
COMPONENT_ABLATIONS = {
  'noLMM': [(('data_augmentation', 'mixup', 'mixup_prob'), 0.0)],
  'noTDL': [(('loss', 'lambda_tdl'), 0.0)],
  'noCGF': [(('input_feature_regularization', 'gate', 'type'), None)],
  # stronger mixup (sensitivity: rules out "the mixup was too weak")
  'LMMstrong': [(('data_augmentation', 'mixup', 'alpha'), 1.0),
                (('data_augmentation', 'mixup', 'mixup_prob'), 1.0)],
  # adaptive robust loss fixed at the squared-error limit
  # (shape parameter 1.999, the upper bound; scale still learned, so the minimizer is the conditional mean)
  'L2loss': [(('loss', 'adaptive', 'alpha_lo'), 1.999), (('loss', 'adaptive', 'alpha_hi'), 1.999),
             (('loss', 'adaptive', 'alpha_init'), 1.999)],
  # site-level input regularization switched off: Gaussian noise on AlphaEarth and soil, the soil and AlphaEarth
  # group dropout, and the site-constant joint dropout (AlphaEarth + soil + location/climate). The Landsat
  # (surface) group dropout and the branch dropouts are kept. Tests whether this regularization pulls peak
  # cropland ET toward regional means.
  'noSiteReg': [(('input_feature_regularization', 'alphaearth_noise_stddev'), 0.0),
                (('input_feature_regularization', 'soil_noise_stddev'), 0.0),
                (('input_feature_regularization', 'soil_dropout'), 0.0),
                (('input_feature_regularization', 'alphaearth_dropout'), 0.0),
                (('input_feature_regularization', 'siteconst_dropout'), 0.0)],
}

# look-back ablations with the TDL restricted to the kept days, plus matching controls with all
# inputs and the same TDL restriction. name -> (input ablation or None, [(model_config path, value)]).
# tdl_max_lag = k keeps TDL day pairs within days 0..k; k = 0 switches the TDL off (same as noTDL).
# Compare W1_tdl1 vs FULL_tdl1, W3_tdl3 vs FULL_tdl3, W0_noTDL vs noTDL.
COMBINED_ABLATIONS = {
  'W0_noTDL': ('W0', [(('loss', 'tdl_max_lag'), 0)]),
  'W1_tdl1': ('W1', [(('loss', 'tdl_max_lag'), 1)]),
  'W3_tdl3': ('W3', [(('loss', 'tdl_max_lag'), 3)]),
  'FULL_tdl1': (None, [(('loss', 'tdl_max_lag'), 1)]),
  'FULL_tdl3': (None, [(('loss', 'tdl_max_lag'), 3)]),
  # land-use balanced batch sampling switched off; the groups are sampled
  # in proportion to their record counts through the same pipeline (train_run_fn.py, inputs.input_fn)
  'noSTRAT': (None, [(('stratified_sampling',), False)]),
}

ORDER = ['FULL', 'W0', 'W1', 'W7', 'SM', 'S', 'S_SM', 'S_SM_W', 'W3', 'W14', 'W21',
         'noLMM', 'noTDL', 'noCGF', 'AE', 'L', 'LST', 'LMMstrong',
         'W0_SM', 'W0_noTDL', 'W1_tdl1', 'W3_tdl3', 'FULL_tdl1', 'FULL_tdl3', 'L2loss', 'noSTRAT', 'noSiteReg']


def member_tags(name, seeds=SEEDS):
  return [f'abl_{name}_s{s}' for s in seeds]


# ==============================================================================
# Train-split means (the constants used for input ablation)
# ==============================================================================
def train_means(examples_dir, tft_dir, keys=None, batch_size=4096, cache=MEANS_JSON,
                refresh=False):
  """Mean of each ablatable input over the transformed TRAIN split (one pass).

  Cached to `cache`; the cache is reused unless refresh=True or keys are missing.
  """
  import tensorflow as tf
  import tensorflow_transform as tft
  keys = sorted(set(keys or [k for v in INPUT_ABLATIONS.values() for k in v]))
  if cache and os.path.exists(cache) and not refresh:
    with open(cache) as f:
      means = json.load(f)
    if all(k in means for k in keys):
      return means
  spec_all = tft.TFTransformOutput(tft_dir).transformed_feature_spec()
  missing = [k for k in keys if k not in spec_all]
  if missing:
    raise KeyError(f'not in the transformed spec: {missing[:10]}')
  spec = {k: spec_all[k] for k in keys}
  files = tf.io.gfile.glob(os.path.join(examples_dir, 'Split-train', '*'))
  ds = tf.data.TFRecordDataset(files, compression_type='GZIP').batch(batch_size)
  sums, n = {k: 0.0 for k in keys}, 0
  for raw in ds:
    parsed = tf.io.parse_example(raw, spec)
    m = int(raw.shape[0])
    for k in keys:
      sums[k] += float(np.nansum(evm._first(parsed[k], m)))
    n += m
  means = {k: sums[k] / max(n, 1) for k in keys}
  if cache:
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, 'w') as f:
      json.dump(means, f, indent=1)
  print(f'  train means of {len(keys)} inputs from {n} records')
  return means


# ==============================================================================
# Configs
# ==============================================================================
def _set(d, path, value, create=False):
  for p in path[:-1]:
    d = d[p]
  if path[-1] not in d and not create:
    raise KeyError(f'model_config has no {".".join(path)}')
  d[path[-1]] = value


def make_train_config(name, seed, means=None, train_config_fsn='train_config.json',
                      model_config_fsn='model_config.json'):
  """Full train_config for one ablation config and seed (repository configs)."""
  import config_init
  if (name != 'FULL' and name not in INPUT_ABLATIONS and name not in COMPONENT_ABLATIONS
      and name not in COMBINED_ABLATIONS):
    raise ValueError(f'unknown ablation {name!r}; choose from {ORDER}')
  tc, _ = config_init.init_fn_model_train({'train_config': train_config_fsn,
                                           'model_config': model_config_fsn,
                                           'desc_model': DESC_MODEL.format(name=name)})
  tc = copy.deepcopy(tc)
  tc['shuffle_seed'] = int(seed)
  mc = tc['model_config']
  if name in INPUT_ABLATIONS:
    if means is None:
      raise ValueError('input ablations need the train means (train_means(...))')
    mc['ablation'] = {'name': name, 'values': {k: float(means[k]) for k in INPUT_ABLATIONS[name]}}
  elif name in COMPONENT_ABLATIONS:
    for path, value in COMPONENT_ABLATIONS[name]:
      _set(mc, path, value)
  elif name in COMBINED_ABLATIONS:
    base, overrides = COMBINED_ABLATIONS[name]
    if base is not None:
      if means is None:
        raise ValueError('input ablations need the train means (train_means(...))')
      mc['ablation'] = {'name': name, 'values': {k: float(means[k]) for k in INPUT_ABLATIONS[base]}}
    for path, value in overrides:
      _set(mc, path, value, create=True)   # tdl_max_lag is optional in model_config
  return tc


# ==============================================================================
# Run registry + training
# ==============================================================================
def load_runs(path=RUNS_JSON):
  if os.path.exists(path):
    with open(path) as f:
      return json.load(f)
  return {}


def _save_runs(runs, path=RUNS_JSON):
  os.makedirs(os.path.dirname(path), exist_ok=True)
  tmp = path + '.tmp'
  with open(tmp, 'w') as f:
    json.dump(runs, f, indent=1)
  os.replace(tmp, path)


def _finished(run):
  return bool(run) and os.path.exists(os.path.join(run['serving_dir'], 'saved_model.pb'))


def train_all(names=ORDER, seeds=SEEDS, examples_dir=None, tft_dir=None, means=None,
              runs_path=RUNS_JSON):
  """Train every (config, seed) not finished yet; returns the run registry.

  A run counts as finished when its serving dir holds a SavedModel; anything
  else (interrupted, failed) is retrained on the next call.
  """
  import train_direct
  if examples_dir is None or tft_dir is None:
    examples_dir, tft_dir = train_direct.transform_paths()
  if means is None and any(n in INPUT_ABLATIONS for n in names):
    means = train_means(examples_dir, tft_dir)
  runs = load_runs(runs_path)
  for name in names:
    for seed in seeds:
      tag = f'abl_{name}_s{seed}'
      if _finished(runs.get(tag)):
        print(f'[skip] {tag}: {runs[tag]["serving_dir"]}')
        continue
      print(f'\n===== {tag}')
      tc = make_train_config(name, seed, means)
      runs[tag] = train_direct.run_training(tc, examples_dir, tft_dir)
      runs[tag].update({'name': name, 'seed': int(seed)})
      _save_runs(runs, runs_path)
      import gc
      import tensorflow as tf
      tf.keras.backend.clear_session()
      gc.collect()
  return runs


# ==============================================================================
# Evaluation
# ==============================================================================
def metrics_path(name):
  """Newest metrics csv written by evaluate for config `name` (or None)."""
  import glob
  files = sorted(glob.glob(os.path.join(evm.EVAL_DIR, f'abl_{name}_ens', f'metrics_abl_{name}_ens_*.csv')))
  return files[-1] if files else None


def evaluate_one(name, splits=('train', 'eval', 'test'), runs_path=RUNS_JSON):
  """eval_metrics.evaluate for one config (3-seed ensemble, smearing,
  intervals); member record tables that already exist are reused."""
  runs = load_runs(runs_path)
  members = {t: runs[t]['serving_dir'] for t in member_tags(name) if _finished(runs.get(t))}
  if len(members) < len(SEEDS):
    print(f'[skip] {name}: {len(members)}/{len(SEEDS)} runs finished')
    return None
  return evm.evaluate(members, list(splits), f'abl_{name}_ens', land_use=evm.site_land_use())


def evaluate_all(runs=None, names=ORDER, splits=('train', 'eval', 'test'), isolate=True,
                 redo=False):
  """Evaluate every config; returns {name: (metrics frame, None)}.

  isolate : run each config in a fresh Python process, so the memory of the
            loaded SavedModels is released after every config (one long process
            loading ~40 models can be killed for running out of memory).
  redo    : re-evaluate configs whose metrics csv already exists (default:
            reuse it). Member record tables are reused either way.
  """
  import sys
  out = {}
  here = os.path.dirname(os.path.abspath(__file__))
  for name in names:
    if not redo and metrics_path(name):
      print(f'[done] {name}: {os.path.basename(metrics_path(name))}')
    elif isolate:
      print(f'===== evaluating {name} (separate process)')
      code = f'import ablation; ablation.evaluate_one({name!r}, {tuple(splits)!r})'
      res = subprocess.run([sys.executable, '-c', code], cwd=here, capture_output=True, text=True)
      lines = [l for l in res.stdout.splitlines() if l.startswith(('  [saved]', '[skip]', '  predicting'))]
      print('\n'.join(lines[-8:]))
      if res.returncode != 0:
        print(f'[error] {name}: exit code {res.returncode}\n{res.stderr[-3000:]}')
        continue
    else:
      import gc
      evaluate_one(name, splits)
      gc.collect()
    if metrics_path(name):
      out[name] = (pd.read_csv(metrics_path(name)), None)
  return out
