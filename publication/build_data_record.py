# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Build the data record (Zenodo, cited as Chen, 2026a) that accompanies the manuscript.

Output: <DATA_ROOT>/publication/data_record/ with
  stations.csv                      160 stations: metadata, aridity index, ecosystem, split, record counts
  extracted_predictors_targets.*    all 21,106 records: raw (untransformed) predictors and target ET (parquet, csv.gz)
  data_dictionary.csv               every column: group, model input or not, units, source, license
  predictions/predictions_{split}.* per record: observed ET, transformer (3 seeds + ensemble, transformed and
                                    mm/day, smearing-corrected, 80/90/95% conformal intervals), gradient boosting,
                                    random forest, GRU, ridge regression, local OpenET SSEBop (openet-ssebop 0.7.1)
  predictions/ablations/            per-record predictions of every ablation run in the paper (input of the
                                    paired bootstraps; parquet as written by eval_metrics)
  evaluation/                       tables behind all figures and tables (metrics, bootstraps, attributions,
                                    subgroup and cell analyses, OpenET comparisons as summary statistics)
  model_weights/                    gradient boosting (3 seeds) and ridge regression models, smearing and
                                    interval calibration files; the transformer SavedModels and Transform graph are copied in separately
  checksums.sha256                  SHA-256 of every file

Excluded for license reasons (see README): the four WorldClim climate normals (redistribution requires
permission) and per-record values of the official OpenET products (OpenET terms of service; summary statistics
are included). MSWEP precipitation (CC BY-NC 4.0) is kept, so the predictor table is licensed CC BY-NC 4.0.

Run (analysis environment, no GPU):  python publication/build_data_record.py
"""
import glob
import hashlib
import os
import re
import shutil

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get('ET_DATA_ROOT', os.path.dirname(REPO))
DATA = os.path.join(ROOT, 'data')
EVAL = os.path.join(ROOT, 'metrics', 'model_eval')
SB = os.path.join(ROOT, 'metrics', 'site_bootstrap')
OUT = os.path.join(ROOT, 'publication', 'data_record')
TFR = os.path.join(DATA, 'merged_sitesplit', 'seq_ET_v4')
SPLITS = ('train', 'eval', 'test')
SPLIT_NAME = {'train': 'training', 'eval': 'validation', 'test': 'test'}
LANDSAT = {0: 'L7', 1: 'L5', 2: 'L8'}           # sensor code used in the record tables
EXCLUDE_COLS = ['clim_prec', 'clim_tavg', 'clim_tmax', 'clim_tmin']   # WorldClim: no redistribution
UNITS = {'ET_obs': 'mm day-1', 'ET_corr': 'mm day-1', 'tmax': 'degC', 'tmin': 'degC', 'vp': 'Pa', 'vpd': 'kPa',
         'eto': 'mm day-1', 'surface_solar_radiation_downwards_sum': 'J m-2 day-1',
         'surface_thermal_radiation_downwards_sum': 'J m-2 day-1', 'surface_pressure': 'Pa',
         'u_component_of_wind_10m': 'm s-1', 'v_component_of_wind_10m': 'm s-1', 'precipitation': 'mm day-1',
         'SoilM_0_10cm': 'kg m-2 (water in the layer)', 'SoilM_10_40cm': 'kg m-2 (water in the layer)',
         'SoilM_40_200cm': 'kg m-2 (water in the layer)', 'dt_cos': '-', 'dt_sin': '-',
         'Surface_Temperature': 'K', 'elevation': 'm', 'latitude': 'degree', 'longitude': 'degree',
         'clay': 'g kg-1', 'sand': 'g kg-1', 'silt': 'g kg-1', 'bdod': 'cg cm-3', 'cec': 'mmol(c) kg-1',
         'phh2o': 'pH x 10', 'ocd': 'hg m-3', 'soc': 'dg kg-1', 'nitrogen': 'cg kg-1'}

MODEL_INPUT_SCALARS = {'Blue', 'Green', 'Red', 'NIR', 'SWIR_1', 'SWIR_2', 'Surface_Temperature', 'EVI', 'NDTI',
                       'NDVIv', 'latitude', 'elevation'}
SEQ_VARS = ['tmax', 'tmin', 'vp', 'vpd', 'eto', 'surface_solar_radiation_downwards_sum',
            'surface_thermal_radiation_downwards_sum', 'u_component_of_wind_10m', 'v_component_of_wind_10m',
            'surface_pressure', 'precipitation', 'SoilM_0_10cm', 'SoilM_10_40cm', 'SoilM_40_200cm',
            'dt_cos', 'dt_sin']


def newest(tag, split):
  pat = re.compile(rf'^record_table_{re.escape(tag)}_{split}_\d{{8}}\.parquet$')
  fs = sorted(f for f in os.listdir(SB) if pat.match(f))
  return os.path.join(SB, fs[-1]) if fs else None


# ------------------------------------------------------------------------------------------------ extracted table
def read_tfrecords():
  import tensorflow as tf
  first = next(iter(tf.data.TFRecordDataset(glob.glob(os.path.join(TFR, 'train', '*.tfrecord.gz'))[:1],
                                            compression_type='GZIP')))
  ex = tf.train.Example.FromString(first.numpy()).features.feature
  spec = {}
  for k, v in ex.items():
    kind = v.WhichOneof('kind')
    spec[k] = tf.io.FixedLenFeature([], {'float_list': tf.float32, 'int64_list': tf.int64,
                                         'bytes_list': tf.string}[kind])
  frames = []
  for split in SPLITS:
    files = sorted(glob.glob(os.path.join(TFR, split, '*.tfrecord.gz')))
    ds = tf.data.TFRecordDataset(files, compression_type='GZIP').batch(4096)
    parts = []
    for raw in ds:
      p = tf.io.parse_example(raw, spec)
      parts.append({k: (v.numpy().astype(str) if v.dtype == tf.string else v.numpy()) for k, v in p.items()})
    d = pd.DataFrame({k: np.concatenate([q[k] for q in parts]) for k in spec})
    d['split'] = SPLIT_NAME[split]
    frames.append(d)
  return pd.concat(frames, ignore_index=True)


def tidy_extracted(d):
  d = d.drop(columns=[c for c in EXCLUDE_COLS if c in d.columns])
  d['date'] = pd.to_datetime(d.date_wo_hms, unit='ms').dt.strftime('%Y-%m-%d')
  d = d.rename(columns={'Site_ID': 'site_id', 'landsat_type': 'landsat_sensor', 'ET_corr': 'ET_obs'})
  d['record_id'] = d.site_id + '_' + d.date + '_' + d.landsat_sensor
  ids = ['record_id', 'site_id', 'date', 'landsat_sensor', 'split', 'land_use_type', 'ET_obs']
  seq_target = [f'ET_corr_{i}' for i in range(32)]

  def order_key(c):
    m = re.match(r'^(.*)_(\d+)$', c)
    return (m.group(1), int(m.group(2))) if m and m.group(1) in SEQ_VARS + ['ET_corr'] else (c, -1)
  rest = sorted([c for c in d.columns if c not in ids + seq_target + ['date_wo_hms']], key=order_key)
  return d[ids + seq_target + rest].sort_values(['site_id', 'date', 'landsat_sensor']).reset_index(drop=True)


def dictionary(d):
  def describe(c):
    base = re.sub(r'_\d+$', '', c)
    lag = re.search(r'_(\d+)$', c)
    lagtxt = ''
    if lag and base in SEQ_VARS + ['ET_corr']:
      k = int(lag.group(1))
      lagtxt = ' (overpass day)' if k == 0 else f' ({k} day{"s" if k > 1 else ""} before the overpass)'
    model_input = c == 'landsat_sensor'
    if base in SEQ_VARS or c in MODEL_INPUT_SCALARS or re.match(r'^A\d{2}$', c) or \
       re.match(r'^(clay|sand|silt|bdod|cec|phh2o|ocd|soc|nitrogen)_lyr\d$', c) or c.endswith('_lambda'):
      model_input = True
    src, lic, txt = '', 'CC BY 4.0', ''
    if c in ('record_id', 'site_id', 'date', 'landsat_sensor', 'split', 'land_use_type'):
      src, txt = 'this study / Volk et al. (2023b, 2023c)', {
        'record_id': 'record identifier <site_id>_<date>_<landsat_sensor>', 'site_id': 'station identifier',
        'date': 'Landsat overpass date (UTC), YYYY-MM-DD', 'landsat_sensor': 'Landsat sensor (L5, L7, L8)',
        'split': 'site-based data split', 'land_use_type': 'station land cover class (not a model input)'}[c]
    elif c == 'ET_obs' or base == 'ET_corr':
      src, txt = 'Volk et al. (2023c)', 'energy-balance-corrected daily ET, mm/day' + (
        ' (target of the temporal derivative loss; -9999 = missing)' if base == 'ET_corr' else ' (prediction target)') + lagtxt
    elif c in ('Blue', 'Green', 'Red', 'NIR', 'SWIR_1', 'SWIR_2'):
      src, txt = 'Landsat Collection 2 Level-2 (EROS Center, 2020a-c)', f'{c} surface reflectance of the station pixel, overpass day'
    elif c == 'Surface_Temperature':
      src, txt = 'Landsat Collection 2 Level-2 (EROS Center, 2020a-c)', 'surface temperature of the station pixel, overpass day'
    elif c.endswith('_lambda') or c.endswith('_width'):
      src, txt = 'Landsat sensor specifications', 'band central wavelength' if c.endswith('_lambda') else \
                 'band width (not a model input)'
    elif c in ('EVI', 'NDTI', 'NDVIv', 'ARVI', 'DFI', 'MSAVI2', 'NBR', 'NDVI', 'TVI', 'greenNDVI'):
      src = 'derived from Landsat reflectance'
      txt = {'NDVIv': 'near-infrared reflectance of vegetation (NIRv)'}.get(c, f'{c} vegetation index') + (
        '' if model_input else ' (not a model input)')
    elif base in ('tmax', 'tmin', 'vp'):
      src, txt = 'Daymet v4 R1 (Thornton et al., 2022)', {'tmax': 'maximum air temperature', 'tmin':
                 'minimum air temperature', 'vp': 'vapor pressure'}[base] + lagtxt
    elif base in ('vpd', 'eto'):
      src, txt = 'gridMET (Abatzoglou, 2013)', {'vpd': 'vapor pressure deficit',
                                               'eto': 'grass reference ET'}[base] + lagtxt
    elif base.startswith('surface_') or base.endswith('wind_10m'):
      src, txt = 'ERA5-Land (Munoz-Sabater et al., 2021)', base.replace('_', ' ') + lagtxt
    elif base == 'precipitation':
      src, lic, txt = 'MSWEP v2 (Beck et al., 2019), GloH2O', 'CC BY-NC 4.0', 'daily precipitation' + lagtxt
    elif base.startswith('SoilM'):
      src, txt = 'NLDAS-2 Mosaic (Xia et al., 2012)', 'soil moisture ' + base[6:] + lagtxt
    elif base in ('dt_cos', 'dt_sin'):
      src, txt = 'calendar', ('cosine' if 'cos' in base else 'sine') + ' of day of year' + lagtxt
    elif re.match(r'^A\d{2}$', c):
      src, txt = 'AlphaEarth Foundations (Google & Google DeepMind, 2025)', 'embedding dimension, 2017-2024 mean'
    elif re.match(r'^(clay|sand|silt|bdod|cec|phh2o|ocd|soc|nitrogen)_lyr\d$', c):
      src, txt = 'SoilGrids 2.0 (Poggio et al., 2021)', f'{c.split("_")[0]}, depth layer {c[-1]} (0 = 0-5 cm ... 5 = 100-200 cm)'
    elif c in ('latitude', 'longitude'):
      src, txt = 'station metadata', c + (' (not a model input)' if c == 'longitude' else '')
    elif c == 'elevation':
      src, txt = 'station metadata', 'elevation, m'
    key = re.sub(r'_lyr\d$', '', base)
    units = UNITS.get(key, UNITS.get(c, ''))
    if c in ('Blue', 'Green', 'Red', 'NIR', 'SWIR_1', 'SWIR_2'):
      units = 'reflectance (unitless)'
    elif c.endswith('_lambda') or c.endswith('_width'):
      units = 'nm'
    elif re.match(r'^A\d{2}$', c) or c in ('EVI', 'NDTI', 'NDVIv', 'ARVI', 'DFI', 'MSAVI2', 'NBR', 'NDVI', 'TVI', 'greenNDVI'):
      units = 'unitless'
    x = pd.to_numeric(d[c], errors='coerce') if c in d else pd.Series(dtype=float)
    med = float(np.nanmedian(x)) if x.notna().any() else np.nan
    return {'column': c, 'description': txt, 'units': units, 'model_input': model_input, 'source': src,
            'license': lic, 'median': med}
  return pd.DataFrame([describe(c) for c in d.columns])


# ------------------------------------------------------------------------------------------------ stations
def stations(extracted):
  st = pd.read_csv(os.path.join(REPO, 'data', 'station_info_lu.csv'), index_col=0)
  st = st.rename(columns={'Site ID': 'site_id', 'General classification': 'land_cover_class',
                          'Data source/network': 'network', 'Energy balance': 'energy_balance',
                          'Latitude': 'latitude', 'Longitude': 'longitude', 'Elevation (m)': 'elevation_m',
                          'AI': 'aridity_index', 'type': 'group'})
  keep = ['site_id', 'land_cover_class', 'group', 'State', 'network', 'energy_balance', 'latitude', 'longitude',
          'elevation_m', 'aridity_index']
  st = st[[c for c in keep if c in st.columns]]
  cnt = extracted.groupby('site_id').agg(n_records=('record_id', 'size'), split=('split', 'first'),
                                         first_date=('date', 'min'), last_date=('date', 'max'))
  st = st.merge(cnt, left_on='site_id', right_index=True, how='inner')
  st['aridity_class'] = pd.cut(st.aridity_index, [-np.inf, 0.2, 0.5, np.inf], right=False,
                               labels=['arid', 'semi-arid', 'subhumid or humid']).astype(str)
  st['group'] = st.group.map({'R': 'rangeland', 'F': 'forest', 'C': 'cropland', 'W': 'wetland'}).fillna(st.group)
  return st.sort_values('site_id').reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ predictions
def predictions(split, extracted):
  base = pd.read_parquet(newest('embfix_ens', split))
  out = base[['site_id', 'date', 'landsat', 'y_true', 'y_true_mm']].copy()
  out['date'] = pd.to_datetime(out.date, unit='ms').dt.strftime('%Y-%m-%d')
  out['landsat_sensor'] = out.landsat.map(LANDSAT)
  out['record_id'] = out.site_id + '_' + out.date + '_' + out.landsat_sensor
  ren = {'y_true': 'ET_obs_transformed', 'y_true_mm': 'ET_obs'}
  for c in [c for c in base.columns if c.startswith('pred') and 'embfix' in c]:
    ren[c] = c.replace('embfix_s', 'embfix_').replace('pred_mmsm_embfix_', 'transformer_seed').replace('pred_mm_embfix_', 'transformer_unsmeared_seed') \
              .replace('pred_embfix_', 'transformer_transformed_seed')
  out = out.rename(columns=ren)
  for c in [c for c in base.columns if c.startswith('pred') and 'embfix' in c]:
    out[ren[c]] = base[c].to_numpy()
  out['transformer_transformed'] = base.y_pred.to_numpy()
  out['transformer'] = base.y_pred_mmsm.to_numpy()
  for lv in (80, 90, 95):
    out[f'transformer_pi{lv}_lo'] = base[f'pi{lv}_lo'].to_numpy()
    out[f'transformer_pi{lv}_hi'] = base[f'pi{lv}_hi'].to_numpy()
  keys = ['site_id', 'date', 'landsat']
  base_k = base[keys].assign(_row=np.arange(len(base)))
  for name, tag in (('gbm', 'gbm_ens'), ('rf', 'rf_ens'), ('gru', 'gru_ens'), ('ridge', 'ridge')):
    f = newest(tag, split)
    if f is None:
      continue
    t = pd.read_parquet(f)
    m = base_k.merge(t, on=keys, how='left', validate='one_to_one').sort_values('_row')
    col_mm = 'y_pred_mmsm' if 'y_pred_mmsm' in t else None
    label = {'gbm': 'gradient_boosting', 'rf': 'random_forest', 'gru': 'gru', 'ridge': 'ridge'}[name]
    out[f'{label}_transformed'] = m['y_pred'].to_numpy()
    if col_mm:
      out[label] = m[col_mm].to_numpy()
    for seed in (142, 143, 144):                  # members, for the station-and-run bootstrap
      fs = newest(f'{name}_s{seed}', split)
      if fs is not None:
        ms = base_k.merge(pd.read_parquet(fs)[keys + ['y_pred']], on=keys, how='left',
                          validate='one_to_one').sort_values('_row')
        out[f'{label}_transformed_seed{seed}'] = ms['y_pred'].to_numpy()
  # ridge record table has no smearing-corrected column: apply its stored smearing (as subgroup_analysis.model_mm)
  if 'ridge' not in out:
    import sys
    sys.path.insert(0, os.path.join(REPO, 'analysis'))
    import subgroup_analysis as sga
    r = sga.model_mm('ridge', split)
    r['date'] = pd.to_datetime(r.date, unit='ms').dt.strftime('%Y-%m-%d')
    out = out.merge(r.rename(columns={'y_pred_mmsm': 'ridge'})[['site_id', 'date', 'landsat', 'ridge']],
                    on=keys, how='left', validate='one_to_one')
  # local SSEBop (our computation)
  pts = pd.read_csv(os.path.join(DATA, 'openet_benchmark', f'points_{split}.csv'))
  ss = pd.read_csv(os.path.join(DATA, 'openet_benchmark', f'ssebop_{split}.csv'))
  s = pts.merge(ss, on='key')
  s = s[s.status == 'ok']
  s = pd.DataFrame({'site_id': s.Site_ID, 'date': s.date.astype(str).str[:10], 'landsat_sensor': s.landsat_type,
                    'ssebop_local': s.ssebop_et, 'ssebop_local_et_fraction': s.ssebop_et_fraction})
  out = out.merge(s, on=['site_id', 'date', 'landsat_sensor'], how='left', validate='one_to_one')
  missing = set(out.record_id) - set(extracted.record_id)
  assert not missing, f'{split}: {len(missing)} prediction records not in the extracted table'
  cols = ['record_id', 'site_id', 'date', 'landsat_sensor', 'ET_obs', 'ET_obs_transformed', 'transformer',
          'transformer_transformed'] + [f'transformer_pi{lv}_{b}' for lv in (80, 90, 95) for b in ('lo', 'hi')]
  cols += sorted(c for c in out.columns if c.startswith('transformer_seed'))
  cols += sorted(c for c in out.columns if c.startswith('transformer_unsmeared_seed') or
                 c.startswith('transformer_transformed_seed'))
  cols += [c for c in ('gradient_boosting', 'random_forest', 'gru', 'ridge', 'gradient_boosting_transformed',
                       'random_forest_transformed', 'gru_transformed', 'ridge_transformed') if c in out.columns]
  cols += sorted(c for c in out.columns if '_transformed_seed' in c and not c.startswith('transformer'))
  cols += [c for c in ('ssebop_local', 'ssebop_local_et_fraction') if c in out.columns]
  return out[cols].assign(split=SPLIT_NAME[split])


def ablation_tables(dst):
  os.makedirs(dst, exist_ok=True)
  tags = sorted({re.sub(r'_(train|eval|test)_\d{8}\.parquet$', '', f[len('record_table_'):])
                 for f in os.listdir(SB) if f.startswith('record_table_abl_')})
  n = 0
  for tag in tags:
    for split in ('eval', 'test'):                 # the paired bootstraps use the held-out splits only
      f = newest(tag, split)
      if f:
        t = pd.read_parquet(f)
        t.drop(columns=[c for c in ('model_uri',) if c in t.columns]).to_parquet(
          os.path.join(dst, f'{tag}_{split}.parquet'), index=False)
        n += 1
  return n


# ------------------------------------------------------------------------------------------------ evaluation
EVAL_FILES = {
  'benchmark': ['baselines_summary/baselines_summary.csv', 'baselines_summary/openet_ensemble_comparison.csv',
                'subgroups/benchmark_by_land_use.csv', 'manuscript_tables/ssebop_metrics.csv'],
  'aridity_and_accuracy': ['results_main/nse_per_site.csv', 'results_main/nse_by_group.csv',
                           'results_main/nse_aridity_spearman.csv',
                           'aridity/aridity_slopes.csv', 'aridity/ssebop_all_towers_by_bin.csv',
                           'aridity/ssebop_all_towers_slopes.csv', 'aridity/per_site_metrics.csv',
                           'aridity/rmse_by_bin.csv', 'aridity/alphaearth_period.csv',
                           'manuscript_checks/cropland_bias_table.csv', 'manuscript_checks/cropland_bias_by_site.csv',
                           'manuscript_checks/learning_curves_summary.csv'],
  'uncertainty': ['subgroups/coverage_by_subgroup.csv'],
  'heldout_checks': ['heldout_checks/heldout_stations.csv', 'heldout_checks/heldout_distance.csv',
                     'heldout_checks/heldout_coverage.csv', 'heldout_checks/heldout_period.csv'],
  'attribution': ['results_main/feature_shares_eg.csv', 'results_main/lag_bins_eg.csv',
                  'results_main/memory_contribution_eg.csv', 'aridity/ig_baseline_sensitivity.csv',
                  'cell_effects/cell_lag_attribution.csv'],
  'ablations': ['ablations/ablation_bootstrap.csv', 'ablations/ablation_bootstrap_gbm.csv',
                'ablations/ablation_bootstrap_review.csv', 'cell_effects/cell_lag_ablation.csv',
                'cell_effects/cell_lag_ablation_matched.csv', 'cell_effects/cell_landsat.csv',
                'cell_effects/cell_counts.csv', 'ablations/cropland_bias_ablations.csv'],
}


def evaluation(dst):
  n = 0
  for group, files in EVAL_FILES.items():
    os.makedirs(os.path.join(dst, group), exist_ok=True)
    for f in files:
      src = os.path.join(EVAL, f)
      if os.path.exists(src):
        shutil.copy2(src, os.path.join(dst, group, os.path.basename(f)))
        n += 1
      else:
        print('  [missing]', f)
  # local SSEBop vs tower at all stations (Figure S8)
  sv = os.path.join(DATA, 'openet_benchmark', 'ssebop_vs_tower_by_site.csv')
  if os.path.exists(sv):
    shutil.copy2(sv, os.path.join(dst, 'aridity_and_accuracy', 'ssebop_vs_tower_by_site.csv'))
    n += 1
  # training histories (Figure S15): retrained full model and the two component ablations, 3 seeds each
  hist = os.path.join(dst, 'training_histories')
  for cfg in ('FULL', 'noLMM', 'noTDL'):
    for i, f in enumerate(sorted(glob.glob(os.path.join(ROOT, 'metrics', f'seq_ET_TRFM_ResMLP_LF_CGF_LMM_TDL_EMBFIX_ABL_{cfg}',
                                                        'TrainerDirect', '*', 'history.csv')))):
      os.makedirs(hist, exist_ok=True)
      shutil.copy2(f, os.path.join(hist, f'history_{cfg}_s{142 + i}.csv'))
      n += 1
  # OpenET official products: summary statistics only (no per-record official values)
  off = os.path.join(DATA, 'openet_benchmark', 'official', 'official_vs_local_summary.csv')
  if os.path.exists(off):
    shutil.copy2(off, os.path.join(dst, 'benchmark', 'ssebop_local_vs_official_summary.csv'))
    n += 1
  return n


def model_weights(dst):
  os.makedirs(dst, exist_ok=True)
  base = os.path.join(ROOT, 'baselines')
  for sub in ('gbm_s142', 'gbm_s143', 'gbm_s144', 'ridge'):
    s = os.path.join(base, sub, 'model.joblib')
    if os.path.exists(s):
      os.makedirs(os.path.join(dst, sub), exist_ok=True)
      shutil.copy2(s, os.path.join(dst, sub, 'model.joblib'))
  for f in ('best_params_gbm.json', 'best_params_rf.json', 'best_params_ridge.json'):
    if os.path.exists(os.path.join(base, f)):
      shutil.copy2(os.path.join(base, f), os.path.join(dst, f))
  cal = os.path.join(dst, 'calibration')
  os.makedirs(cal, exist_ok=True)
  for f in glob.glob(os.path.join(EVAL, '*_ens', 'smearing_*.json')) + glob.glob(os.path.join(EVAL, '*_ens', 'intervals_*.json')) + \
           glob.glob(os.path.join(EVAL, 'ridge*', 'smearing_*.json')):
    if any(k in f for k in ('embfix', 'gbm_ens', 'rf_ens', 'gru_ens', 'ridge')):
      shutil.copy2(f, os.path.join(cal, os.path.basename(f)))
  os.makedirs(os.path.join(dst, 'transformer'), exist_ok=True)


def write_table(df, path_noext):
  df.to_parquet(path_noext + '.parquet', index=False)
  df.to_csv(path_noext + '.csv.gz', index=False, compression='gzip')


def checksums(root):
  lines = []
  for dirpath, _, files in os.walk(root):
    for f in sorted(files):
      if f == 'checksums.sha256':
        continue
      p = os.path.join(dirpath, f)
      h = hashlib.sha256()
      with open(p, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
          h.update(chunk)
      lines.append(f'{h.hexdigest()}  {os.path.relpath(p, root).replace(os.sep, "/")}')
  with open(os.path.join(root, 'checksums.sha256'), 'w', newline='\n') as fh:
    fh.write('\n'.join(sorted(lines, key=lambda s: s.split('  ')[1])) + '\n')
  return len(lines)


def main():
  os.makedirs(OUT, exist_ok=True)
  print('reading TFRecords ...')
  ex = tidy_extracted(read_tfrecords())
  assert len(ex) == 21106, len(ex)
  write_table(ex, os.path.join(OUT, 'extracted_predictors_targets'))
  dictionary(ex).to_csv(os.path.join(OUT, 'data_dictionary.csv'), index=False)
  st = stations(ex)
  st.to_csv(os.path.join(OUT, 'stations.csv'), index=False)
  print(f'  {len(ex)} records, {ex.shape[1]} columns; {len(st)} stations')
  os.makedirs(os.path.join(OUT, 'predictions'), exist_ok=True)
  for split in SPLITS:
    p = predictions(split, ex)
    write_table(p, os.path.join(OUT, 'predictions', f'predictions_{SPLIT_NAME[split]}'))
    print(f'  predictions {split}: {len(p)} records, {p.shape[1]} columns')
  print('  ablation tables:', ablation_tables(os.path.join(OUT, 'predictions', 'ablations')))
  print('  evaluation files:', evaluation(os.path.join(OUT, 'evaluation')))
  model_weights(os.path.join(OUT, 'model_weights'))
  print('  checksums:', checksums(OUT))


if __name__ == '__main__':
  main()
