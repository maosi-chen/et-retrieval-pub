# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""External benchmark: OpenET-SSEBop at the eval/test records, vs the EMBFIX model.

SSEBop ET is computed on Google Earth Engine (openet-ssebop package) for the
SAME records the model is evaluated on: same site, same day, same Landsat
sensor. Three steps, each writing to OUT_DIR (PROJECT_ROOT/data/openet_benchmark):

  1. build_points(splits)         -> points_{split}.csv
       one row per raw seq_ET_v4 record: key, Site_ID, date, landsat_type,
       ET_corr (observed, mm/day), lat/lon from the station table
  2. run_ssebop(points, out_csv)  -> ssebop_{split}.csv   (resumable)
       per record: SSEBop et / et_reference / et_fraction / ndvi at the tower
       pixel on the overpass of that record's own sensor; status per record
       (ok, no_image, masked, error) and the image id used
  3. compare(splits)              -> benchmark_{...}.csv
       EMBFIX ensemble vs SSEBop on the records both have, with
       site-bootstrap CIs and a paired site-bootstrap difference

No GPU is needed; the compute is on Earth Engine. Needs `earthengine-api` and
`openet-ssebop`, Earth Engine credentials (run `ee.Authenticate()` once) and the
Earth Engine Cloud project in the environment variable EE_PROJECT. Imports of
ee / openet are lazy, so steps 1 and 3 work without them.

Notes
- gridMET reference ET is CONUS-only; all current eval/test sites are in CONUS.
- SSEBop configuration follows the OpenET SSEBop key parameters (gridMET ETr,
  factor 1.0, bilinear, daily). A locally computed SSEBop
  approximates, but does not exactly reproduce, the official OpenET product.
- Records with clouds at the tower pixel come back 'masked' (no value): the
  comparison is restricted to records where both products exist.
"""

import datetime
import glob
import os
import random
import time

import numpy as np
import pandas as pd

import eval_metrics as evm
import project_paths


# ==============================================================================
# Configuration
# ==============================================================================
PROJECT_ROOT = evm.PROJECT_ROOT
OUT_DIR = os.path.join(PROJECT_ROOT, 'data', 'openet_benchmark')
STATION_CSV = os.path.join(project_paths.REPO, 'data', 'station_info.csv')
EE_PROJECT = os.environ.get('EE_PROJECT')   # Earth Engine Cloud project id (required)

# record sensor -> Landsat Collection 2 Level-2 collection (same overpass as the record)
SENSOR_COLLECTIONS = {
  'L5': 'LANDSAT/LT05/C02/T1_L2',
  'L7': 'LANDSAT/LE07/C02/T1_L2',
  'L8': 'LANDSAT/LC08/C02/T1_L2',
  'L9': 'LANDSAT/LC09/C02/T1_L2',
}

SSEBOP_PARAMS = {
  'et_reference_source': 'projects/openet/assets/reference_et/conus/gridmet/daily/v1',
  'et_reference_band': 'etr',
  'et_reference_factor': 1.0,
  'et_reference_resample': 'bilinear',
  'et_reference_date_type': 'daily',
}
SSEBOP_VARIABLES = ['et', 'et_reference', 'et_fraction', 'ndvi']
SCALE_M = 30
OUT_COLUMNS = ['key', 'status', 'image_id', 'ssebop_et', 'ssebop_et_reference',
               'ssebop_et_fraction', 'ssebop_ndvi', 'n_images', 'attempts', 'message']


def init_ee(project=EE_PROJECT, authenticate=False, auth_mode=None):
  """Initialise Earth Engine (authenticate once per machine with authenticate=True).

  On a machine without a browser use auth_mode='notebook' (prints a link; paste the
  code back) if the default flow cannot open a browser.
  """
  import ee
  if not project:
    raise RuntimeError('set the environment variable EE_PROJECT to your Earth Engine Cloud project id')
  if authenticate:
    ee.Authenticate(auth_mode=auth_mode) if auth_mode else ee.Authenticate()
  ee.Initialize(project=project)
  return ee


def _ee_initialized(ee):
  """True if the Earth Engine client is initialized in the current context."""
  if hasattr(ee.data, 'is_initialized'):
    try:
      return bool(ee.data.is_initialized())
    except Exception:
      pass
  try:                                            # newer clients: state object
    return ee.data._get_state().cloud_api_resource is not None
  except Exception:
    return getattr(ee.data, '_cloud_api_resource', None) is not None   # older clients


def ensure_ee(project=EE_PROJECT):
  """Initialize Earth Engine if it is not initialized here.

  Recent earthengine-api versions keep their state per execution context, so an
  earlier ee.Initialize() is not always visible. Stored credentials are reused.
  """
  import ee
  if not project:
    raise RuntimeError('set the environment variable EE_PROJECT to your Earth Engine Cloud project id')
  if not _ee_initialized(ee):
    ee.Initialize(project=project)
  return ee


# ==============================================================================
# 1. Points (the records to benchmark)
# ==============================================================================
def build_points(split, v4_root=evm.V4_ROOT, station_csv=STATION_CSV, save=True,
                 out_dir=OUT_DIR):
  """One row per raw seq_ET_v4 record of a split, with tower coordinates.

  key = Site_ID|date_wo_hms|landsat_type|occurrence (unique; a site can have
  two sensors on one day).
  """
  import tensorflow as tf
  spec = {'Site_ID': tf.io.FixedLenFeature([], tf.string),
          'date_wo_hms': tf.io.FixedLenFeature([], tf.int64),
          'landsat_type': tf.io.FixedLenFeature([], tf.string),
          'land_use_type': tf.io.FixedLenFeature([], tf.string),
          'ET_corr': tf.io.FixedLenFeature([], tf.float32)}

  def _parse(serialized):
    return tf.io.parse_example(serialized, spec)

  files = sorted(glob.glob(os.path.join(v4_root, split, '*.tfrecord.gz')))
  if not files:
    raise FileNotFoundError(f'no raw TFRecords under {os.path.join(v4_root, split)}')
  ds = (tf.data.TFRecordDataset(files, compression_type='GZIP', num_parallel_reads=8)
        .batch(2048).map(_parse))
  rows = []
  for b in ds.as_numpy_iterator():
    rows.append(pd.DataFrame({
      'Site_ID': [s.decode() for s in b['Site_ID']],
      'date_wo_hms': b['date_wo_hms'].astype('int64'),
      'landsat_type': [s.decode() for s in b['landsat_type']],
      'land_use_type': [s.decode() for s in b['land_use_type']],
      'ET_corr': b['ET_corr'].astype(float),
    }))
  pts = pd.concat(rows, ignore_index=True)
  pts['date'] = pd.to_datetime(pts['date_wo_hms'], unit='ms').dt.strftime('%Y-%m-%d')
  occ = pts.groupby(['Site_ID', 'date_wo_hms', 'landsat_type']).cumcount()
  pts['key'] = (pts['Site_ID'] + '|' + pts['date_wo_hms'].astype(str) + '|'
                + pts['landsat_type'] + '|' + occ.astype(str))

  st = pd.read_csv(station_csv)[['Site ID', 'Latitude', 'Longitude']]
  pts = pts.merge(st.rename(columns={'Site ID': 'Site_ID'}), on='Site_ID', how='left')
  missing = pts.loc[pts['Latitude'].isna(), 'Site_ID'].unique()
  if len(missing):
    print(f'  [warn] {len(missing)} site(s) without coordinates (dropped): {list(missing)}')
    pts = pts[pts['Latitude'].notna()]
  unknown = sorted(set(pts['landsat_type']) - set(SENSOR_COLLECTIONS))
  if unknown:
    print(f'  [warn] sensors without a collection mapping: {unknown}')
  pts['split'] = split
  pts = pts[['key', 'split', 'Site_ID', 'date', 'date_wo_hms', 'landsat_type',
             'land_use_type', 'ET_corr', 'Latitude', 'Longitude']].reset_index(drop=True)
  print(f'  {split}: {len(pts)} records, {pts.Site_ID.nunique()} sites, '
        f'sensors {pts.landsat_type.value_counts().to_dict()}')
  if save:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'points_{split}.csv')
    pts.to_csv(path, index=False)
    print(f'  [saved] {path}')
  return pts


# ==============================================================================
# 2. SSEBop on Earth Engine
# ==============================================================================
def ssebop_point(row, params=SSEBOP_PARAMS, variables=SSEBOP_VARIABLES, scale=SCALE_M,
                 ssebop_kwargs=None, project=EE_PROJECT):
  """SSEBop values at one record (tower pixel, that day, that record's sensor).

  Returns a dict with status: 'ok' (value found), 'no_image' (no scene of that
  sensor over the tower that day), 'masked' (scene exists but the pixel is
  masked, e.g. cloud). Raises on Earth Engine errors (handled by the caller).
  """
  ee = ensure_ee(project)
  import openet.ssebop as ssebop

  date = row['date']
  date_next = (datetime.date.fromisoformat(date) + datetime.timedelta(days=1)).isoformat()
  point = ee.Geometry.Point([float(row['Longitude']), float(row['Latitude'])])
  coll = ssebop.Collection(
    collections=[SENSOR_COLLECTIONS[row['landsat_type']]],
    start_date=date, end_date=date_next, geometry=point, cloud_cover_max=100,
    **params, **(ssebop_kwargs or {}))
  image_ids = coll.get_image_ids()
  out = {'key': row['key'], 'n_images': len(image_ids), 'image_id': '',
         'ssebop_et': np.nan, 'ssebop_et_reference': np.nan,
         'ssebop_et_fraction': np.nan, 'ssebop_ndvi': np.nan, 'message': ''}
  if not image_ids:
    return {**out, 'status': 'no_image'}
  info = coll.overpass(variables=variables).getRegion(point, scale=scale).getInfo()
  header, rows = info[0], info[1:]
  col = {name: i for i, name in enumerate(header)}
  def _get(r, name):
    return r[col[name]] if name in col and r[col[name]] is not None else np.nan

  for r in rows:                       # several scenes (overlapping rows): first unmasked
    if r[col['et']] is not None:
      rid = str(r[col['id']])            # e.g. '2_LT05_013031_19990604' -> full asset id
      full = next((i for i in image_ids if i.endswith(rid.split('_', 1)[-1])), rid)
      return {**out, 'status': 'ok', 'image_id': full,
              'ssebop_et': _get(r, 'et'), 'ssebop_et_reference': _get(r, 'et_reference'),
              'ssebop_et_fraction': _get(r, 'et_fraction'), 'ssebop_ndvi': _get(r, 'ndvi')}
  return {**out, 'status': 'masked', 'image_id': ';'.join(map(str, image_ids))}


def _worker_init(project):
  ensure_ee(project)


def _worker(args):
  row, max_retries, delay0, ssebop_kwargs, project = args
  last = ''
  for attempt in range(1, max_retries + 1):
    try:
      res = ssebop_point(row, ssebop_kwargs=ssebop_kwargs, project=project)
      res['attempts'] = attempt
      return res
    except Exception as e:                       # EE quota / transient errors: back off
      last = f'{type(e).__name__}: {e}'
      if attempt < max_retries:
        time.sleep(delay0 * 2 ** (attempt - 1) + random.uniform(0, delay0))
  return {'key': row['key'], 'status': 'error', 'image_id': '', 'ssebop_et': np.nan,
          'ssebop_et_reference': np.nan, 'ssebop_et_fraction': np.nan, 'ssebop_ndvi': np.nan,
          'n_images': np.nan, 'attempts': max_retries, 'message': last[:300]}


def run_ssebop(points, out_csv, n_workers=8, max_retries=5, delay0=5.0, chunk=200,
               retry_status=('error',), project=EE_PROJECT, ssebop_kwargs=None):
  """SSEBop for every point, in parallel, resumable.

  points       : frame from build_points (or a points_*.csv path)
  out_csv      : results file; existing rows are kept and their keys skipped,
                 except those whose status is in retry_status (re-tried)
  n_workers    : parallel Earth Engine clients (8 is gentle on quota); 1 runs
                 in-process (call init_ee() first)
  chunk        : rows per batch; results are appended to out_csv after each
                 batch, so an interrupted run resumes where it stopped
  Returns the full results frame (all rows in out_csv).
  """
  import multiprocessing
  if isinstance(points, str):
    points = pd.read_csv(points)
  done = pd.DataFrame(columns=OUT_COLUMNS)
  if os.path.exists(out_csv):
    done = pd.read_csv(out_csv)
    keep = done[~done['status'].isin(retry_status)]
    if len(keep) < len(done):                    # drop rows that will be re-tried
      keep.to_csv(out_csv, index=False)
    done = keep
  todo = points[~points['key'].isin(set(done['key']))]
  print(f'  {len(done)} done, {len(todo)} to run ({n_workers} workers) -> {out_csv}')
  if todo.empty:
    return done
  os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
  tasks = [(r, max_retries, delay0, ssebop_kwargs, project) for r in todo.to_dict('records')]
  t0, n = time.time(), 0
  pool = (multiprocessing.Pool(n_workers, initializer=_worker_init, initargs=(project,))
          if n_workers > 1 else None)
  mapper = pool.map if pool is not None else (lambda f, xs: list(map(f, xs)))
  try:
    for start in range(0, len(tasks), chunk):
      res = pd.DataFrame(mapper(_worker, tasks[start:start + chunk]))[OUT_COLUMNS]
      res.to_csv(out_csv, mode='a', header=not os.path.exists(out_csv) or
                 os.path.getsize(out_csv) == 0, index=False)
      n += len(res)
      rate = n / max(time.time() - t0, 1e-9)
      print(f'    {n}/{len(tasks)}  status {res["status"].value_counts().to_dict()}  '
            f'({rate:.1f} rec/s)')
  finally:
    if pool is not None:
      pool.close()
      pool.join()
  return pd.read_csv(out_csv)


def ssebop_status(out_csv):
  """Counts per status and the most common error messages."""
  r = pd.read_csv(out_csv)
  print(r['status'].value_counts().to_string())
  err = r[r['status'] == 'error']
  if len(err):
    print('\n  most common errors:')
    print(err['message'].str[:120].value_counts().head(5).to_string())
  return r


# ==============================================================================
# 3. Comparison with the model
# ==============================================================================
def _sensor_map(table, points):
  """Model record tables store landsat_type as the Transform's integer id; map
  it to the sensor string by joining records unique on (site, date)."""
  t = table[['site_id', 'date', 'landsat']].copy()
  t['date_wo_hms'] = t['date'].astype('int64')
  u = t.groupby(['site_id', 'date_wo_hms']).filter(lambda g: len(g) == 1)
  p = points.groupby(['Site_ID', 'date_wo_hms']).filter(lambda g: len(g) == 1)
  m = u.merge(p, left_on=['site_id', 'date_wo_hms'], right_on=['Site_ID', 'date_wo_hms'])
  pairs = m.groupby('landsat')['landsat_type'].agg(lambda s: s.value_counts().index[0])
  agree = (m['landsat'].map(pairs) == m['landsat_type']).mean()
  if agree < 0.999:
    raise ValueError(f'landsat id -> sensor mapping is ambiguous (agreement {agree:.3f})')
  return pairs.to_dict()


def model_predictions(split, tag=evm.BASELINE_TAG, points=None, sb_dir=evm.SB_DIR):
  """The model's ensemble record table for a split, keyed like the points."""
  path = evm.find_record_table(tag, split, sb_dir)
  if path is None:
    raise FileNotFoundError(f'no record table for {tag} / {split}; run eval_metrics.evaluate')
  t = pd.read_parquet(path)
  smap = _sensor_map(t, points)
  t['landsat_type'] = t['landsat'].map(smap)
  t['date_wo_hms'] = t['date'].astype('int64')
  occ = t.groupby(['site_id', 'date_wo_hms', 'landsat_type']).cumcount()
  t['key'] = (t['site_id'] + '|' + t['date_wo_hms'].astype(str) + '|'
              + t['landsat_type'] + '|' + occ.astype(str))
  cols = {'y_true_mm': 'obs_model', 'y_pred_mm': 'model_mm_raw'}
  if 'y_pred_mmsm' in t:
    cols['y_pred_mmsm'] = 'model_mm'
  print(f'  model: {os.path.basename(path)}')
  return t[['key'] + list(cols)].rename(columns=cols)


def paired_site_bootstrap(site_id, y, pred_a, pred_b, n_boot=2000, seed=0):
  """CI of metric(A) - metric(B) on the same records, resampling whole sites."""
  site_id = np.asarray(site_id)
  groups = list(pd.Series(np.arange(len(site_id))).groupby(site_id).indices.values())
  rng = np.random.default_rng(seed)
  d = {m: np.empty(n_boot) for m in ('rmse', 'mbe', 'kge', 'r2')}
  for b in range(n_boot):
    idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
    ma, mb = evm.compute_metrics(y[idx], pred_a[idx]), evm.compute_metrics(y[idx], pred_b[idx])
    for m in d:
      d[m][b] = ma[m] - mb[m]
  return {m: tuple(np.nanpercentile(v, [2.5, 97.5])) for m, v in d.items()}


def compare(splits=('eval', 'test'), out_dir=OUT_DIR, tag=evm.BASELINE_TAG, n_boot=2000,
            save=True, slices=evm.LUT_SLICES):
  """EMBFIX (smearing-corrected mm/day) vs SSEBop on the records both have.

  Returns (metrics frame, joined records frame). Metrics per split and
  land-use slice for each product, with site-bootstrap CIs, plus the paired
  difference SSEBop - model (positive RMSE difference = model better).
  """
  rows, joined_all = [], []
  for split in splits:
    pts = pd.read_csv(os.path.join(out_dir, f'points_{split}.csv'))
    ss = pd.read_csv(os.path.join(out_dir, f'ssebop_{split}.csv'))
    mod = model_predictions(split, tag, pts)
    j = pts.merge(ss, on='key', how='left').merge(mod, on='key', how='left')
    status = j['status'].fillna('not_run').value_counts().to_dict()
    gap = np.nanmax(np.abs(j['ET_corr'] - j['obs_model'])) if j['obs_model'].notna().any() else np.nan
    print(f'  {split}: {len(j)} records; SSEBop status {status}; '
          f'max |obs raw - obs model| = {gap:.2e}')
    both = j[(j['status'] == 'ok') & j['ssebop_et'].notna() & j['model_mm'].notna()].copy()
    joined_all.append(j)
    for lut, classes in slices.items():
      part = both if classes is None else both[both['land_use_type'].isin(classes)]
      if part.empty:
        continue
      y = part['ET_corr'].to_numpy(float)
      preds = {'model': part['model_mm'].to_numpy(float),
               'model_uncorrected': part['model_mm_raw'].to_numpy(float),
               'ssebop': part['ssebop_et'].to_numpy(float)}
      for name, p in preds.items():
        row = {'tvt_split': split, 'lut_split': lut, 'product': name,
               'n_sites': part['Site_ID'].nunique(), **evm.compute_metrics(y, p),
               'share_of_split_records': len(part) / len(j)}
        if n_boot and name in ('model', 'ssebop') and part['Site_ID'].nunique() > 1:
          for m, (lo, hi) in evm.site_bootstrap_ci(part['Site_ID'].to_numpy(), y, p,
                                                    n_boot=n_boot).items():
            row[f'{m}_lo'], row[f'{m}_hi'] = lo, hi
        rows.append(row)
      if n_boot and part['Site_ID'].nunique() > 1:
        diff = paired_site_bootstrap(part['Site_ID'].to_numpy(), y,
                                     preds['ssebop'], preds['model'], n_boot)
        da, db = evm.compute_metrics(y, preds['ssebop']), evm.compute_metrics(y, preds['model'])
        row = {'tvt_split': split, 'lut_split': lut, 'product': 'ssebop_minus_model',
               'n_sites': part['Site_ID'].nunique(), 'n_records': len(part)}
        for m, (lo, hi) in diff.items():
          row[m], row[f'{m}_lo'], row[f'{m}_hi'] = da[m] - db[m], lo, hi
        rows.append(row)
  metrics = pd.DataFrame(rows)
  joined = pd.concat(joined_all, ignore_index=True)
  if save:
    stamp = datetime.datetime.now().strftime('%Y%m%d')
    os.makedirs(out_dir, exist_ok=True)
    for name, df in (('benchmark_metrics', metrics), ('benchmark_records', joined)):
      path = os.path.join(out_dir, f'{name}_{tag}_{stamp}.csv')
      df.to_csv(path, index=False)
      print(f'  [saved] {path}')
  return metrics, joined
