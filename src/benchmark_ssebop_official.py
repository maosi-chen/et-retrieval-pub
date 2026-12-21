# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Local openet-ssebop (v0.7.1) vs the official OpenET SSEBop product, 2016-2021.

The local SSEBop values (benchmark_ssebop.py: data/openet_benchmark/ssebop_{split}.csv + points_{split}.csv)
cover 1995-2021; the official OpenET product starts in 2016. For every station with local values in
2016-2021, this script downloads the official daily SSEBop ET on overpass days from the OpenET API
(one request per station) and compares the two on the matching dates, overall and by aridity group,
including the share of zero-ET estimates and the bias against the tower observations.

Steps (each resumable, writing to OUT_DIR = DATA/openet_benchmark/official):
  1. download(stations)   -> raw/<site>.json         official daily ET, overpass days only
  2. compare()            -> official_vs_local_records.csv, official_vs_local_summary.csv

Needs an OpenET API key (free account at https://etdata.org) in the environment variable OPENET_API_KEY;
the key is never written to disk. A third step downloads the OpenET Ensemble for the held-out stations
(download_ensemble -> raw_ensemble/<site>.json). API: POST https://openet-api.org/raster/timeseries/point with
{date_range, interval='daily', geometry=[lon, lat], model='ssebop', variable='et', reference_et='gridmet',
 units='mm', file_format='json', overpass=True}. Check the response layout of the first station
(parse_response handles a list of records with a date and an ET field, the common layouts).

Run through experiments/run_ssebop.py official (no GPU or Earth Engine needed).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

import project_paths

ROOT = project_paths.PROJECT_ROOT
BENCH = os.path.join(ROOT, 'data', 'openet_benchmark')
OUT_DIR = os.path.join(BENCH, 'official')
RAW = os.path.join(OUT_DIR, 'raw')
STATIONS = os.path.join(project_paths.REPO, 'data', 'station_info_lu.csv')
API = 'https://openet-api.org/raster/timeseries/point'
START, END = '2016-01-01', '2021-12-31'


def local_records():
  """Local SSEBop values (status ok) joined with record metadata, all splits."""
  frames = []
  for split in ('train', 'eval', 'test'):
    p = pd.read_csv(os.path.join(BENCH, f'points_{split}.csv'))
    s = pd.read_csv(os.path.join(BENCH, f'ssebop_{split}.csv'))
    m = p.merge(s, on='key', how='inner')
    m['split'] = split
    frames.append(m)
  d = pd.concat(frames, ignore_index=True)
  d = d[d.status == 'ok'].copy()
  d['date'] = pd.to_datetime(d.date.astype(str).str[:10])
  return d[(d.date >= START) & (d.date <= END)]


def stations_to_query(rec):
  return (rec.groupby('Site_ID')[['Latitude', 'Longitude']].first().reset_index()
          .rename(columns={'Site_ID': 'site_id'}))


def request(lon, lat, key, timeout=120, model='ssebop'):
  import requests
  body = {'date_range': [START, END], 'interval': 'daily', 'geometry': [float(lon), float(lat)],
          'model': model, 'variable': 'et', 'reference_et': 'gridmet', 'units': 'mm',
          'file_format': 'json', 'overpass': True}
  r = requests.post(API, json=body, headers={'Authorization': key, 'accept': 'application/json'},
                    timeout=timeout)
  if r.status_code != 200:
    raise RuntimeError(f'HTTP {r.status_code}: {r.text[:300]}')
  return r.json()


def download(stations, pause=2.0, retries=3, model='ssebop'):
  """model: 'ssebop' -> raw/; any other OpenET model (e.g. 'ensemble') -> raw_<model>/."""
  key = os.environ.get('OPENET_API_KEY')
  if not key:
    sys.exit('set OPENET_API_KEY (OpenET account API key) in the environment')
  raw = RAW if model == 'ssebop' else os.path.join(OUT_DIR, f'raw_{model}')
  os.makedirs(raw, exist_ok=True)
  for i, r in enumerate(stations.itertuples(), 1):
    out = os.path.join(raw, f'{r.site_id}.json')
    if os.path.exists(out):
      continue
    for attempt in range(1, retries + 1):
      try:
        js = request(r.Longitude, r.Latitude, key, model=model)
        with open(out, 'w') as f:
          json.dump(js, f)
        print(f'[{i}/{len(stations)}] {r.site_id}: ok')
        break
      except Exception as e:                       # quota / transient errors: back off
        print(f'[{i}/{len(stations)}] {r.site_id}: attempt {attempt} failed ({e})')
        time.sleep(pause * 5 * attempt)
    time.sleep(pause)


def parse_response(js):
  """-> DataFrame(date, official_et). Accepts a list of records or a dict of lists."""
  if isinstance(js, dict):
    for k in ('data', 'results', 'timeseries'):
      if k in js:
        js = js[k]
        break
  df = pd.DataFrame(js)
  dcol = next(c for c in df.columns if c.lower() in ('time', 'date', 'datetime'))
  vcol = next(c for c in df.columns if c != dcol and ('et' == c.lower() or c.lower().startswith('et')
                                                       or c.lower() == 'value'))
  out = pd.DataFrame({'date': pd.to_datetime(df[dcol].astype(str).str[:10]),
                      'official_et': pd.to_numeric(df[vcol], errors='coerce')})
  return out.dropna()


def aridity_group(lu, ai):
  if lu == 'R':
    return 'Rangeland AI < 0.15' if ai < 0.15 else ('Rangeland 0.15-0.30' if ai < 0.30 else 'Rangeland AI >= 0.30')
  if lu == 'F':
    return 'Forest AI < 0.65' if ai < 0.65 else 'Forest AI >= 0.65'
  return {'C': 'Croplands', 'W': 'Wetlands'}.get(lu, lu)


def summarize(g):
  e_lo = g.ssebop_et - g.ET_corr
  e_of = g.official_et - g.ET_corr
  d = g.ssebop_et - g.official_et
  return pd.Series({
    'n_records': len(g), 'n_stations': g.Site_ID.nunique(),
    'rmse_local_vs_official': np.sqrt(np.mean(d ** 2)), 'bias_local_minus_official': d.mean(),
    # coefficient of determination of the local values with the official product as reference: 1 - SSE/SST
    'r2_local_vs_official': 1 - np.sum(d ** 2) / np.sum((g.official_et - g.official_et.mean()) ** 2),
    'zero_share_local': (g.ssebop_et <= 0.01).mean(), 'zero_share_official': (g.official_et <= 0.01).mean(),
    'bias_local_vs_tower': e_lo.mean(), 'bias_official_vs_tower': e_of.mean(),
    'rmse_local_vs_tower': np.sqrt(np.mean(e_lo ** 2)), 'rmse_official_vs_tower': np.sqrt(np.mean(e_of ** 2)),
  })


def compare():
  rec = local_records()
  off = []
  for site in rec.Site_ID.unique():
    path = os.path.join(RAW, f'{site}.json')
    if os.path.exists(path):
      with open(path) as f:
        o = parse_response(json.load(f))
      o['Site_ID'] = site
      off.append(o)
  if not off:
    sys.exit('no downloaded stations; run "download" first')
  off = pd.concat(off, ignore_index=True)
  m = rec.merge(off, on=['Site_ID', 'date'], how='inner')
  st = pd.read_csv(STATIONS, index_col=0).rename(columns={'Site ID': 'site_id', 'type': 'lu'}).set_index('site_id')
  m['group'] = [aridity_group(st.lu.get(s), st.AI.get(s)) for s in m.Site_ID]
  m['held_out'] = m.split.isin(['eval', 'test'])
  os.makedirs(OUT_DIR, exist_ok=True)
  m.to_csv(os.path.join(OUT_DIR, 'official_vs_local_records.csv'), index=False)
  rows = [summarize(m).rename('All stations'), summarize(m[m.held_out]).rename('Held-out stations')]
  rows += [summarize(g).rename(k) for k, g in m.groupby('group')]
  out = pd.DataFrame(rows)
  out.to_csv(os.path.join(OUT_DIR, 'official_vs_local_summary.csv'))
  print(f'matched {len(m)} of {len(rec)} local records (2016-2021) at {m.Site_ID.nunique()} stations')
  print(out.round(3).to_string())
