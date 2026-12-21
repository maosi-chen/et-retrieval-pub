# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""List the gap-filled daily ET values that are excluded as labels (data/label_exclusions_ruleD.csv).

Volk et al. (2023) fill gaps in daily ET by interpolating the ET fraction (EToF = ET / gridMET grass reference
ET) between measured days. Their procedure is reproduced from the daily files: EToF of the measured (not
gap-filled) days, outliers outside 1.5 IQR removed, 7-day centred moving mean (at least 2 values), linear
interpolation across gaps. A gap-filled day is excluded when the interpolated EToF of the segment it belongs to
(between the bracketing days with a smoothed EToF value) has a negative minimum, i.e. the fill is not physically
plausible.

Input : <Site_ID>_daily_data.csv of Volk et al. (2023, https://doi.org/10.5281/zenodo.7636781), columns date,
        ET_corr, ET_gap, gridMET_ETo
Output: CSV with Site_ID, date, seg_len (days between the bracketing days; inf if extrapolated),
        seg_min_EToFf (minimum interpolated EToF of the segment), ET_corr; read by 03_split_and_filter.py
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ET_DATA_ROOT = os.environ.get('ET_DATA_ROOT', os.path.dirname(REPO))


def segment_provenance(fp):
  """Per day of one station: gap flag, bracketing segment length, segment minimum of the filled EToF."""
  site = os.path.basename(fp).replace('_daily_data.csv', '')
  d = pd.read_csv(fp, parse_dates=['date'],
                  usecols=lambda c: c in ('date', 'ET_corr', 'ET_gap', 'gridMET_ETo')).set_index('date').sort_index()
  if 'ET_corr' not in d:
    return None
  gap = d.ET_gap.astype('boolean').fillna(False).values
  x = d.ET_corr.where(~gap) / d.gridMET_ETo
  q1, q3 = x.quantile(.25), x.quantile(.75)
  iqr = q3 - q1
  a = x.copy()
  a[(x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)] = np.nan
  sm = a.rolling(7, min_periods=2, center=True).mean()
  etoff = sm.interpolate(method='linear')
  surv = sm.notna().values
  n = len(d)
  pos = np.arange(n)
  prev = np.maximum.accumulate(np.where(surv, pos, -1))
  nxt = np.minimum.accumulate(np.where(surv, pos, n + 10 ** 6)[::-1])[::-1]
  seg = np.where((prev >= 0) & (nxt < n), nxt - prev, np.inf)
  segmin = np.full(n, np.nan)
  ev = etoff.values
  for s, e in set(zip(prev, np.where(nxt < n, nxt, n - 1))):
    s = max(s, 0)
    segmin[s:e + 1] = np.nanmin(ev[s:e + 1])
  return pd.DataFrame({'Site_ID': site, 'date': d.index, 'gap': gap, 'seg_len': seg,
                       'seg_min_EToFf': segmin, 'ET_corr': d.ET_corr.values})


def main():
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument('--et-records-dir', default=os.path.join(ET_DATA_ROOT, 'data', 'ET_records'))
  ap.add_argument('--output', default=os.path.join(REPO, 'data', 'label_exclusions_ruleD.csv'))
  args = ap.parse_args()
  frames = [segment_provenance(fp) for fp in sorted(glob.glob(os.path.join(args.et_records_dir, '*_daily_data.csv')))]
  s = pd.concat([f for f in frames if f is not None])
  out = s[(s.gap == True) & (s.seg_min_EToFf < 0)].drop(columns='gap')  # noqa: E712 (nullable boolean)
  out['date'] = out.date.dt.strftime('%Y-%m-%d')
  out = out.sort_values(['Site_ID', 'date'])
  out.to_csv(args.output, index=False)
  print(f'{len(out)} excluded days at {out.Site_ID.nunique()} stations -> {args.output}')


if __name__ == '__main__':
  main()
