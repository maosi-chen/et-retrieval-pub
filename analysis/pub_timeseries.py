# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Supporting figure FS_timeseries: overpass-day ET time series at typical test stations.

One test station per ecosystem (grassland, shrubland, forest, cropland, wetland), chosen by a fixed rule:
the station whose transformer NSE is closest to the median NSE of the test stations of that ecosystem
(stations with >= 20 records; the single test wetland station is used as is). For each station, the
two-calendar-year window with the most records is shown: tower observations, the transformer with its
90% split-conformal interval (calibrated on the validation stations, so out of sample), gradient
boosting, and OpenET-SSEBop.

Output: figures_pub/FS_timeseries.(pdf|png) and its caption in captions_all.md (section FS_timeseries).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _paths as P
import aridity_analysis as aa
import pubstyle as ps

ps.use()
ECOS = ['Grassland', 'Shrubland', 'Forest', 'Cropland', 'Wetland']
WIN_YEARS = 2
GAP = pd.Timedelta(days=60)


def pick_stations():
  nse = pd.read_csv(os.path.join(P.EVAL_DIR, 'results_main', 'nse_per_site.csv'))
  nse['eco'] = nse.eco.map(ps.ECO_FROM_CLASS).fillna(nse.eco)
  t = nse[(nse.split == 'test') & nse.included]
  picks = []
  for eco in ECOS:
    g = t[t.eco == eco]
    if g.empty:                       # e.g. a single test station below 20 records
      g = nse[(nse.split == 'test') & (nse.eco == eco)]
    med = g.nse_transformer.median()
    r = g.iloc[(g.nse_transformer - med).abs().argsort().iloc[0]]
    picks.append((eco, r.site_id, med, len(g)))
  return picks


def best_window(g):
  years = sorted(g.datetime.dt.year.unique())
  best = max(years, key=lambda y: ((g.datetime.dt.year >= y) & (g.datetime.dt.year < y + WIN_YEARS)).sum())
  return g[(g.datetime.dt.year >= best) & (g.datetime.dt.year < best + WIN_YEARS)], best


def with_gaps(g):
  """Insert NaN rows in gaps > 60 days so lines and bands are broken there."""
  gap = g.datetime.diff() > GAP
  if gap.any():
    mids = g.datetime[gap] - g.datetime.diff()[gap] / 2
    g = pd.concat([g, pd.DataFrame({'datetime': mids.values})]).sort_values('datetime')
  return g


def main():
  rec = aa.load_records()
  st = aa.load_stations().set_index('site_id')
  picks = pick_stations()
  fig, axes = plt.subplots(len(picks), 1, figsize=(ps.FULL_W, 1.55 * len(picks) + 0.4))
  info = []
  for k, (ax, (eco, site, med, n_eco)) in enumerate(zip(axes, picks)):
    g = rec[rec.site_id == site].sort_values('datetime')
    w, y0 = best_window(g)
    rm = {m: float(np.sqrt(((w[m] - w.y_true_mm) ** 2).mean())) for m in ('transformer', 'gbm', 'ssebop')}
    inside = ((w.y_true_mm >= w.pi90_lo) & (w.y_true_mm <= w.pi90_hi)).mean()
    gg = with_gaps(w)
    ps.style_axes(ax)
    ax.fill_between(gg.datetime, gg.pi90_lo, gg.pi90_hi, color=ps.PRODUCT_COLOR['transformer'], alpha=0.18,
                    lw=0, label='Transformer 90% interval')
    for m in ('transformer', 'gbm', 'ssebop'):
      hollow = m in ps.PRODUCT_HOLLOW
      ax.plot(gg.datetime, gg[m], '-', lw=0.9, color=ps.PRODUCT_COLOR[m], marker=ps.PRODUCT_MARKER[m], ms=2.6,
              mfc='white' if hollow else ps.PRODUCT_COLOR[m], mec=ps.PRODUCT_COLOR[m], mew=0.7,
              label=ps.PRODUCT_LABEL[m])
    ax.plot(w.datetime, w.y_true_mm, 'o', ms=3.4, mfc='white', mec=ps.INK, mew=0.8, label='Observed')
    r = st.loc[site]
    ax.set_title(f'{site} ({eco.lower()}, {r.State}, AI {r.AI:.2f}): RMSE transformer {rm["transformer"]:.2f}, '
                 f'gradient boosting {rm["gbm"]:.2f}, OpenET-SSEBop {rm["ssebop"]:.2f} mm day$^{{-1}}$',
                 loc='left', fontsize=6.8, color=ps.INK)
    ax.set_ylabel('ET (mm day$^{-1}$)')
    ax.set_ylim(bottom=min(0, np.nanmin(gg[['pi90_lo', 'ssebop']].to_numpy()) - 0.1))
    ps.panel_letter(ax, 'abcde'[k], x=-0.07, y=1.0)
    info.append((site, eco, r.State, r.AI, y0, len(w), len(g), med, n_eco, inside))
  axes[0].legend(ncol=5, frameon=False, loc='lower left', bbox_to_anchor=(0, 1.18), fontsize=6.5)
  fig.tight_layout(h_pad=1.0)
  ps.save(fig, 'FS_timeseries')

  parts = '; '.join(f'({"abcde"[i]}) {s}, {e.lower()}, {yy}-{yy + WIN_YEARS - 1}, {nw} of {na} records'
                    for i, (s, e, stt, ai, yy, nw, na, *_r) in enumerate(info))
  cap = ('Daily evapotranspiration (ET) on Landsat overpass days at five test stations, one per ecosystem: observed '
         'ET (open circles), the transformer with its 90% split-conformal prediction interval (shaded; calibrated '
         'on the validation stations, so out of sample), gradient boosting, and OpenET-SSEBop (hollow markers). '
         'Each station is the test station of its ecosystem whose transformer Nash-Sutcliffe efficiency (NSE) is closest to the median NSE of '
         'the test stations of that ecosystem (stations with at least 20 records; the only test wetland station is '
         'shown as is), and the two calendar years with the most records are shown: ' + parts + '. Lines are '
         'broken at gaps longer than 60 days. RMSE values refer to the records shown.')
  ps.add_caption('FS_timeseries', cap, file='captions_ts.md')
  for row in info:
    print(row)


if __name__ == '__main__':
  main()
