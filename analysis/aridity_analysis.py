# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Current-split analysis along aridity (no retraining).

Inputs : data/station_info_lu.csv (AI = P/PET, type R/F/C/W),
         metrics/site_bootstrap record tables (EMBFIX ensemble, GBM ensemble),
         data/openet_benchmark/benchmark_records_embfix_ens_20261029.csv (SSEBop).
Outputs (this folder):
  1. split_by_bin.csv                 towers per split x (land use, AI bin)
  2. per_site_metrics.csv             per held-out tower RMSE / bias, 3 products
     per_site_vs_aridity.png          per-tower RMSE and paired differences vs AI
     aridity_slopes.csv               slope of per-tower differences on AI, site-bootstrap CI
  3. monthly_rmse.png / yearly_rmse.csv   error by month / year per land-use group
  4. timeseries_heldout.pdf           obs, transformer (+PI90), GBM, SSEBop per tower
All metrics in mm/day (smearing-corrected) on records where all three products exist.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

import _paths as P

HERE = P.out_dir('aridity')   # outputs: DATA_ROOT/metrics/model_eval/aridity/
ROOT = P.DATA_ROOT
SB = os.path.join(ROOT, 'metrics', 'site_bootstrap')
TABLES = {
  'transformer': 'record_table_embfix_ens_{split}_20261016.parquet',
  'gbm': 'record_table_gbm_ens_{split}_20261030.parquet',
}
SSEBOP = P.pinned(os.path.join(ROOT, 'data', 'openet_benchmark', 'benchmark_records_embfix_ens_20261029.csv'))
STATIONS = P.STATIONS
LANDSAT_ID = {'L7': 0, 'L5': 1, 'L8': 2}
N_BOOT = 2000
RNG = np.random.default_rng(42)

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
PROD_COLOR = {'transformer': '#2a78d6', 'gbm': '#eb6834', 'ssebop': '#1baf7a'}
PROD_LABEL = {'transformer': 'Transformer', 'gbm': 'Gradient boosting', 'ssebop': 'OpenET-SSEBop'}
LU_COLOR = {'R': '#2a78d6', 'F': '#1baf7a', 'C': '#eda100', 'W': '#e87ba4'}
LU_LABEL = {'R': 'Rangelands', 'F': 'Forests', 'C': 'Croplands', 'W': 'Wetlands'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})


def aridity_bin(lu, ai):
  if lu == 'R':
    edges, names = [0.15, 0.30, 0.45], ['R1 <0.15', 'R2 0.15-0.30', 'R3 0.30-0.45', 'R4 >=0.45']
  elif lu == 'F':
    edges, names = [0.65], ['F1 <0.65', 'F2 >=0.65']
  else:
    return lu
  return names[int(np.searchsorted(edges, ai, side='right'))]


BIN_ORDER = ['R1 <0.15', 'R2 0.15-0.30', 'R3 0.30-0.45', 'R4 >=0.45', 'F1 <0.65', 'F2 >=0.65', 'C', 'W']


def style(ax, grid_axis='y'):
  ax.set_facecolor(SURFACE)
  for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
  ax.tick_params(length=0)
  ax.grid(axis=grid_axis, color=GRID, lw=0.7)
  ax.set_axisbelow(True)


# ==============================================================================
# Data
# ==============================================================================
def load_stations():
  st = pd.read_csv(STATIONS, index_col=0).rename(columns={'Site ID': 'site_id', 'type': 'lu'})
  st['bin'] = [aridity_bin(l, a) for l, a in zip(st.lu, st.AI)]
  return st[['site_id', 'lu', 'bin', 'AI', 'General classification', 'State']]


def site_splits():
  rows = []
  for split in ('train', 'eval', 'test'):
    d = pd.read_parquet(P.pinned(os.path.join(SB, TABLES['transformer'].format(split=split))),
                        columns=['site_id'])
    rows += [(s, split) for s in d.site_id.unique()]
  return pd.DataFrame(rows, columns=['site_id', 'split'])


def load_records():
  """Held-out records with all three products (mm/day)."""
  keys = ['site_id', 'date', 'landsat']
  frames = []
  for split in ('eval', 'test'):
    t = pd.read_parquet(P.pinned(os.path.join(SB, TABLES['transformer'].format(split=split))))
    t = t[keys + ['datetime', 'y_true_mm', 'y_pred_mmsm', 'pi90_lo', 'pi90_hi']].rename(
      columns={'y_pred_mmsm': 'transformer'})
    g = pd.read_parquet(P.pinned(os.path.join(SB, TABLES['gbm'].format(split=split))))
    g = g[keys + ['y_pred_mmsm']].rename(columns={'y_pred_mmsm': 'gbm'})
    m = t.merge(g, on=keys, validate='one_to_one')
    m['split'] = split
    frames.append(m)
  rec = pd.concat(frames, ignore_index=True)
  rec['date'] = rec.date.astype('int64')
  s = pd.read_csv(SSEBOP)
  s = s[s.status == 'ok']
  s = pd.DataFrame({'site_id': s.Site_ID, 'date': s.date_wo_hms.astype('int64'),
                    'landsat': s.landsat_type.map(LANDSAT_ID), 'ssebop': s.ssebop_et})
  n0 = len(rec)
  rec = rec.merge(s, on=keys, how='inner', validate='one_to_one')
  print(f'records with all three products: {len(rec)} of {n0} ({len(rec) / n0:.1%})')
  rec['datetime'] = pd.to_datetime(rec.datetime)
  rec['month'] = rec.datetime.dt.month
  rec['year'] = rec.datetime.dt.year
  return rec


# ==============================================================================
# 1. Split coverage per bin
# ==============================================================================
def split_by_bin(st, sp):
  d = st.merge(sp, on='site_id', how='left').fillna({'split': 'not used'})
  tab = pd.crosstab(d.bin, d.split).reindex(BIN_ORDER).fillna(0).astype(int)
  tab = tab[[c for c in ('train', 'eval', 'test', 'not used') if c in tab]]
  tab['held-out'] = tab.get('eval', 0) + tab.get('test', 0)
  tab.loc['total'] = tab.sum()
  tab.to_csv(os.path.join(HERE, 'split_by_bin.csv'))
  print('\n1. towers per split and bin\n' + tab.to_string())
  return d


# ==============================================================================
# 2. Per-tower accuracy vs aridity
# ==============================================================================
def per_site(rec, st):
  rows = []
  for site, g in rec.groupby('site_id'):
    r = {'site_id': site, 'split': g.split.iat[0], 'n': len(g)}
    for p in PROD_COLOR:
      e = g[p] - g.y_true_mm
      r[f'rmse_{p}'] = float(np.sqrt(np.mean(e ** 2)))
      r[f'bias_{p}'] = float(e.mean())
    rows.append(r)
  ps = pd.DataFrame(rows).merge(st, on='site_id', how='left')
  ps['d_gbm_minus_trf'] = ps.rmse_gbm - ps.rmse_transformer
  ps['d_ssebop_minus_trf'] = ps.rmse_ssebop - ps.rmse_transformer
  ps.to_csv(os.path.join(HERE, 'per_site_metrics.csv'), index=False)
  return ps


def slope_ci(x, y, w=None, groups=None):
  """OLS slope of y on x (weights w), site-bootstrap 95% CI."""
  x, y = np.asarray(x, float), np.asarray(y, float)
  w = np.ones_like(x) if w is None else np.asarray(w, float)

  def _fit(i):
    return np.polyfit(x[i], y[i], 1, w=np.sqrt(w[i]))[0]
  b = _fit(np.arange(len(x)))
  boots = [_fit(RNG.integers(0, len(x), len(x))) for _ in range(N_BOOT)]
  lo, hi = np.percentile(boots, [2.5, 97.5])
  return b, lo, hi


def aridity_slopes(ps):
  rows = []
  for lu_set, name in (({'R', 'F'}, 'R+F'), ({'R'}, 'R'), ({'F'}, 'F'), ({'R', 'F', 'C', 'W'}, 'all')):
    d = ps[ps.lu.isin(lu_set)]
    for col in ('d_gbm_minus_trf', 'd_ssebop_minus_trf'):
      b, lo, hi = slope_ci(d.AI, d[col], w=d.n)
      rows.append({'group': name, 'n_sites': len(d), 'difference': col,
                   'slope_per_AI': b, 'lo': lo, 'hi': hi})
  out = pd.DataFrame(rows)
  out.to_csv(os.path.join(HERE, 'aridity_slopes.csv'), index=False)
  print('\n2. slope of per-tower RMSE difference on AI (record-weighted, site bootstrap)\n'
        + out.round(3).to_string(index=False))
  return out


def plot_per_site(ps):
  fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), facecolor=SURFACE,
                           gridspec_kw={'wspace': 0.28})
  ax = axes[0]
  style(ax)
  for p, off in zip(PROD_COLOR, (-0.004, 0, 0.004)):
    ax.plot(ps.AI + off, ps[f'rmse_{p}'], 'o', ms=6, color=PROD_COLOR[p], mec=SURFACE,
            mew=1, alpha=0.9, label=PROD_LABEL[p])
  ax.set_xlabel('Aridity index (P/PET)')
  ax.set_ylabel('Per-tower RMSE (mm/day)')
  ax.set_title('Per-tower RMSE', loc='left', color=INK)
  ax.legend(frameon=False, fontsize=8)
  for ax, col, title in ((axes[1], 'd_gbm_minus_trf', 'GBM − transformer'),
                         (axes[2], 'd_ssebop_minus_trf', 'SSEBop − transformer')):
    style(ax)
    ax.axhline(0, color=INK2, lw=1)
    for lu in LU_COLOR:
      d = ps[ps.lu == lu]
      ax.plot(d.AI, d[col], 'o', ms=7, color=LU_COLOR[lu], mec=SURFACE, mew=1,
              label=f'{LU_LABEL[lu]} ({len(d)})')
    d = ps[ps.lu.isin({'R', 'F'})]
    b = np.polyfit(d.AI, d[col], 1, w=np.sqrt(d.n))
    xs = np.linspace(ps.AI.min(), ps.AI.max(), 2)
    ax.plot(xs, np.polyval(b, xs), color=INK2, lw=1.5, ls='--', label='Trend, R+F (weighted)')
    ax.set_xlabel('Aridity index (P/PET)')
    ax.set_ylabel('Δ RMSE (mm/day), positive = transformer better')
    ax.set_title(title, loc='left', color=INK)
    ax.legend(frameon=False, fontsize=7.5)
  fig.text(0.5, -0.04, f'{len(ps)} held-out towers (validation + test), records where all three '
           'products exist; mm/day, smearing-corrected.', ha='center', fontsize=8, color=INK2)
  fig.savefig(os.path.join(HERE, 'per_site_vs_aridity.png'), dpi=300, bbox_inches='tight',
              facecolor=SURFACE)
  plt.close(fig)


# ==============================================================================
# 3. Errors by month / year per land-use group
# ==============================================================================
def rmse(g, p):
  return float(np.sqrt(np.mean((g[p] - g.y_true_mm) ** 2)))


def monthly(rec):
  fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), facecolor=SURFACE, sharey=True,
                           gridspec_kw={'wspace': 0.08})
  for ax, lu in zip(axes, LU_COLOR):
    style(ax)
    d = rec[rec.lu == lu]
    for p in PROD_COLOR:
      m = d.groupby('month').apply(lambda g: rmse(g, p))
      ax.plot(m.index, m.values, '-o', lw=2, ms=6, color=PROD_COLOR[p], mec=SURFACE,
              label=PROD_LABEL[p])
    n = d.groupby('month').size().reindex(range(1, 13), fill_value=0)
    for mo, k in n.items():
      ax.text(mo, 0.02, str(k), ha='center', fontsize=6.5, color=INK2,
              transform=ax.get_xaxis_transform())
    ax.set_xticks(range(1, 13), list('JFMAMJJASOND'))
    ax.set_title(f'{LU_LABEL[lu]} ({d.site_id.nunique()} towers)', loc='left', color=INK)
  axes[0].set_ylabel('RMSE (mm/day)')
  axes[0].legend(frameon=False, fontsize=8)
  fig.text(0.5, -0.03, 'Held-out towers; numbers at the bottom are records per month.',
           ha='center', fontsize=8, color=INK2)
  fig.savefig(os.path.join(HERE, 'monthly_rmse.png'), dpi=300, bbox_inches='tight',
              facecolor=SURFACE)
  plt.close(fig)

  rows = []
  for (lu, yr), g in rec.groupby(['lu', 'year']):
    rows.append({'lu': lu, 'year': yr, 'n': len(g), 'n_sites': g.site_id.nunique(),
                 **{f'rmse_{p}': rmse(g, p) for p in PROD_COLOR}})
  yr = pd.DataFrame(rows)
  yr.to_csv(os.path.join(HERE, 'yearly_rmse.csv'), index=False)
  rows = []
  for b, g in rec.groupby('bin'):
    rows.append({'bin': b, 'n_sites': g.site_id.nunique(), 'n': len(g),
                 **{f'rmse_{p}': rmse(g, p) for p in PROD_COLOR}})
  bt = pd.DataFrame(rows).set_index('bin').reindex(BIN_ORDER).dropna(how='all')
  bt.to_csv(os.path.join(HERE, 'rmse_by_bin.csv'))
  print('\n3. RMSE by aridity bin (pooled records; descriptive, few towers per bin)\n'
        + bt.round(3).to_string())


# ==============================================================================
# 4. Time series per held-out tower
# ==============================================================================
def timeseries(rec, ps, per_page=6):
  order = ps.assign(b=pd.Categorical(ps.bin, BIN_ORDER, ordered=True)).sort_values(['b', 'AI'])
  sites = order.site_id.tolist()
  with PdfPages(os.path.join(HERE, 'timeseries_heldout.pdf')) as pdf:
    for i in range(0, len(sites), per_page):
      fig, axes = plt.subplots(per_page, 1, figsize=(11, 2.1 * per_page), facecolor=SURFACE)
      for ax, site in zip(axes, sites[i:i + per_page]):
        style(ax, 'both')
        g = rec[rec.site_id == site].sort_values('datetime')
        # break lines and bands across gaps > 60 days (NaN row inserted mid-gap)
        gap = g.datetime.diff() > pd.Timedelta(days=60)
        if gap.any():
          mids = g.datetime[gap] - g.datetime.diff()[gap] / 2
          g = pd.concat([g, pd.DataFrame({'datetime': mids.values})]).sort_values('datetime')
        r = order[order.site_id == site].iloc[0]
        ax.fill_between(g.datetime, g.pi90_lo, g.pi90_hi, color=PROD_COLOR['transformer'],
                        alpha=0.15, lw=0, label='Transformer 90% PI')
        for p in PROD_COLOR:
          ax.plot(g.datetime, g[p], '-o', lw=1, ms=3, color=PROD_COLOR[p], label=PROD_LABEL[p])
        ax.plot(g.datetime, g.y_true_mm, 'o', ms=4, mfc=SURFACE, mec=INK, mew=1, label='Tower')
        ax.set_title(f'{site}  |  {r["General classification"]}, {r.State}  |  bin {r.bin}, '
                     f'AI {r.AI:.2f}  |  {r.split}  |  RMSE trf {r.rmse_transformer:.2f}, '
                     f'GBM {r.rmse_gbm:.2f}, SSEBop {r.rmse_ssebop:.2f}',
                     loc='left', fontsize=8, color=INK)
        ax.set_ylabel('ET (mm/day)')
      for ax in axes[len(sites[i:i + per_page]):]:
        ax.set_visible(False)
      axes[0].legend(ncol=5, frameon=False, fontsize=7.5, loc='upper left',
                     bbox_to_anchor=(0, 1.45))
      fig.tight_layout()
      pdf.savefig(fig, facecolor=SURFACE)
      plt.close(fig)


# ==============================================================================
# 5. SSEBop at all towers (no training, so independent of the split)
# ==============================================================================
def ssebop_all_towers(st):
  by = pd.read_csv(os.path.join(ROOT, 'data', 'openet_benchmark', 'ssebop_vs_tower_by_site.csv'))
  d = by.merge(st, on='site_id', how='inner')
  rows = []
  for col in ('rmse', 'bias', 'share_zero'):
    for name, mask in (('R+F', d.lu.isin(['R', 'F'])), ('all', d.lu.notna())):
      b, lo, hi = slope_ci(d.AI[mask], d[col][mask], w=d.n[mask])
      rows.append({'metric': col, 'group': name, 'n_sites': int(mask.sum()),
                   'slope_per_AI': b, 'lo': lo, 'hi': hi})
  sl = pd.DataFrame(rows)
  sl.to_csv(os.path.join(HERE, 'ssebop_all_towers_slopes.csv'), index=False)
  tab = d.groupby('bin').apply(lambda g: pd.Series({
    'n_sites': len(g), 'n': g.n.sum(),
    'rmse_median': g.rmse.median(), 'bias_median': g.bias.median(),
    'share_zero': np.average(g.share_zero, weights=g.n)})).reindex(BIN_ORDER)
  tab.to_csv(os.path.join(HERE, 'ssebop_all_towers_by_bin.csv'))
  print('\n5. SSEBop vs tower at all towers, by bin (per-tower medians)\n' + tab.round(3).to_string())
  print(sl.round(3).to_string(index=False))

  fig, axes = plt.subplots(1, 3, figsize=(14, 4), facecolor=SURFACE, gridspec_kw={'wspace': 0.28})
  for ax, col, lab in zip(axes, ('rmse', 'bias', 'share_zero'),
                          ('RMSE (mm/day)', 'Bias, SSEBop − tower (mm/day)', 'Share of records with ET = 0')):
    style(ax, 'both')
    if col == 'bias':
      ax.axhline(0, color=INK2, lw=1)
    for lu in LU_COLOR:
      g = d[d.lu == lu]
      held = g.split != 'train'
      ax.plot(g.AI[~held], g[col][~held], 'o', ms=6, color=LU_COLOR[lu], mec=SURFACE, mew=0.8,
              label=f'{LU_LABEL[lu]} ({len(g)})')
      ax.plot(g.AI[held], g[col][held], 'o', ms=6, mfc=SURFACE, mec=LU_COLOR[lu], mew=1.2)
    ax.set_xlabel('Aridity index (P/PET)')
    ax.set_ylabel(lab)
  axes[0].legend(frameon=False, fontsize=8)
  axes[0].set_title('OpenET-SSEBop vs tower, all towers', loc='left', color=INK)
  fig.text(0.5, -0.05, f'{len(d)} towers; hollow = model validation/test towers, filled = model training '
           'towers (irrelevant for SSEBop, which is not trained on towers).',
           ha='center', fontsize=8, color=INK2)
  fig.savefig(os.path.join(HERE, 'ssebop_all_towers_vs_aridity.png'), dpi=300,
              bbox_inches='tight', facecolor=SURFACE)
  plt.close(fig)


if __name__ == '__main__':
  st = load_stations()
  sp = site_splits()
  split_by_bin(st, sp)
  rec = load_records().merge(st[['site_id', 'lu', 'bin', 'AI']], on='site_id', how='left')
  ps = per_site(rec, st)
  aridity_slopes(ps)
  plot_per_site(ps)
  monthly(rec)
  timeseries(rec, ps)
  ssebop_all_towers(st)
  print('\noutputs in', HERE)
