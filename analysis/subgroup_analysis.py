# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Subgroup analyses on the held-out towers (validation + test).

1. Benchmark by land use: transformer (EMBFIX ensemble), gradient boosting,
   random forest, GRU, ridge and OpenET-SSEBop on the records all six have;
   RMSE / bias per land-use class (mm/day, smearing-corrected), and the paired
   site-bootstrap difference of each model's RMSE minus the transformer's.
2. Prediction-interval coverage by subgroup (transformer and GBM): land use,
   aridity bin, observed-ET magnitude and season. Test intervals are
   calibrated on validation (out of sample); validation intervals are
   recalibrated leaving each site out, as in eval_metrics.interval_coverage.

Outputs (DATA_ROOT/metrics/model_eval/subgroups/): benchmark_by_land_use.csv,
benchmark_by_land_use.png, coverage_by_subgroup.csv, coverage_by_subgroup.png.
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _paths as P

sys.path.insert(0, P.SRC)
import eval_metrics as evm  # noqa: E402

HERE = P.out_dir('subgroups')
N_BOOT = 2000
RNG = np.random.default_rng(7)
KEYS = ['site_id', 'date', 'landsat']
LANDSAT_ID = {'L7': 0, 'L5': 1, 'L8': 2}
CLASSES = {'Croplands': ['Croplands'], 'Grasslands': ['Grasslands'], 'Shrublands': ['Shrublands'],
           'Forests': ['Evergreen Forests', 'Mixed Forests'], 'Wetland/Riparian': ['Wetland/Riparian']}
MODELS = {  # name -> (record-table tag, display label)
  'transformer': ('embfix_ens', 'Transformer'),
  'gbm': ('gbm_ens', 'Gradient boosting'),
  'rf': ('rf_ens', 'Random forest'),
  'gru': ('gru_ens', 'GRU'),
  'ridge': ('ridge', 'Ridge'),
}
COMPARE = ['gbm', 'rf', 'gru', 'ridge', 'ssebop']
LABEL = {**{k: v[1] for k, v in MODELS.items()}, 'ssebop': 'OpenET-SSEBop'}
COLOR = dict(zip(COMPARE, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']))
SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': GRID,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})


def style(ax, grid='x'):
  ax.set_facecolor(SURFACE)
  for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
  ax.tick_params(length=0)
  ax.grid(axis=grid, color=GRID, lw=0.8)
  ax.set_axisbelow(True)


def newest(tag, split):
  files = [f for f in glob.glob(os.path.join(P.SB_DIR, f'record_table_{tag}_{split}_*.parquet'))
           if os.path.basename(f)[len(f'record_table_{tag}_{split}_'):-len('.parquet')].isdigit()]
  if not files:
    raise FileNotFoundError(f'{tag} {split}')
  return sorted(files)[-1]


def stations():
  st = pd.read_csv(P.STATIONS, index_col=0).rename(columns={'Site ID': 'site_id', 'type': 'lu'})
  cls = {g: c for c, gs in CLASSES.items() for g in gs}
  st['cls'] = st['General classification'].map(cls)
  return st.set_index('site_id')


def aridity_bin(lu, ai):
  if lu == 'R':
    return ['R AI<0.15', 'R 0.15-0.30', 'R AI>=0.30'][int(np.searchsorted([0.15, 0.30], ai, 'right'))]
  if lu == 'F':
    return 'F AI<0.65' if ai < 0.65 else 'F AI>=0.65'
  return {'C': 'Croplands', 'W': 'Wetlands'}[lu]


BIN_ORDER = ['R AI<0.15', 'R 0.15-0.30', 'R AI>=0.30', 'F AI<0.65', 'F AI>=0.65',
             'Croplands', 'Wetlands']


# ==============================================================================
# 1. Benchmark by land use
# ==============================================================================
def model_mm(tag, split):
  """Smearing-corrected mm/day predictions of one model family for a split."""
  t = pd.read_parquet(newest(tag, split))
  if 'y_pred_mmsm' not in t:   # single-model table (ridge): apply its stored smearing
    run = 'ridge_ens' if tag == 'ridge' else tag
    sm = evm.load_smearing(os.path.join(P.EVAL_DIR, run, f'smearing_{run}.json'))
    ts = t.sort_values('key').reset_index(drop=True)   # combine_members returns rows sorted by key
    c = evm.combine_members({tag: t}, sm)
    if not np.allclose(c.y_true.to_numpy(), ts.y_true.to_numpy()):
      raise RuntimeError(f'{tag} {split}: row order after combine_members not as expected')
    t = c.assign(site_id=ts.site_id.values, date=ts.date.values, landsat=ts.landsat.values)
  t = t.assign(date=t.date.astype('int64'))
  return t[KEYS + ['y_true_mm', 'y_pred_mmsm']]


def benchmark_records():
  frames = []
  for split in ('eval', 'test'):
    base = None
    for name, (tag, _lab) in MODELS.items():
      m = model_mm(tag, split).rename(columns={'y_pred_mmsm': name})
      base = m if base is None else base.merge(m.drop(columns='y_true_mm'), on=KEYS, validate='one_to_one')
    base['split'] = split
    frames.append(base)
  rec = pd.concat(frames, ignore_index=True)
  s = pd.read_csv(P.pinned(os.path.join(P.DATA, 'openet_benchmark', 'benchmark_records_embfix_ens_20261029.csv')))
  s = s[s.status == 'ok']
  s = pd.DataFrame({'site_id': s.Site_ID, 'date': s.date_wo_hms.astype('int64'),
                    'landsat': s.landsat_type.map(LANDSAT_ID), 'ssebop': s.ssebop_et})
  n0 = len(rec)
  rec = rec.merge(s, on=KEYS, validate='one_to_one')
  print(f'benchmark: {len(rec)} of {n0} held-out records have all six products')
  return rec


def site_sse(rec, col):
  e = (rec[col] - rec.y_true_mm) ** 2
  return e.groupby(rec.site_id).agg(['sum', 'count'])


def benchmark(rec, st):
  rec = rec.assign(cls=rec.site_id.map(st.cls))
  rows = []
  for split_name, rs in (('pooled', rec), ('eval', rec[rec.split == 'eval']), ('test', rec[rec.split == 'test'])):
    for cls in list(CLASSES) + ['All']:
      r = rs if cls == 'All' else rs[rs.cls == cls]
      if r.empty:
        continue
      sites = r.site_id.unique()
      sse = {m: site_sse(r, m) for m in ['transformer'] + COMPARE}
      idx = RNG.integers(0, len(sites), (N_BOOT, len(sites)))
      boot_rmse = {}
      for m, t in sse.items():
        s_, c_ = t['sum'].reindex(sites).to_numpy(), t['count'].reindex(sites).to_numpy()
        boot_rmse[m] = np.sqrt(s_[idx].sum(1) / c_[idx].sum(1))
      for m in ['transformer'] + COMPARE:
        e = r[m] - r.y_true_mm
        row = {'split': split_name, 'class': cls, 'model': m, 'n_sites': len(sites), 'n': len(r),
               'rmse': float(np.sqrt((e ** 2).mean())), 'bias': float(e.mean())}
        if m != 'transformer':
          d = boot_rmse[m] - boot_rmse['transformer']
          row.update({'d_rmse': row['rmse'] - float(np.sqrt(((r.transformer - r.y_true_mm) ** 2).mean())),
                      'd_lo': float(np.percentile(d, 2.5)), 'd_hi': float(np.percentile(d, 97.5))})
        rows.append(row)
  out = pd.DataFrame(rows)
  out.to_csv(os.path.join(HERE, 'benchmark_by_land_use.csv'), index=False)
  p = out[out.split == 'pooled'].pivot(index='class', columns='model', values='rmse')
  print('\npooled RMSE (mm/day) by land use\n' + p.reindex(list(CLASSES) + ['All'])[['transformer'] + COMPARE].round(3).to_string())
  return out


def plot_benchmark(out):
  d = out[(out.split == 'pooled') & (out.model != 'transformer')]
  t = out[(out.split == 'pooled') & (out.model == 'transformer')].set_index('class')
  order = list(CLASSES) + ['All']
  fig, ax = plt.subplots(figsize=(9, 6.2), facecolor=SURFACE)
  style(ax)
  ax.axvline(0, color=INK2, lw=1, zorder=1)
  offs = dict(zip(COMPARE, np.linspace(-0.3, 0.3, len(COMPARE))))
  for i, cls in enumerate(order):
    for m in COMPARE:
      r = d[(d['class'] == cls) & (d.model == m)].iloc[0]
      ax.plot([r.d_lo, r.d_hi], [i + offs[m]] * 2, color=COLOR[m], lw=2, solid_capstyle='round', zorder=2)
      ax.plot(r.d_rmse, i + offs[m], 'o', ms=6.5, color=COLOR[m], mec=SURFACE, mew=1.2, zorder=3,
              label=LABEL[m] if i == 0 else None)
  ax.set_yticks(range(len(order)), [f'{c}\n({int(t.loc[c, "n_sites"])} towers; transformer {t.loc[c, "rmse"]:.2f})'
                                    for c in order], fontsize=8.5)
  ax.set_ylim(len(order) - 0.5, -0.5)
  ax.axhline(len(order) - 1.5, color=GRID, lw=1)
  ax.set_xlabel('RMSE minus transformer RMSE (mm/day), 95% site-bootstrap CI   [positive = transformer better]')
  ax.set_title('Benchmark by land use, validation + test towers', loc='left', fontsize=11, color=INK, pad=10)
  ax.legend(frameon=False, fontsize=8.5, loc='lower right')
  fig.text(0.5, -0.03, 'Records where all six products exist (98.7%); mm/day, smearing-corrected for the data-driven models. '
           'Few towers per class: CIs are wide.', ha='center', fontsize=8, color=INK2)
  fig.savefig(os.path.join(HERE, 'benchmark_by_land_use.png'), dpi=300, bbox_inches='tight', facecolor=SURFACE)
  plt.close(fig)


# ==============================================================================
# 2. Interval coverage by subgroup
# ==============================================================================
def bounds(df, cal, level, loso):
  """Interval bounds in mm/day, as eval_metrics.interval_coverage."""
  z = df.y_pred.to_numpy(float)
  if not loso:
    return evm.apply_intervals(z, cal, level)
  r = df.y_true.to_numpy(float) - z
  sites = df.site_id.to_numpy()
  lo, hi = np.empty(len(df)), np.empty(len(df))
  args = (cal['yj_mean'], cal['yj_std'], cal['lambda'])
  for s in np.unique(sites):
    m = sites == s
    qlo, qhi = evm._conformal_bounds(r[~m], level)
    lo[m], hi[m] = evm.to_mm_per_day(z[m] + qlo, *args), evm.to_mm_per_day(z[m] + qhi, *args)
  return lo, hi


def coverage(st, level=0.9):
  rows = []
  for model, run in (('transformer', 'embfix_ens'), ('gbm', 'gbm_ens')):
    cal = evm.load_intervals(os.path.join(P.EVAL_DIR, run, f'intervals_{run}.json'))
    for split in ('eval', 'test'):
      df = pd.read_parquet(newest(run, split))
      lo, hi = bounds(df, cal, level, loso=(split == 'eval'))
      df = df.assign(inside=(df.y_true_mm >= lo) & (df.y_true_mm <= hi), width=hi - lo,
                     month=pd.to_datetime(df.datetime).dt.month)
      df['Land use'] = df.site_id.map(st.cls)
      df['Aridity'] = [aridity_bin(st.lu.get(s), st.AI.get(s)) for s in df.site_id]
      df['Observed ET'] = pd.cut(df.y_true_mm, [-np.inf, 1, 3, 5, np.inf],
                                 labels=['<1 mm/day', '1-3 mm/day', '3-5 mm/day', '>5 mm/day']).astype(str)
      df['Season'] = df.month.map({12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM',
                                   6: 'JJA', 7: 'JJA', 8: 'JJA', 9: 'SON', 10: 'SON', 11: 'SON'})
      df['All'] = 'All'
      for dim in ('All', 'Land use', 'Aridity', 'Observed ET', 'Season'):
        for grp, g in df.groupby(dim):
          sites = g.site_id.unique()
          ins = g.inside.groupby(g.site_id).agg(['sum', 'count']).reindex(sites)
          idx = RNG.integers(0, len(sites), (N_BOOT, len(sites)))
          bc = ins['sum'].to_numpy()[idx].sum(1) / ins['count'].to_numpy()[idx].sum(1)
          rows.append({'model': model, 'split': split, 'dimension': dim, 'group': grp, 'level': level,
                       'n_sites': len(sites), 'n': len(g), 'coverage': g.inside.mean(),
                       'lo': np.percentile(bc, 2.5), 'hi': np.percentile(bc, 97.5),
                       'width_median_mm': g.width.median()})
  out = pd.DataFrame(rows)
  out.to_csv(os.path.join(HERE, 'coverage_by_subgroup.csv'), index=False)
  a = out[(out.model == 'transformer') & (out.dimension == 'All')]
  print('\ntransformer 90% coverage, all records: ' + ', '.join(f'{r.split} {r.coverage:.3f}' for _, r in a.iterrows()))
  return out


def plot_coverage(out):
  dims = [('Land use', list(CLASSES)), ('Aridity', BIN_ORDER),
          ('Observed ET', ['<1 mm/day', '1-3 mm/day', '3-5 mm/day', '>5 mm/day']),
          ('Season', ['DJF', 'MAM', 'JJA', 'SON'])]
  col = {('transformer', 'eval'): '#2a78d6', ('transformer', 'test'): '#eb6834'}
  lab = {('transformer', 'eval'): 'Validation (leave-one-site-out)', ('transformer', 'test'): 'Test'}
  fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), facecolor=SURFACE, sharex=True,
                           gridspec_kw={'width_ratios': [5, 8, 4, 4], 'wspace': 0.55})
  t = out[out.model == 'transformer']
  for ax, (dim, groups) in zip(axes, dims):
    style(ax)
    ax.axvline(0.9, color=INK2, lw=1, ls='--', zorder=1)
    for split, off in (('eval', -0.15), ('test', 0.15)):
      for i, g in enumerate(groups):
        r = t[(t.split == split) & (t.dimension == dim) & (t.group == g)]
        if r.empty:
          continue
        r = r.iloc[0]
        c = col[('transformer', split)]
        ax.plot([r.lo, r.hi], [i + off] * 2, color=c, lw=2, solid_capstyle='round')
        ax.plot(r.coverage, i + off, 'o', ms=6.5, color=c, mec=SURFACE, mew=1.2,
                label=lab[('transformer', split)] if (i == 0 and dim == 'Land use') else None)
    nsite = t[(t.dimension == dim)].groupby('group').n_sites.sum()
    ax.set_yticks(range(len(groups)), [f'{g} ({int(nsite.get(g, 0))})' for g in groups], fontsize=8)
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.set_title(dim, loc='left', color=INK)
    ax.set_xlim(0.5, 1.03)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel('90% interval coverage')
  h, l = axes[0].get_legend_handles_labels()
  fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.07))
  fig.text(0.5, -0.11, 'Transformer, held-out towers; 95% site-bootstrap CIs; dashed line = nominal 0.90. Labels: towers '
           '(validation + test). Test intervals calibrated on validation; validation recalibrated leaving each site out.',
           ha='center', fontsize=8, color=INK2)
  fig.savefig(os.path.join(HERE, 'coverage_by_subgroup.png'), dpi=300, bbox_inches='tight', facecolor=SURFACE)
  plt.close(fig)


if __name__ == '__main__':
  st = stations()
  rec = benchmark_records()
  out = benchmark(rec, st)
  plot_benchmark(out)
  cov = coverage(st)
  plot_coverage(cov)
  print('outputs in', HERE)
