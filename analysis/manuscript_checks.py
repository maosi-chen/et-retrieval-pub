# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Local checks for the manuscript revision (no repo code changed).

1. record counts: raw merged data (seq_ET_v3, seq_ET_v4 site split) vs record
   tables; per-split land-use composition (Table TBL_DS replacement)
2. EMBFIX diagnostics figure (smearing-corrected mm/day)
3. learning curves (only if history.csv files are available locally)
4. cropland bias vs aridity / ET magnitude, EMBFIX vs GBM

Outputs in this folder.
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import _paths as P

HERE = P.out_dir('manuscript_checks')   # outputs: DATA_ROOT/metrics/model_eval/manuscript_checks/
ROOT = P.DATA_ROOT
SB = os.path.join(ROOT, 'metrics', 'site_bootstrap')
SPLITS = ('train', 'eval', 'test')
SPLIT_LABEL = {'train': 'Train', 'eval': 'Validation', 'test': 'Test'}
SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
PAL = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']
SPLIT_COLOR = {'train': PAL[2], 'eval': PAL[0], 'test': PAL[1]}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})


def style(ax, grid='both'):
  ax.set_facecolor(SURFACE)
  for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
  ax.tick_params(length=0)
  ax.grid(axis=grid, color=GRID, lw=0.7)
  ax.set_axisbelow(True)


def rec(tag, split):
  f = sorted(glob.glob(os.path.join(SB, f'record_table_{tag}_{split}_2026????.parquet')))
  f = [x for x in f if os.path.basename(x).count('_test_') <= 1 or split != 'test']
  return pd.read_parquet(f[-1])


def stations():
  st = pd.read_csv(P.STATIONS, index_col=0)
  return st.rename(columns={'Site ID': 'site_id', 'type': 'lu', 'General classification': 'lc'})


# ==============================================================================
# 1. Record counts and composition
# ==============================================================================
def item1(st):
  out = []
  tables = {s: rec('embfix_ens', s) for s in SPLITS}
  pts = {s: pd.read_csv(os.path.join(ROOT, 'data', 'openet_benchmark', f'points_{s}.csv')) for s in SPLITS}
  rows = []
  for s in SPLITS:
    rows.append({'split': s, 'record_table_records': len(tables[s]), 'record_table_sites': tables[s].site_id.nunique(),
                 'points_records': len(pts[s]), 'points_sites': pts[s].Site_ID.nunique()})
  v3p = os.path.join(HERE, '_v3_keys.parquet')
  v4p = os.path.join(HERE, '_v4_keys.parquet')
  if os.path.exists(v4p):
    v4 = pd.read_parquet(v4p)
    for r in rows:
      g = v4[v4.split == r['split']]
      r['v4_records'], r['v4_sites'] = len(g), g.site.nunique()
  counts = pd.DataFrame(rows)
  counts.loc['total'] = counts.sum(numeric_only=True)
  counts.loc['total', 'split'] = 'total'
  counts.to_csv(os.path.join(HERE, 'record_counts_by_source.csv'), index=False)
  out.append('record counts by source\n' + counts.to_string(index=False))

  if os.path.exists(v3p) and os.path.exists(v4p):
    v3, v4 = pd.read_parquet(v3p), pd.read_parquet(v4p)
    out.append(f'seq_ET_v3 (pre-site-split merged): {len(v3)} records, {v3.site.nunique()} sites; '
               f'seq_ET_v4 (site split): {len(v4)} records, {v4.site.nunique()} sites')
    k3 = v3.groupby('site').size()
    k4 = v4.groupby('site').size()
    diff = pd.concat([k3.rename('v3'), k4.rename('v4')], axis=1).fillna(0).astype(int)
    diff['v3_minus_v4'] = diff.v3 - diff.v4
    diff = diff[diff.v3_minus_v4 != 0].sort_values('v3_minus_v4', ascending=False)
    diff.to_csv(os.path.join(HERE, 'record_count_diff_v3_vs_v4_by_site.csv'))
    out.append(f'sites whose count differs v3 vs v4: {len(diff)}; total difference {diff.v3_minus_v4.sum()}\n'
               + diff.head(25).to_string())
    # record-level: keys in v3 not in v4
    key = ['site', 'date', 'sensor']
    m = v3.merge(v4[key].drop_duplicates().assign(_in4=1), on=key, how='left')
    miss = m[m._in4.isna()]
    miss.to_csv(os.path.join(HERE, 'records_in_v3_not_in_v4.csv'), index=False)
    out.append(f'v3 records whose (site, date, sensor) is absent from v4: {len(miss)} '
               f'at {miss.site.nunique()} sites')

  # composition table
  comp = []
  for s in SPLITS:
    t = tables[s].merge(st[['site_id', 'lc']], on='site_id', how='left')
    row = {'split': SPLIT_LABEL[s], 'sites': t.site_id.nunique(), 'records': len(t)}
    for lc, g in t.groupby('lc'):
      row[f'{lc} %'] = round(100 * len(g) / len(t), 2)
      row[f'{lc} sites'] = g.site_id.nunique()
    comp.append(row)
  comp = pd.DataFrame(comp)
  tot = sum(len(tables[s]) for s in SPLITS)
  comp.insert(3, 'records % of total', (100 * comp.records / tot).round(2))
  comp.to_csv(os.path.join(HERE, 'split_composition_table.csv'), index=False)
  out.append('split composition (records % by General classification; sites per class)\n'
             + comp.to_string(index=False))
  return '\n\n'.join(out)


# ==============================================================================
# 2. EMBFIX diagnostics
# ==============================================================================
def metrics(y, p):
  e = p - y
  return {'rmse': float(np.sqrt(np.mean(e ** 2))), 'bias': float(e.mean()),
          'r2': float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)), 'n': len(y)}


def item2():
  fig, axes = plt.subplots(2, 3, figsize=(13, 8.2), facecolor=SURFACE,
                           gridspec_kw={'hspace': 0.42, 'wspace': 0.28})
  lim = 0
  data = {}
  for s in SPLITS:
    t = rec('embfix_ens', s)
    data[s] = (t.y_true_mm.to_numpy(), t.y_pred_mmsm.to_numpy())
    lim = max(lim, t.y_true_mm.max(), t.y_pred_mmsm.max())
  lim = np.ceil(lim)
  out = []
  for j, s in enumerate(SPLITS):
    y, p = data[s]
    m = metrics(y, p)
    out.append(f"{s}: n {m['n']}, RMSE {m['rmse']:.3f}, bias {m['bias']:+.3f}, R2 {m['r2']:.3f}")
    ax = axes[0, j]
    style(ax)
    ax.hexbin(y, p, gridsize=55, extent=(0, lim, 0, lim), mincnt=1, cmap='Blues',
              bins='log', linewidths=0)
    ax.plot([0, lim], [0, lim], color=INK2, lw=1, ls='--')
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect('equal')
    ax.set_xlabel('Observed ET (mm/day)')
    if j == 0:
      ax.set_ylabel('Predicted ET (mm/day)')
    ax.set_title(f'{SPLIT_LABEL[s]} ({m["n"]} records)', loc='left', color=INK)
    ax.text(0.04, 0.96, f"RMSE {m['rmse']:.2f}\nbias {m['bias']:+.2f}\nR² {m['r2']:.2f}",
            transform=ax.transAxes, va='top', fontsize=8.5, color=INK2)
  # residual histograms
  ax = axes[1, 0]
  style(ax, 'y')
  bins = np.linspace(-6, 6, 61)
  for s in SPLITS:
    y, p = data[s]
    ax.hist(p - y, bins=bins, density=True, histtype='step', lw=2, color=SPLIT_COLOR[s],
            label=SPLIT_LABEL[s])
  ax.axvline(0, color=INK2, lw=1)
  ax.set_xlabel('Residual, predicted − observed (mm/day)')
  ax.set_ylabel('Density')
  ax.set_title('Residual distribution', loc='left', color=INK)
  ax.legend(frameon=False, fontsize=8)
  # residual vs observed (binned mean)
  ax = axes[1, 1]
  style(ax)
  edges = np.arange(0, 12.5, 1.0)
  for s in SPLITS:
    y, p = data[s]
    idx = np.digitize(y, edges) - 1
    mb = [np.mean((p - y)[idx == i]) if (idx == i).sum() >= 10 else np.nan for i in range(len(edges) - 1)]
    ax.plot(edges[:-1] + 0.5, mb, '-o', lw=2, ms=6, color=SPLIT_COLOR[s], mec=SURFACE,
            label=SPLIT_LABEL[s])
  ax.axhline(0, color=INK2, lw=1)
  ax.set_xlabel('Observed ET (mm/day, 1 mm bins, ≥10 records)')
  ax.set_ylabel('Mean residual (mm/day)')
  ax.set_title('Bias vs observed ET', loc='left', color=INK)
  ax.legend(frameon=False, fontsize=8)
  # Q-Q
  ax = axes[1, 2]
  style(ax)
  for s in SPLITS:
    y, p = data[s]
    r = p - y
    z = (r - r.mean()) / r.std()
    q = np.sort(z)
    th = stats.norm.ppf((np.arange(1, len(q) + 1) - 0.5) / len(q))
    ax.plot(th, q, '.', ms=3, color=SPLIT_COLOR[s], label=SPLIT_LABEL[s])
  ax.plot([-4, 4], [-4, 4], color=INK2, lw=1, ls='--')
  ax.set_xlim(-4.2, 4.2); ax.set_ylim(-6, 8)
  ax.set_xlabel('Theoretical normal quantile')
  ax.set_ylabel('Standardised residual quantile')
  ax.set_title('Q-Q plot of residuals', loc='left', color=INK)
  ax.legend(frameon=False, fontsize=8, markerscale=3)
  fig.text(0.5, 0.02, 'EMBFIX 3-seed ensemble, smearing-corrected mm/day. Validation and test towers are '
           'unseen in training; train shown for reference.', ha='center', fontsize=8, color=INK2)
  fig.savefig(os.path.join(HERE, 'embfix_diagnostics.png'), dpi=300, bbox_inches='tight',
              facecolor=SURFACE)
  plt.close(fig)
  return '\n'.join(out)


# ==============================================================================
# 4. Cropland bias
# ==============================================================================
def item4(st):
  st2 = st.set_index('site_id')
  rows, frames = [], {}
  for model, tag in (('EMBFIX', 'embfix_ens'), ('GBM', 'gbm_ens')):
    t = pd.concat([rec(tag, s).assign(split=s) for s in ('eval', 'test')], ignore_index=True)
    t = t.join(st2[['lu', 'AI', 'lc', 'State']], on='site_id')
    c = t[t.lu == 'C'].copy()
    c['e'] = c.y_pred_mmsm - c.y_true_mm
    c['arid'] = np.where(c.AI < 0.3, 'AI<0.3', 'AI>=0.3')
    c['high'] = np.where(c.y_true_mm > 5, 'obs>5', 'obs<=5')
    frames[model] = c

    def add(label, g):
      rows.append({'model': model, 'subset': label, 'n_records': len(g), 'n_sites': g.site_id.nunique(),
                   'mbe': g.e.mean(), 'rmse': np.sqrt((g.e ** 2).mean())})
    add('all croplands', c)
    for k, g in c.groupby('arid'):
      add(k, g)
    for k, g in c.groupby('high'):
      add(k, g)
    for (a, h), g in c.groupby(['arid', 'high']):
      add(f'{a} & {h}', g)
  tab = pd.DataFrame(rows)
  c = frames['EMBFIX']
  hi = c[c.y_true_mm > 5]
  share_held = (hi.AI < 0.3).mean() if len(hi) else np.nan
  # train towers for the share statistic
  tr = rec('embfix_ens', 'train').join(st2[['lu', 'AI']], on='site_id')
  trc = tr[tr.lu == 'C']
  trhi = trc[trc.y_true_mm > 5]
  notes = (f'held-out cropland: {c.site_id.nunique()} towers ({(c.AI < 0.3).groupby(c.site_id).first().sum()} with AI<0.3), '
           f'{len(c)} records; obs>5 mm/day: {len(hi)} records ({100 * len(hi) / len(c):.1f}%), '
           f'{100 * share_held:.0f}% of them at AI<0.3 towers\n'
           f'train cropland: {trc.site_id.nunique()} towers, {len(trc)} records; obs>5: {len(trhi)} '
           f'({100 * len(trhi) / len(trc):.1f}%), {100 * (trhi.AI < 0.3).mean():.0f}% at AI<0.3 towers')
  per_site = (c.groupby('site_id').agg(AI=('AI', 'first'), state=('State', 'first'), n=('e', 'size'),
                                       mbe=('e', 'mean'), share_obs_gt5=('y_true_mm', lambda v: (v > 5).mean()))
              .join(frames['GBM'].groupby('site_id').e.mean().rename('mbe_gbm')).sort_values('AI'))
  tab.to_csv(os.path.join(HERE, 'cropland_bias_table.csv'), index=False)
  per_site.to_csv(os.path.join(HERE, 'cropland_bias_by_site.csv'))

  fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=SURFACE, gridspec_kw={'wspace': 0.28})
  ax = axes[0]
  style(ax)
  edges = np.arange(0, 12.5, 1.0)
  for k, (model, f) in enumerate(frames.items()):
    for arid, ls in (('AI<0.3', '-'), ('AI>=0.3', '--')):
      g = f[f.arid == arid]
      idx = np.digitize(g.y_true_mm, edges) - 1
      mb = [g.e[idx == i].mean() if (idx == i).sum() >= 10 else np.nan for i in range(len(edges) - 1)]
      ax.plot(edges[:-1] + 0.5, mb, ls, marker='o', lw=2, ms=6, color=PAL[k], mec=SURFACE,
              label=f'{model}, {arid}')
  ax.axhline(0, color=INK2, lw=1)
  ax.set_xlabel('Observed ET (mm/day, 1 mm bins, ≥10 records)')
  ax.set_ylabel('Mean residual, predicted − observed (mm/day)')
  ax.set_title('Held-out croplands: bias vs observed ET', loc='left', color=INK)
  ax.legend(frameon=False, fontsize=8, handlelength=3.5)
  ax = axes[1]
  style(ax)
  ax.axhline(0, color=INK2, lw=1)
  ax.plot(per_site.AI, per_site.mbe, 'o', ms=8, color=PAL[0], mec=SURFACE, label='EMBFIX')
  ax.plot(per_site.AI, per_site.mbe_gbm, 'o', ms=8, color=PAL[1], mec=SURFACE, label='GBM')
  ax.set_xlabel('Aridity index (P/PET)')
  ax.set_ylabel('Per-tower mean bias (mm/day)')
  ax.set_title(f'Per-tower bias ({len(per_site)} held-out cropland towers)', loc='left', color=INK)
  ax.legend(frameon=False, fontsize=8)
  fig.savefig(os.path.join(HERE, 'cropland_bias.png'), dpi=300, bbox_inches='tight', facecolor=SURFACE)
  plt.close(fig)
  return tab.round(3).to_string(index=False) + '\n' + notes + '\n\nper site\n' + per_site.round(3).to_string()


if __name__ == '__main__':
  st = stations()
  print('=== 1\n' + item1(st))
  print('\n=== 2\n' + item2())
  print('\n=== 4\n' + item4(st))
