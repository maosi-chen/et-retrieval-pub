# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Per-tower NSE along aridity on the held-out towers (validation + test).

Main figure: transformer (EMBFIX ensemble), box plots per aridity group with
towers overlaid (coloured by ecosystem type) + NSE vs AI. Supplementary: the
same for gradient boosting, random forest, GRU, ridge and OpenET-SSEBop, and
the per-tower NSE difference (model - transformer). All products are evaluated
on the records all six have (mm/day; smearing-corrected for the data-driven
models). Towers with fewer than MIN_N records are excluded (listed).

Outputs (DATA_ROOT/metrics/model_eval/results_main/): nse_per_site.csv,
nse_by_group.csv, nse_aridity_spearman.csv (Spearman correlation of per-tower NSE with AI by ecosystem group,
95% tower-bootstrap interval, 2000 resamples, seed 0), nse_transformer.png, nse_models_supp.png, nse_diff_supp.png.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import _paths as P
import subgroup_analysis as sg

HERE = P.out_dir('results_main')
MIN_N = 20
PRODUCTS = ['transformer', 'gbm', 'rf', 'gru', 'ridge', 'ssebop']
LABEL = {'transformer': 'Transformer', 'gbm': 'Gradient boosting', 'rf': 'Random forest', 'gru': 'GRU',
         'ridge': 'Ridge', 'ssebop': 'OpenET-SSEBop'}
GROUPS = ['R AI<0.15', 'R 0.15-0.30', 'R AI>=0.30', 'F AI<0.65', 'F AI>=0.65', 'Croplands', 'Wetlands']
GROUP_LABEL = {'R AI<0.15': 'Rangeland\nAI < 0.15', 'R 0.15-0.30': 'Rangeland\n0.15-0.30',
               'R AI>=0.30': 'Rangeland\nAI >= 0.30', 'F AI<0.65': 'Forest\nAI < 0.65',
               'F AI>=0.65': 'Forest\nAI >= 0.65', 'Croplands': 'Croplands', 'Wetlands': 'Wetland /\nriparian'}
ECO = ['Grasslands', 'Shrublands', 'Evergreen Forests', 'Mixed Forests', 'Croplands', 'Wetland/Riparian']
ECO_COLOR = dict(zip(ECO, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300']))
ECO_MARK = dict(zip(ECO, ['o', 's', '^', 'D', 'v', 'P']))
SURFACE, INK, INK2, GRID = sg.SURFACE, sg.INK, sg.INK2, sg.GRID


def group(lu, ai):
  if lu == 'R':
    return 'R AI<0.15' if ai < 0.15 else ('R 0.15-0.30' if ai < 0.30 else 'R AI>=0.30')
  if lu == 'F':
    return 'F AI<0.65' if ai < 0.65 else 'F AI>=0.65'
  return {'C': 'Croplands', 'W': 'Wetlands'}[lu]


def aridity_spearman(d, n_boot=2000, seed=0):
  """Spearman rho of per-tower NSE with AI (included towers) for rangeland + forest (as in section 3.7), rangeland,
  forest, cropland, and all towers, with a 95% tower-bootstrap interval."""
  inc = d[d.included]
  rng = np.random.default_rng(seed)
  rows = []
  for grp, x in (('R+F', inc[inc.lu.isin(['R', 'F'])]), ('R', inc[inc.lu == 'R']), ('F', inc[inc.lu == 'F']),
                 ('C', inc[inc.lu == 'C']), ('all', inc)):
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    for p in PRODUCTS:
      rho, pval = spearmanr(x.AI, x[f'nse_{p}'])
      boot = [spearmanr(x.AI.values[i], x[f'nse_{p}'].values[i])[0] for i in idx]
      lo, hi = np.nanpercentile(boot, [2.5, 97.5])
      rows.append({'group': grp, 'product': p, 'n_towers': len(x), 'rho': rho, 'lo': lo, 'hi': hi, 'p_value': pval})
  return pd.DataFrame(rows)


def nse(obs, pred):
  obs, pred = np.asarray(obs, float), np.asarray(pred, float)
  return 1.0 - np.sum((pred - obs) ** 2) / np.sum((obs - obs.mean()) ** 2)


def per_site(rec, st):
  rows = []
  for site, g in rec.groupby('site_id'):
    r = {'site_id': site, 'split': g.split.iat[0], 'n': len(g), 'lu': st.lu[site], 'AI': st.AI[site],
         'eco': st['General classification'][site], 'group': group(st.lu[site], st.AI[site]),
         'obs_mean': g.y_true_mm.mean(), 'obs_sd': g.y_true_mm.std()}
    for p in PRODUCTS:
      r[f'nse_{p}'] = nse(g.y_true_mm, g[p])
    rows.append(r)
  d = pd.DataFrame(rows)
  d['included'] = d.n >= MIN_N
  return d


def style(ax):
  sg.style(ax, 'y')
  ax.spines['left'].set_visible(True)


SHORT = dict(zip(GROUPS, ['R1', 'R2', 'R3', 'F1', 'F2', 'C', 'W']))
SHORT_NOTE = ('R1/R2/R3 = rangelands AI < 0.15 / 0.15-0.30 / >= 0.30; F1/F2 = forests AI < 0.65 / >= 0.65; '
              'C = croplands; W = wetland/riparian; tower counts in brackets.')


def box_panel(ax, d, col, ylim, show_legend=False, ref0=True, compact=False):
  style(ax)
  if ref0:
    ax.axhline(0, color=INK2, lw=1, zorder=1)
  pos = {g: i + (0.6 if i >= 5 else 0) for i, g in enumerate(GROUPS)}
  for g in GROUPS:
    v = d.loc[d.group == g, col].dropna()
    if len(v) >= 3:
      ax.boxplot(v.clip(*ylim), positions=[pos[g]], widths=0.55, showfliers=False, patch_artist=True,
                 boxprops=dict(facecolor='#eceae5', edgecolor=INK2, lw=1), medianprops=dict(color=INK, lw=1.8),
                 whiskerprops=dict(color=INK2, lw=1), capprops=dict(color=INK2, lw=1), zorder=2)
    elif len(v):
      ax.plot([pos[g] - 0.25, pos[g] + 0.25], [v.median()] * 2, color=INK, lw=1.8, zorder=2)
  rng = np.random.default_rng(3)
  for eco in ECO:
    e = d[d.eco == eco]
    x = e.group.map(pos) + rng.uniform(-0.17, 0.17, len(e))
    y = e[col].clip(*ylim)
    ax.scatter(x, y, s=34, marker=ECO_MARK[eco], color=ECO_COLOR[eco], edgecolor=SURFACE, lw=0.8, zorder=3,
               label=eco if show_legend else None)
    span = ylim[1] - ylim[0]
    for xx in x[e[col] < ylim[0]]:
      ax.annotate('', xy=(xx, ylim[0]), xytext=(xx, ylim[0] + 0.08 * span),
                  arrowprops=dict(arrowstyle='->', color=INK2, lw=0.8))
    for xx in x[e[col] > ylim[1]]:
      ax.annotate('', xy=(xx, ylim[1]), xytext=(xx, ylim[1] - 0.08 * span),
                  arrowprops=dict(arrowstyle='->', color=INK2, lw=0.8))
  ax.axvline(4.8, color=GRID, lw=1.2)
  n = d.groupby('group').size()
  if compact:
    ax.set_xticks([pos[g] for g in GROUPS], [f'{SHORT[g]}\n({int(n.get(g, 0))})' for g in GROUPS], fontsize=8)
  else:
    ax.set_xticks([pos[g] for g in GROUPS], [f'{GROUP_LABEL[g]}\n({int(n.get(g, 0))})' for g in GROUPS],
                  fontsize=7.5)
  ax.set_ylim(*ylim)
  ax.set_xlim(-0.6, pos[GROUPS[-1]] + 0.6)


def main_figure(d):
  inc = d[d.included]
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8), facecolor=SURFACE,
                                 gridspec_kw={'width_ratios': [1.55, 1], 'wspace': 0.18})
  ylim = (-1.0, 1.0)
  box_panel(ax1, inc, 'nse_transformer', ylim, show_legend=True)
  ax1.set_ylabel('NSE per tower')
  ax1.set_title('Transformer: NSE by aridity group', loc='left', color=INK)
  style(ax2)
  ax2.axhline(0, color=INK2, lw=1)
  for eco in ECO:
    e = inc[inc.eco == eco]
    ax2.scatter(e.AI, e.nse_transformer.clip(*ylim), s=34, marker=ECO_MARK[eco], color=ECO_COLOR[eco],
                edgecolor=SURFACE, lw=0.8, zorder=3)
  ax2.set_ylim(*ylim)
  ax2.set_xlabel('Aridity index (P/PET)')
  ax2.set_title('NSE vs aridity index', loc='left', color=INK)
  ax2.grid(axis='x', color=GRID, lw=0.8)
  h, l = ax1.get_legend_handles_labels()
  fig.legend(h, l, loc='lower center', ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
  exc = d[~d.included]
  low = inc[inc.nse_transformer < ylim[0]]
  fig.text(0.5, -0.12, f'{len(inc)} held-out towers with >= {MIN_N} records (validation + test; tower counts in brackets); '
           f'records where all six products exist; mm/day. Excluded (< {MIN_N} records): '
           + ', '.join(f'{r.site_id} ({r.n})' for _, r in exc.iterrows())
           + ('. Below the axis (arrows): ' + ', '.join(f'{r.site_id} ({r.nse_transformer:.2f})' for _, r in low.iterrows())
              if len(low) else '') + '.', ha='center', fontsize=7.5, color=INK2, wrap=True)
  fig.savefig(os.path.join(HERE, 'nse_transformer.png'), dpi=300, bbox_inches='tight', facecolor=SURFACE)
  plt.close(fig)


def supp_models(d):
  inc = d[d.included]
  fig, axes = plt.subplots(2, 3, figsize=(16, 8.4), facecolor=SURFACE, sharey=True,
                           gridspec_kw={'hspace': 0.55, 'wspace': 0.08})
  ylim = (-1.0, 1.0)
  for ax, p in zip(axes.flat, PRODUCTS):
    box_panel(ax, inc, f'nse_{p}', ylim, show_legend=(p == 'transformer'), compact=True)
    med = inc[f'nse_{p}'].median()
    ax.set_title(f'{LABEL[p]} (median NSE {med:.2f})', loc='left', color=INK)
  for ax in axes[:, 0]:
    ax.set_ylabel('NSE per tower')
  h, l = axes[0, 0].get_legend_handles_labels()
  fig.legend(h, l, loc='lower center', ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.02))
  fig.text(0.5, -0.05, f'{len(inc)} held-out towers (>= {MIN_N} records), records where all six products exist; values below -1 '
           'are drawn at the axis with an arrow. ' + SHORT_NOTE, ha='center', fontsize=8, color=INK2)
  fig.savefig(os.path.join(HERE, 'nse_models_supp.png'), dpi=300, bbox_inches='tight', facecolor=SURFACE)
  plt.close(fig)


def supp_diff(d):
  inc = d[d.included].copy()
  others = [p for p in PRODUCTS if p != 'transformer']
  fig, axes = plt.subplots(1, 5, figsize=(18, 4.4), facecolor=SURFACE, sharey=True, gridspec_kw={'wspace': 0.06})
  ylim = (-1.0, 1.0)
  for ax, p in zip(axes, others):
    inc[f'd_{p}'] = inc[f'nse_{p}'] - inc.nse_transformer
    box_panel(ax, inc, f'd_{p}', ylim, show_legend=(p == 'gbm'), compact=True)
    ax.set_title(f'{LABEL[p]} - transformer', loc='left', color=INK, fontsize=9.5)
  axes[0].set_ylabel('NSE difference (positive = model better)')
  h, l = axes[0].get_legend_handles_labels()
  fig.legend(h, l, loc='lower center', ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.1))
  fig.text(0.5, -0.16, 'Per-tower NSE of each product minus the transformer\'s, same towers and records; values beyond '
           '+-1 drawn at the axis with an arrow. ' + SHORT_NOTE, ha='center', fontsize=8, color=INK2)
  fig.savefig(os.path.join(HERE, 'nse_diff_supp.png'), dpi=300, bbox_inches='tight', facecolor=SURFACE)
  plt.close(fig)


if __name__ == '__main__':
  st = sg.stations()
  rec = sg.benchmark_records()
  d = per_site(rec, st)
  d.to_csv(os.path.join(HERE, 'nse_per_site.csv'), index=False)
  inc = d[d.included]
  rows = []
  for g in GROUPS + ['All']:
    x = inc if g == 'All' else inc[inc.group == g]
    rows.append({'group': g, 'n_towers': len(x), **{f'median_nse_{p}': x[f'nse_{p}'].median() for p in PRODUCTS}})
  tab = pd.DataFrame(rows)
  tab.to_csv(os.path.join(HERE, 'nse_by_group.csv'), index=False)
  aridity_spearman(d).to_csv(os.path.join(HERE, 'nse_aridity_spearman.csv'), index=False)
  print('excluded (<%d records):' % MIN_N, d.loc[~d.included, ['site_id', 'n']].values.tolist())
  print(tab.round(3).to_string(index=False))
  main_figure(d)
  supp_models(d)
  supp_diff(d)
  print('outputs in', HERE)
