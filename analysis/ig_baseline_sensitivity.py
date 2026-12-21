# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""IG baseline sensitivity: zero baseline (= train means, transformed space) vs
train-split medians, same EMBFIX member (s142), held-out towers (eval + test).

Compares per-tower group shares (same definitions as attribution_analysis.py),
their per-tower rank agreement, the Spearman correlation of each group's share
with AI (rangelands + forests), and the precipitation / soil-moisture lag
profiles. Outputs: ig_baseline_sensitivity.csv, ig_baseline_sensitivity.png.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import attribution_analysis as aa

TAG = 'embfix_s142'
OUT_CSV = os.path.join(aa.HERE, 'ig_baseline_sensitivity.csv')
OUT_PNG = os.path.join(aa.HERE, 'ig_baseline_sensitivity.png')
COL = {'mean': '#2a78d6', 'median': '#eb6834'}
LABEL = {'mean': 'Mean baseline (used)', 'median': 'Median baseline'}


def load(suffix):
  frames = [pd.read_parquet(os.path.join(aa.ATTR, f'ig_records_{TAG}_{s}{suffix}.parquet')) for s in ('eval', 'test')]
  d = pd.concat(frames, ignore_index=True)
  return d.drop(columns=[c for c in aa.META if c in d.columns and c not in aa.KEYS])


def main():
  st = pd.read_csv(aa.STATIONS, index_col=0).rename(columns={'Site ID': 'site_id', 'type': 'lu'}).set_index('site_id')
  imps = {'mean': aa.site_importance(load('')), 'median': aa.site_importance(load('_median'))}
  shares = {k: aa.group_shares(v) for k, v in imps.items()}
  a, b = shares['mean'], shares['median'].loc[shares['mean'].index]

  overall = pd.DataFrame({k: 100 * v.mean() for k, v in shares.items()})
  overall['change'] = overall['median'] - overall['mean']
  rank_rho = pd.Series({s: spearmanr(a.loc[s], b.loc[s])[0] for s in a.index})
  top_same = (a.idxmax(axis=1) == b.idxmax(axis=1)).mean()
  rf = st.loc[a.index, 'lu'].isin(['R', 'F'])
  ai = st.loc[a.index, 'AI']
  rows = []
  for g in aa.GROUP_ORDER:
    rho_a = spearmanr(ai[rf], a[g][rf])[0]
    rho_b = spearmanr(ai[rf], b[g][rf])[0]
    rows.append({'group': g, 'share_mean_%': overall.loc[g, 'mean'], 'share_median_%': overall.loc[g, 'median'],
                 'per_tower_share_r': np.corrcoef(a[g], b[g])[0, 1],
                 'rho_AI_mean': rho_a, 'rho_AI_median': rho_b, 'same_sign': np.sign(rho_a) == np.sign(rho_b)})
  tab = pd.DataFrame(rows)
  tab.to_csv(OUT_CSV, index=False)
  print(f'{len(a)} towers; per-tower Spearman of the 8 group shares: median {rank_rho.median():.3f}, '
        f'min {rank_rho.min():.3f} ({rank_rho.idxmin()}); top group identical at {100 * top_same:.0f}% of towers')
  print(tab.round(3).to_string(index=False))

  # figure: overall shares | per-tower share agreement | lag profiles
  fig, axes = plt.subplots(1, 4, figsize=(16, 4), facecolor=aa.SURFACE,
                           gridspec_kw={'width_ratios': [1.3, 1, 1, 1], 'wspace': 0.35})
  ax = axes[0]
  aa.style(ax, 'x')
  y = np.arange(len(aa.GROUP_ORDER))
  for k, off in (('mean', -0.18), ('median', 0.18)):
    ax.barh(y + off, overall.loc[aa.GROUP_ORDER, k], height=0.34, color=COL[k], label=LABEL[k])
  ax.set_yticks(y, aa.GROUP_ORDER)
  ax.invert_yaxis()
  ax.set_xlabel('Mean share of attribution (%)')
  ax.set_title('Group shares, 52 held-out towers', loc='left', color=aa.INK)
  ax.legend(frameon=False, fontsize=8)
  ax = axes[1]
  aa.style(ax, 'both')
  lim = [0, 100 * max(a.max().max(), b.max().max()) * 1.05]
  ax.plot(lim, lim, color=aa.INK2, lw=1)
  ax.plot(100 * a.values.ravel(), 100 * b.values.ravel(), 'o', ms=5, alpha=0.55, color=aa.INK2, mec='none')
  ax.set_xlim(lim); ax.set_ylim(lim)
  ax.set_xlabel('Share, mean baseline (%)')
  ax.set_ylabel('Share, median baseline (%)')
  ax.set_title('Per tower and group', loc='left', color=aa.INK)
  ax.text(0.03, 0.97, f'rank agreement per tower:\nmedian ρ = {rank_rho.median():.2f}', transform=ax.transAxes,
          va='top', fontsize=8, color=aa.INK2)
  for ax, (name, variables) in zip(axes[2:], (('Precipitation', ['precipitation']), ('Soil moisture', aa.SOILM))):
    aa.style(ax, 'both')
    for k in ('mean', 'median'):
      prof = aa.lag_profiles(imps[k], variables).mean()
      ax.plot(prof.index, 100 * prof.values, '-', lw=2, color=COL[k], label=LABEL[k])
    ax.set_title(f'{name}: lag profile', loc='left', color=aa.INK)
    ax.set_xlabel('Lag (days before the overpass)')
    ax.set_ylabel('Share of attribution (%)')
  axes[2].legend(frameon=False, fontsize=8)
  fig.text(0.5, -0.05, 'EMBFIX member s142, IG with two baselines in transformed space (train-split means = zero vector '
           'vs train-split medians). Per-tower panel: one point per tower and input group (52 x 8).', ha='center', fontsize=8, color=aa.INK2)
  fig.savefig(OUT_PNG, dpi=300, bbox_inches='tight', facecolor=aa.SURFACE)


if __name__ == '__main__':
  main()
