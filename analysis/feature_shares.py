# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Input-group attribution shares along aridity, transformer vs gradient boosting.

Main figure: rangelands and forests only (31 held-out towers), one panel per
input group, all panels on the same y-axis. Supplementary: all 52 towers with
croplands / wetlands. Spearman rho with AI (rangelands + forests) per model.
Attribution sources are options so the figure can be rebuilt from Expected
Gradients / interventional SHAP files:

  python feature_shares.py   # default: EG / interventional SHAP (as in the article); IG / TreeSHAP: --trf-prefix ig_records_embfix --gbm-prefix shap_records_gbm --tag ig

Outputs (DATA_ROOT/metrics/model_eval/results_main/): feature_shares_{tag}.csv,
feature_shares_{tag}.png, feature_shares_supp_{tag}.png.
"""
import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

import _paths as P
import attribution_analysis as aa

HERE = P.out_dir('results_main')
MODEL_COLOR = aa.MODEL_COLOR
LU_MARK = {'R': 'o', 'F': '^', 'C': 'v', 'W': 'P'}
LU_LABEL = {'R': 'rangeland', 'F': 'forest', 'C': 'cropland', 'W': 'wetland'}


def shares_for(prefixes):
  st = pd.read_csv(P.STATIONS, index_col=0).rename(columns={'Site ID': 'site_id', 'type': 'lu'}).set_index('site_id')
  out = {}
  for model, prefix in prefixes.items():
    sh = aa.group_shares(aa.site_importance(aa.load_model(prefix)))
    out[model] = sh.join(st[['lu', 'AI']])
  return out


def figure(shares, labels, keep_lu, fname, title):
  d0 = next(iter(shares.values()))
  sites = d0.index[d0.lu.isin(keep_lu)]
  ymax = max(100 * sh.loc[sites, aa.GROUP_ORDER].max().max() for sh in shares.values()) * 1.08
  fig, axes = plt.subplots(2, 4, figsize=(15, 6.8), facecolor=aa.SURFACE, sharex=True, sharey=True,
                           gridspec_kw={'hspace': 0.32, 'wspace': 0.08})
  rows = []
  for ax, g in zip(axes.flat, aa.GROUP_ORDER):
    aa.style(ax, 'both')
    for k, (model, sh) in enumerate(shares.items()):
      d = sh.loc[sites]
      for lu in keep_lu:
        e = d[d.lu == lu]
        ax.scatter(e.AI, 100 * e[g], s=34, marker=LU_MARK[lu], color=MODEL_COLOR[model], edgecolor=aa.SURFACE,
                   lw=0.8, zorder=3, label=f'{labels[model]}, {LU_LABEL[lu]}')
      rf = d.lu.isin(['R', 'F'])
      rho, p = spearmanr(d.AI[rf], d[g][rf])
      rows.append({'model': model, 'group': g, 'n_towers_RF': int(rf.sum()), 'spearman_AI_RF': rho, 'p': p,
                   'mean_share_%': 100 * d[g].mean()})
      ax.text(0.97, 0.95 - 0.1 * k, f'{labels[model].split(" (")[0]} ρ = {rho:+.2f}' + (' *' if p < 0.05 else ''),
              transform=ax.transAxes, ha='right', va='top', fontsize=8, color=aa.INK2,
              bbox=dict(facecolor=aa.SURFACE, edgecolor='none', alpha=0.85, pad=1.5), zorder=5)
    ax.set_title(g, loc='left', fontsize=9.5, color=aa.INK)
    ax.set_ylim(0, ymax)
  for ax in axes[1]:
    ax.set_xlabel('Aridity index (P/PET)')
  for ax in axes[:, 0]:
    ax.set_ylabel('Share of attribution (%)')
  h, l = axes[0, 0].get_legend_handles_labels()
  fig.legend(h, l, loc='lower center', ncol=min(len(l), 4), frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.05))
  fig.text(0.5, -0.09 if len(l) <= 4 else -0.12,
           f'{title}. Per tower: mean |attribution| per input, summed by group, as a share of the tower total '
           '(3-member mean). ρ = Spearman with AI over the rangeland and forest towers; * p < 0.05 (uncorrected).',
           ha='center', fontsize=8, color=aa.INK2)
  fig.savefig(os.path.join(HERE, fname), dpi=300, bbox_inches='tight', facecolor=aa.SURFACE)
  plt.close(fig)
  return pd.DataFrame(rows)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--trf-prefix', default='eg_records_embfix')
  ap.add_argument('--gbm-prefix', default='shapi_records_gbm')
  ap.add_argument('--tag', default='eg')
  a = ap.parse_args()
  shares = shares_for({'transformer': a.trf_prefix, 'gbm': a.gbm_prefix})
  method = {'ig': ('IG', 'TreeSHAP'), 'eg': ('EG', 'interventional SHAP')}.get(a.tag, (a.trf_prefix, a.gbm_prefix))
  labels = {'transformer': f'Transformer ({method[0]})', 'gbm': f'Gradient boosting ({method[1]})'}
  tab = figure(shares, labels, ['R', 'F'], f'feature_shares_{a.tag}.png',
               '31 held-out rangeland and forest towers')
  figure(shares, labels, ['R', 'F', 'C', 'W'], f'feature_shares_supp_{a.tag}.png',
         'All 52 held-out towers (croplands and wetlands included in the panels, not in ρ)')
  tab.to_csv(os.path.join(HERE, f'feature_shares_{a.tag}.csv'), index=False)
  print(tab.pivot(index='group', columns='model', values='spearman_AI_RF').round(2).to_string())
  print(tab.pivot(index='group', columns='model', values='mean_share_%').round(1).to_string())


if __name__ == '__main__':
  main()
