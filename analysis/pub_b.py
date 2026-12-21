# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Publication figures, group B: benchmark, uncertainty, ablations (main text) and
four Supporting Information figures. Uses pubstyle (print size, no titles or
footnotes in the image, captions written to figures_pub/captions_b.md).

Inputs are existing CSV outputs under metrics/model_eval/ (and the SSEBop and
station tables under data/); only FS_monthly_rmse recomputes from record tables
(via aridity_analysis.load_records).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _paths as P
import pubstyle as ps

ps.use()
EV = P.EVAL_DIR
CAP = 'captions_b.md'
STAT = pd.read_csv(P.STATIONS, index_col=0).rename(columns={'Site ID': 'site_id'})


def sig(lo, hi):
  return (lo > 0) or (hi < 0)


# ==============================================================================
# F03 benchmark
# ==============================================================================
def f03_benchmark():
  b = pd.read_csv(os.path.join(EV, 'baselines_summary', 'baselines_summary.csv'))
  name = {'EMBFIX (transformer)': 'transformer', 'Gradient boosting': 'gbm', 'Random forest': 'rf',
          'GRU': 'gru', 'Ridge (linear)': 'ridge'}
  b['prod'] = b.model.map(name)
  b['split'] = b.split.replace({'pooled eval+test': 'pooled'})
  sse = pd.read_csv(P.pinned(os.path.join(P.DATA, 'openet_benchmark', 'benchmark_metrics_embfix_ens_20261029.csv')))
  sse = sse[(sse.lut_split == 'All') & (sse['product'] == 'ssebop')]

  fig, axes = plt.subplots(1, 2, figsize=(ps.FULL_W, 2.9), gridspec_kw={'width_ratios': [1, 1.05], 'wspace': 0.55})
  # (a) delta MSE vs transformer
  ax = axes[0]
  ps.style_axes(ax, grid='x', left_spine=False)
  comps = ['gbm', 'rf', 'gru', 'ridge']
  offs = {'eval': -0.24, 'test': 0.0, 'pooled': 0.24}
  ax.axvline(0, color=ps.INK2, lw=0.7, zorder=1)
  for i, pr in enumerate(comps):
    for sp in ('eval', 'test', 'pooled'):
      r = b[(b['prod'] == pr) & (b.split == sp)].iloc[0]
      c = ps.SPLIT_COLOR[sp]
      ax.plot([r.delta_lo, r.delta_hi], [i + offs[sp]] * 2, color=c, lw=1.2, solid_capstyle='round', zorder=2)
      ax.plot(r.delta_mse_vs_embfix, i + offs[sp], 'o', ms=4, color=c, mec='white', mew=0.6, zorder=3)
  ax.set_yticks(range(len(comps)), [ps.PRODUCT_LABEL[p] for p in comps])
  ax.tick_params(axis='y', length=0)
  ax.set_ylim(len(comps) - 0.5, -0.5)
  ax.set_xlabel('Difference in MSE vs transformer\n(transformed ET; positive = transformer better)')
  ps.panel_letter(ax, 'a', x=-0.5)
  # (b) RMSE mm/day
  ax = axes[1]
  ps.style_axes(ax, grid='x', left_spine=False)
  prods = ['transformer', 'gbm', 'rf', 'gru', 'ridge', 'ssebop']
  o2 = {'eval': -0.15, 'test': 0.15}
  for i, pr in enumerate(prods):
    for sp in ('eval', 'test'):
      if pr == 'ssebop':
        r = sse[sse.tvt_split == sp].iloc[0]
        x, lo, hi = r.rmse, r.rmse_lo, r.rmse_hi
      else:
        r = b[(b['prod'] == pr) & (b.split == sp)].iloc[0]
        x, lo, hi = r.rmse_mm, r.rmse_mm_lo, r.rmse_mm_hi
      c = ps.SPLIT_COLOR[sp]
      ax.plot([lo, hi], [i + o2[sp]] * 2, color=c, lw=1.2, solid_capstyle='round', zorder=2)
      hollow = pr in ps.PRODUCT_HOLLOW
      ax.plot(x, i + o2[sp], 'o', ms=4, mfc='white' if hollow else c, mec=c if hollow else 'white',
              mew=0.9 if hollow else 0.6, zorder=3)
      ax.text(hi + 0.015, i + o2[sp], f'{x:.2f}', va='center', fontsize=6, color=ps.INK2)
  ax.axhline(len(prods) - 1.5, color=ps.GRID, lw=0.6)
  ax.set_yticks(range(len(prods)), [ps.PRODUCT_LABEL[p] for p in prods])
  ax.tick_params(axis='y', length=0)
  ax.set_ylim(len(prods) - 0.5, -0.5)
  ax.set_xlim(0.6, 1.72)
  ax.set_xlabel('RMSE (mm day$^{-1}$)')
  ps.panel_letter(ax, 'b', x=-0.42)
  hs = [plt.Line2D([], [], marker='o', ms=4, lw=1.2, color=ps.SPLIT_COLOR[s], mec='white', label=ps.SPLIT_LABEL[s])
        for s in ('eval', 'test', 'pooled')]
  fig.legend(handles=hs, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.17))
  ps.save(fig, 'F03_benchmark')
  ps.add_caption('F03_benchmark', (
    'Benchmark of the transformer against data-driven baselines and OpenET-SSEBop at towers unseen in training. '
    '(a) Paired site-and-run bootstrap difference in mean squared error (MSE, transformed ET) of each baseline minus '
    'the transformer, with 95% confidence intervals, for the validation (29 towers), test (23 towers) and pooled '
    '(52 towers) sets; positive values mean the transformer is better. (b) Root mean square error (RMSE, mm/day, '
    'smearing-corrected for the data-driven models) with 95% site-bootstrap confidence intervals for the validation '
    'and test sets; values are printed next to each interval. All data-driven models were trained on the same 108 '
    'towers and inputs and are 3-seed ensembles (ridge: one deterministic fit). OpenET-SSEBop (hollow markers) is a '
    'process-based model that is not trained on towers; it is evaluated on the records for which it returned a '
    'value (98.6% of validation and 98.9% of test records).'), file=CAP)


# ==============================================================================
# F04 uncertainty
# ==============================================================================
def f04_uncertainty():
  c = pd.read_csv(os.path.join(EV, 'subgroups', 'coverage_by_subgroup.csv'))
  c = c[(c.model == 'transformer') & (c.level == 0.9)]
  dims = [('Land use', ['Croplands', 'Grasslands', 'Shrublands', 'Forests', 'Wetland/Riparian'],
           {'Wetland/Riparian': 'Wetlands'}),
          ('Aridity', ['R AI<0.15', 'R 0.15-0.30', 'R AI>=0.30', 'F AI<0.65', 'F AI>=0.65',
                       'Croplands', 'Wetlands'],
           {'R AI<0.15': 'Rangeland AI < 0.15', 'R 0.15-0.30': 'Rangeland 0.15-0.30',
            'R AI>=0.30': 'Rangeland AI ≥ 0.30',
            'F AI<0.65': 'Forest AI < 0.65', 'F AI>=0.65': 'Forest AI ≥ 0.65'}),
          ('Observed ET', ['<1 mm/day', '1-3 mm/day', '3-5 mm/day', '>5 mm/day'],
           {'<1 mm/day': '< 1 mm day$^{-1}$', '1-3 mm/day': '1–3 mm day$^{-1}$', '3-5 mm/day': '3–5 mm day$^{-1}$',
            '>5 mm/day': '> 5 mm day$^{-1}$'}),
          ('Season', ['DJF', 'MAM', 'JJA', 'SON'], {})]
  fig, axes = plt.subplots(2, 2, figsize=(ps.FULL_W, 5.0), gridspec_kw={'wspace': 0.75, 'hspace': 0.45,
                                                                        'height_ratios': [1.6, 1.0]})
  axes = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]
  for k, (ax, (dim, groups, rename)) in enumerate(zip(axes, dims)):
    ps.style_axes(ax, grid='x', left_spine=False)
    ax.axvline(0.9, color=ps.INK2, lw=0.7, ls='--', zorder=1)
    for sp, off in (('eval', -0.16), ('test', 0.16)):
      for i, g in enumerate(groups):
        r = c[(c.split == sp) & (c.dimension == dim) & (c.group == g)]
        if r.empty:
          continue
        r = r.iloc[0]
        col = ps.SPLIT_COLOR[sp]
        if r.n_sites >= 3:
          ax.plot([r.lo, r.hi], [i + off] * 2, color=col, lw=1.2, solid_capstyle='round', zorder=2)
          ax.plot(r.coverage, i + off, 'o', ms=4, color=col, mec='white', mew=0.6, zorder=3)
        else:   # 1-2 towers: no meaningful interval
          ax.plot(r.coverage, i + off, 'o', ms=4, mfc='white', mec=col, mew=0.9, zorder=3)
    ns = c[c.dimension == dim].groupby('group').n_sites.sum()
    ax.set_yticks(range(len(groups)), [f'{rename.get(g, g)} ({int(ns.get(g, 0))})' for g in groups])
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.set_xlim(0.5, 1.03)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel('Coverage of 90% prediction intervals')
    ax.set_title(dim, loc='left', color=ps.INK)
    ps.panel_letter(ax, 'abcd'[k], x=-0.02, y=1.08)
  hs = [plt.Line2D([], [], marker='o', ms=4, lw=1.2, color=ps.SPLIT_COLOR['eval'], mec='white',
                   label='Validation (leave-one-site-out recalibration)'),
        plt.Line2D([], [], marker='o', ms=4, lw=1.2, color=ps.SPLIT_COLOR['test'], mec='white',
                   label='Test (calibrated on validation)')]
  fig.legend(handles=hs, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.03))
  ps.save(fig, 'F04_uncertainty')
  ps.add_caption('F04_uncertainty', (
    'Coverage of the transformer 90% split-conformal prediction intervals at held-out towers, by (a) land use, '
    '(b) aridity group, (c) observed evapotranspiration (ET) and (d) season. Test intervals are calibrated on the '
    'validation residuals (out of sample); validation intervals are recalibrated leaving each tower out. Points are '
    'record-level coverage with 95% tower-bootstrap confidence intervals; hollow points mark groups with only one or '
    'two towers in that split, for which no interval is shown. The dashed line is the nominal coverage (0.90). '
    'Numbers in brackets are towers in validation and test combined. Aridity groups: rangelands (grasslands and '
    'shrublands) and forests by aridity index (AI = P/PET) bins; croplands and wetlands are not binned. Overall '
    'coverage is 0.898 (validation) and 0.912 (test).'), file=CAP)


# ==============================================================================
# F08 ablations
# ==============================================================================
ABL_GROUPS = [
  ('Look-back window (weather removed beyond day k)',
   [('W21', 'k = 21'), ('W14', 'k = 14'), ('W7', 'k = 7'), ('W3', 'k = 3'), ('W1', 'k = 1'), ('W0', 'k = 0 (day 0 only)'),
    ('W0_SM', 'k = 0, no soil moisture')]),
  ('Look-back with matched training objective (vs control)',
   [('W3_tdl3_vs_FULL_tdl3', 'k = 3, TDL to day 3'), ('W1_tdl1_vs_FULL_tdl1', 'k = 1, TDL to day 1'),
    ('W0_noTDL_vs_noTDL', 'k = 0, no TDL')]),
  ('Input groups removed',
   [('LST', 'Landsat surface temperature'), ('AE', 'AlphaEarth embeddings'), ('SM', 'Soil moisture (3 layers)'),
    ('S', 'Soil properties'), ('S_SM', 'Soil properties + soil moisture'), ('L', 'Day-0 Landsat observation'),
    ('S_SM_W', 'Soil, soil moisture and all weather')]),
  ('Transformer components',
   [('noCGF', 'No context gating'), ('noLMM', 'No manifold mixup'), ('LMMstrong', 'Stronger mixup'),
    ('noTDL', 'No temporal-derivative loss'), ('FULL_tdl3_vs_FULL', 'TDL restricted to days 0-3'),
    ('FULL_tdl1_vs_FULL', 'TDL restricted to days 0-1'), ('L2loss', 'Squared-error loss'),
    ('noSTRAT', 'No land use balancing'), ('noSiteReg', 'No site-constant input regularization')]),
]


def f08_ablations():
  t = pd.read_csv(os.path.join(EV, 'ablations', 'ablation_bootstrap.csv'))
  g = pd.read_csv(os.path.join(EV, 'ablations', 'ablation_bootstrap_gbm.csv'))
  rv = pd.read_csv(os.path.join(EV, 'ablations', 'ablation_bootstrap_review.csv'))
  rv = rv[rv.config.isin(['W0_SM', 'W3_tdl3_vs_FULL_tdl3', 'W1_tdl1_vs_FULL_tdl1', 'W0_noTDL_vs_noTDL', 'gbm_W0_SM',
                              'FULL_tdl3_vs_FULL', 'FULL_tdl1_vs_FULL', 'L2loss', 'noSTRAT',
                              'noSiteReg'])]
  t = pd.concat([t, rv[~rv.config.str.startswith('gbm_')]])
  g = pd.concat([g, rv[rv.config.str.startswith('gbm_')]])
  t = t[t.split == 'pooled'].set_index('config')
  g = g[g.split == 'pooled'].assign(config=lambda d: d.config.str.replace('gbm_', '', n=1)).set_index('config')
  rows, heads, y = [], [], 0.0
  for title, items in ABL_GROUPS:
    heads.append((y, title))
    y += 1
    for cfg, lab in items:
      rows.append((y, cfg, lab))
      y += 1
    y += 0.3
  fig, ax = plt.subplots(figsize=(ps.FULL_W - 0.3, 0.205 * y + 0.6))
  ps.style_axes(ax, grid='x', left_spine=False)
  ax.axvline(0, color=ps.INK2, lw=0.7, zorder=1)
  pc_t, pc_g = 0.114, 0.128   # data x of the percentage columns (inside the axes)
  for yy, cfg, lab in rows:
    for model, df, off, mk in (('transformer', t, -0.17, 'o'), ('gbm', g, 0.17, 's')):
      if cfg not in df.index:
        continue
      r = df.loc[cfg]
      c = ps.PRODUCT_COLOR[model]
      s = sig(r.lo, r.hi)
      ax.plot([r.lo, r.hi], [yy + off] * 2, color=c, lw=1.2 if s else 0.8, alpha=1 if s else 0.55,
              solid_capstyle='round', zorder=2)
      ax.plot(r.delta, yy + off, mk, ms=4, mfc=c if s else 'white', mec=c, mew=0.9, zorder=3)
      pct = 100 * r.delta / r.mse_b
      ax.text(pc_t if model == 'transformer' else pc_g, yy, f'{pct:+.0f}%', va='center', ha='center',
              fontsize=6, color=ps.INK if s else ps.INK2, fontweight='bold' if s else 'normal')
  ax.set_yticks([r[0] for r in rows], [r[2] for r in rows])
  ax.tick_params(axis='y', length=0)
  for yy, title in heads:
    ax.text(-0.044, yy, title, ha='left', va='center', fontsize=7, fontweight='bold', color=ps.INK, zorder=4,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.6))
  ax.text(pc_t, -0.9, 'Trf.', fontsize=6, color=ps.INK2, va='center', ha='center')
  ax.text(pc_g, -0.9, 'GB', fontsize=6, color=ps.INK2, va='center', ha='center')
  ax.axvspan(0.108, 0.136, color='#f4f3f0', lw=0, zorder=0)
  ax.set_xlim(-0.045, 0.136)
  ax.set_xticks([-0.04, -0.02, 0, 0.02, 0.04, 0.06, 0.08, 0.10])
  ax.set_ylim(y - 0.3, -1.4)
  ax.set_xlabel('Difference in MSE vs the same model retrained with all inputs\n(transformed ET, pooled validation + test)')
  hs = [plt.Line2D([], [], marker='o', ms=4, lw=1.2, color=ps.PRODUCT_COLOR['transformer'], label='Transformer'),
        plt.Line2D([], [], marker='s', ms=4, lw=1.2, color=ps.PRODUCT_COLOR['gbm'], label='Gradient boosting'),
        plt.Line2D([], [], marker='o', ms=4, lw=0.8, color=ps.INK2, mfc='white', alpha=0.7,
                   label='Confidence interval includes 0')]
  fig.legend(handles=hs, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.045))
  ps.save(fig, 'F08_ablations')
  ps.add_caption('F08_ablations', (
    'Ablation experiments: change in accuracy when the transformer and gradient boosting are retrained without '
    'groups of inputs or, for the transformer, without model components. Points are the paired site-and-run '
    'bootstrap difference in mean squared error (MSE, transformed ET) between the ablated model and the same model '
    'retrained with all inputs (3-seed ensembles each), pooled over the 52 validation and test towers, with 95% '
    'confidence intervals; positive values mean the removed information was needed. Filled markers and bold '
    'percentages (change relative to the full model\'s pooled MSE; Trf. = transformer, GB = gradient boosting) mark '
    'intervals that exclude zero. Look-back windows remove all 14 meteorological and soil-moisture variables beyond '
    'day k before the Landsat overpass; day-of-year inputs are kept. The day-0 Landsat observation comprises the six '
    'reflectance bands, surface temperature and three vegetation indices. Removed inputs were replaced by their '
    'training-split mean. Control runs (each full model retrained in the same way vs the original) differ by '
    '-0.002 [-0.013, 0.007] (transformer) and 0.000 [-0.005, 0.006] (gradient boosting).'), file=CAP)


# ==============================================================================
# FS benchmark by land use
# ==============================================================================
def fs_benchmark_land_use():
  b = pd.read_csv(os.path.join(EV, 'subgroups', 'benchmark_by_land_use.csv'))
  b = b[b.split == 'pooled']
  classes = ['Croplands', 'Grasslands', 'Shrublands', 'Forests', 'Wetland/Riparian', 'All']
  comps = ['gbm', 'rf', 'gru', 'ridge', 'ssebop']
  fig, axes = plt.subplots(2, 3, figsize=(ps.FULL_W - 0.3, 4.4), sharex=True, gridspec_kw={'wspace': 0.12, 'hspace': 0.4})
  for k, (ax, cl) in enumerate(zip(axes.flat, classes)):
    ps.style_axes(ax, grid='x', left_spine=False)
    ax.axvline(0, color=ps.INK2, lw=0.7, zorder=1)
    d = b[b['class'] == cl]
    tr = d[d.model == 'transformer'].iloc[0]
    for i, m in enumerate(comps):
      r = d[d.model == m].iloc[0]
      c = ps.PRODUCT_COLOR[m]
      hollow = m in ps.PRODUCT_HOLLOW
      ax.plot([r.d_lo, r.d_hi], [i, i], color=c, lw=1.2, solid_capstyle='round', zorder=2)
      ax.plot(r.d_rmse, i, ps.PRODUCT_MARKER[m], ms=4, mfc='white' if hollow else c, mec=c, mew=0.9, zorder=3)
    ax.set_yticks(range(len(comps)), [ps.PRODUCT_LABEL[m] for m in comps] if k % 3 == 0 else [])
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(len(comps) - 0.5, -1.4)   # blank top row for the transformer RMSE note
    lab = 'Wetlands' if cl == 'Wetland/Riparian' else ('All land uses' if cl == 'All' else cl)
    ax.set_title(f'{lab} ({int(tr.n_sites)} stations)', loc='left', color=ps.INK)
    ax.text(0.98, 0.98, f'transformer RMSE\n{tr.rmse:.2f} mm day$^{{-1}}$', transform=ax.transAxes, ha='right', va='top',
            fontsize=6, color=ps.INK2)
    ps.panel_letter(ax, 'abcdef'[k], y=1.04)
  fig.supxlabel('RMSE minus transformer RMSE (mm day$^{-1}$)', fontsize=7, color=ps.INK2, y=0.02)
  ps.save(fig, 'FS_benchmark_land_use')
  ps.add_caption('FS_benchmark_land_use', (
    'Benchmark by land use at the 52 held-out towers (validation and test pooled): difference in RMSE (mm/day) of '
    'each product minus the transformer, with 95% tower-bootstrap confidence intervals of the paired difference, for '
    '(a) croplands, (b) grasslands, (c) shrublands, (d) forests, (e) wetlands and (f) all land uses. Positive values '
    'mean the transformer is better. The transformer RMSE of each group is given in the upper right of each panel. Evaluated on '
    'the 3,296 records (98.7%) for which all six products have a value; data-driven models are smearing-corrected '
    '3-seed ensembles (ridge: one fit); OpenET-SSEBop (hollow) is not trained on towers.'), file=CAP)


# ==============================================================================
# FS SSEBop vs aridity at all towers
# ==============================================================================
def fs_ssebop_aridity():
  by = pd.read_csv(os.path.join(P.DATA, 'openet_benchmark', 'ssebop_vs_tower_by_site.csv'))
  d = by.merge(STAT[['site_id', 'AI', 'General classification']], on='site_id', how='inner')
  d['eco'] = d['General classification'].map(ps.ECO_FROM_CLASS)
  fig, axes = plt.subplots(1, 3, figsize=(ps.FULL_W, 2.4), gridspec_kw={'wspace': 0.42})
  for k, (ax, col, lab) in enumerate(zip(axes, ('rmse', 'bias', 'share_zero'),
                                         ('RMSE (mm day$^{-1}$)', 'Bias, SSEBop minus observed (mm day$^{-1}$)',
                                          'Share of records with ET = 0'))):
    ps.style_axes(ax)
    if col == 'bias':
      ax.axhline(0, color=ps.INK2, lw=0.7)
    for eco in ps.ECO_COLOR:
      g = d[d.eco == eco]
      held = g.split != 'train'
      kw = dict(ls='', marker=ps.ECO_MARKER[eco], ms=3.5, mew=0.7)
      ax.plot(g.AI[~held], g[col][~held], color=ps.ECO_COLOR[eco], mec='white', **kw,
              label=f'{eco} ({len(g)})')
      ax.plot(g.AI[held], g[col][held], mfc='white', mec=ps.ECO_COLOR[eco], color=ps.ECO_COLOR[eco], **kw)
    ax.set_xlabel('Aridity index (P/PET)')
    ax.set_ylabel(lab)
    ps.panel_letter(ax, 'abc'[k], x=-0.18)
  h, l = axes[0].get_legend_handles_labels()
  fig.legend(h, l, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.17))
  ps.save(fig, 'FS_ssebop_aridity')
  ps.add_caption('FS_ssebop_aridity', (
    'OpenET-SSEBop evaluated against tower ET at all %d towers as a function of the aridity index (AI = P/PET): '
    '(a) RMSE, (b) mean bias (SSEBop minus tower) and (c) share of records for which SSEBop returns zero ET. One point '
    'per tower; marker shape and colour give the ecosystem (number of towers in brackets); hollow markers are towers '
    'held out from the data-driven models (validation and test), filled markers their training towers, a distinction '
    'that is irrelevant for SSEBop, which is not trained on towers. Records with a valid SSEBop value only.'
    % len(d)), file=CAP)


# ==============================================================================
# FS monthly RMSE
# ==============================================================================
def fs_monthly_rmse():
  import aridity_analysis as aa
  ps.use()
  st = aa.load_stations()
  rec = aa.load_records().merge(st[['site_id', 'lu']], on='site_id', how='left')
  ps.use()
  lus = [('R', 'Rangelands'), ('F', 'Forests'), ('C', 'Croplands'), ('W', 'Wetlands')]
  fig = plt.figure(figsize=(ps.FULL_W, 2.9))
  gs = fig.add_gridspec(2, 4, height_ratios=[4, 1], hspace=0.08, wspace=0.12)
  prods = ['transformer', 'gbm', 'ssebop']
  for k, (lu, name) in enumerate(lus):
    d = rec[rec.lu == lu]
    ax = fig.add_subplot(gs[0, k])
    axn = fig.add_subplot(gs[1, k], sharex=ax)
    ps.style_axes(ax)
    for p in prods:
      m = d.groupby('month').apply(lambda g: float(np.sqrt(np.mean((g[p] - g.y_true_mm) ** 2))))
      hollow = p in ps.PRODUCT_HOLLOW
      c = ps.PRODUCT_COLOR[p]
      ax.plot(m.index, m.values, '-', marker=ps.PRODUCT_MARKER[p], ms=3, lw=1.0, color=c,
              mfc='white' if hollow else c, mec=c, mew=0.7, label=ps.PRODUCT_LABEL[p])
    n = d.groupby('month').size().reindex(range(1, 13), fill_value=0)
    ps.style_axes(axn, grid=False)
    axn.bar(n.index, n.values, width=0.7, color='#bdbbb5')
    axn.set_xticks(range(1, 13), list('JFMAMJJASOND'))
    plt.setp(ax.get_xticklabels(), visible=False)
    ax.set_ylim(0, 3.0)
    axn.set_ylim(0, rec.groupby(['lu', 'month']).size().max() * 1.1)
    if k == 0:
      ax.set_ylabel('RMSE (mm day$^{-1}$)')
      axn.set_ylabel('Records')
    else:
      ax.set_yticklabels([])
      axn.set_yticklabels([])
    ax.set_title(f'{name} ({d.site_id.nunique()} stations)', loc='left', color=ps.INK)
    ps.panel_letter(ax, 'abcd'[k], y=1.07)
  h, l = fig.axes[0].get_legend_handles_labels()
  fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.07))
  ps.save(fig, 'FS_monthly_rmse')
  ps.add_caption('FS_monthly_rmse', (
    'Monthly RMSE (mm/day) of the transformer, gradient boosting and OpenET-SSEBop at the held-out towers for '
    '(a) rangelands, (b) forests, (c) croplands and (d) wetlands, on the records for which all products have a value. '
    'Bars below each panel give the number of records per month. Rangelands are grasslands and shrublands; forests '
    'are evergreen and mixed forests.'), file=CAP)


# ==============================================================================
# FS cropland bias
# ==============================================================================
def fs_cropland_bias():
  t = pd.read_csv(os.path.join(EV, 'manuscript_checks', 'cropland_bias_table.csv'))
  s = pd.read_csv(os.path.join(EV, 'manuscript_checks', 'cropland_bias_by_site.csv'))
  t['model'] = t.model.map({'EMBFIX': 'transformer', 'GBM': 'gbm'})
  subsets = [('all croplands', 'All records'), ('obs<=5', 'Observed ET <= 5'), ('obs>5', 'Observed ET > 5'),
             ('AI<0.3 & obs>5', 'ET > 5, AI < 0.3'), ('AI>=0.3 & obs>5', 'ET > 5, AI >= 0.3')]
  fig, axes = plt.subplots(1, 2, figsize=(ps.FULL_W, 2.5), gridspec_kw={'width_ratios': [1, 1.1], 'wspace': 0.5})
  ax = axes[0]
  ps.style_axes(ax, grid='x', left_spine=False)
  ax.axvline(0, color=ps.INK2, lw=0.7)
  for i, (key, lab) in enumerate(subsets):
    for m, off in (('transformer', -0.18), ('gbm', 0.18)):
      r = t[(t.model == m) & (t.subset == key)].iloc[0]
      ax.barh(i + off, r.mbe, height=0.32, color=ps.PRODUCT_COLOR[m], edgecolor='white', lw=0.5,
              label=ps.PRODUCT_LABEL[m] if i == 0 else None)
  cnt = t[t.model == 'transformer'].set_index('subset')
  ax.set_yticks(range(len(subsets)), [f'{lab}\n({int(cnt.loc[key, "n_records"])} records, '
                                      f'{int(cnt.loc[key, "n_sites"])} stations)' for key, lab in subsets])
  ax.tick_params(axis='y', length=0)
  ax.set_ylim(len(subsets) - 0.5, -0.5)
  ax.set_xlabel('Mean bias, model minus observed (mm day$^{-1}$)')
  ax.legend(frameon=False, loc='upper left')
  ps.panel_letter(ax, 'a', x=-0.55)
  ax = axes[1]
  ps.style_axes(ax)
  ax.axhline(0, color=ps.INK2, lw=0.7)
  for m, col, mk in (('transformer', 'mbe', 'o'), ('gbm', 'mbe_gbm', 's')):
    ax.scatter(s.AI, s[col], s=8 + 40 * s.share_obs_gt5, marker=mk, color=ps.PRODUCT_COLOR[m], edgecolor='white',
               lw=0.4, alpha=0.9, label=ps.PRODUCT_LABEL[m], zorder=3)
  ax.set_xlabel('Aridity index (P/PET)')
  ax.set_ylabel('Mean bias per station (mm day$^{-1}$)')
  ax.legend(frameon=False, loc='lower right')
  ps.panel_letter(ax, 'b', x=-0.16)
  ps.save(fig, 'FS_cropland_bias')
  ps.add_caption('FS_cropland_bias', (
    'Bias of the transformer and gradient boosting at the 17 held-out cropland towers. (a) Mean bias (model minus '
    'tower, mm/day) for all records, for observed ET at or below and above 5 mm/day, and for high-ET records at '
    'arid (AI < 0.3) and wetter (AI >= 0.3) towers; record and tower counts are given with each label. (b) Mean bias per '
    'tower against the aridity index; marker area scales with the share of the tower\'s records with observed ET '
    'above 5 mm/day. Smearing-corrected mm/day predictions of the 3-seed ensembles.'), file=CAP)


if __name__ == '__main__':
  for fn in (f03_benchmark, f04_uncertainty, f08_ablations, fs_benchmark_land_use, fs_ssebop_aridity,
             fs_monthly_rmse, fs_cropland_bias):
    fn()
    print('done', fn.__name__)
  print('outputs in', ps.OUT)
