# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Publication figures, group C: feature importance, lag effects, Landsat effects,
variable-level lag profiles and the IG baseline check (print size, AGU style).

Reads the CSVs written by feature_shares.py, cell_effects.py, lag_bins.py and
ig_baseline_sensitivity.py (and the per-tower attribution files for the scatter
panels). Outputs F05_feature_importance, F06_lag_effects, F07_landsat_effects,
FS_lag_bins_transformer, FS_lag_bins_gbm, FS_ig_baseline (.pdf + .png) to
metrics/model_eval/figures_pub/, captions to captions_c.md.
"""
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from scipy.stats import spearmanr

import _paths as P
import attribution_analysis as aa
import pubstyle as ps

ps.use()
EV = P.EVAL_DIR
MODELS = ['transformer', 'gbm']
MC = ps.PRODUCT_COLOR
ML = ps.PRODUCT_LABEL
MIN_TOWERS = 3
CAP = 'captions_c.md'
SEQ = LinearSegmentedColormap.from_list('seq', ['#f3f6fb', '#9cc0ea', '#2a78d6', '#123f78'])
DIV = LinearSegmentedColormap.from_list('div', ['#2a78d6', '#ecebe7', '#eb6834'])
ARID_SHORT = {'arid': 'arid', 'semi-arid': 'semi-arid', 'humid': 'humid'}


def lum(rgba):
  return 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]


def tower_vals(s):
  """'A: 0.1; B: +5%' -> [0.1, 5.0]"""
  if not isinstance(s, str):
    return []
  return [float(re.sub(r'[%+]', '', x.split(':')[1])) for x in s.split(';')]


# ==============================================================================
# F05 feature importance
# ==============================================================================
def f05():
  st = pd.read_csv(P.STATIONS, index_col=0).rename(columns={'Site ID': 'site_id', 'type': 'lu'}).set_index('site_id')
  sh = {}
  for model, prefix in (('transformer', 'eg_records_embfix'), ('gbm', 'shapi_records_gbm')):
    sh[model] = aa.group_shares(aa.site_importance(aa.load_model(prefix))).join(st[['lu', 'AI']])
  sites = sh['transformer'].index[sh['transformer'].lu.isin(['R', 'F'])]
  groups = aa.GROUP_ORDER
  short = {'Landsat bands + VIs': 'Landsat bands + VIs', 'AlphaEarth': 'AlphaEarth',
           'Soil properties': 'Soil properties', 'Location + climate normals': 'Location + climate',
           'Season (day of year)': 'Season (day of year)', 'Weather (excl. precip.)': 'Weather (excl. precip.)',
           'Precipitation': 'Precipitation', 'Soil moisture': 'Soil moisture'}
  ymax = max(100 * sh[m].loc[sites, groups].max().max() for m in MODELS)
  ymax = np.ceil(ymax / 10) * 10
  fig, axes = plt.subplots(4, 4, figsize=(ps.FULL_W, 7.6), sharex=True, sharey=True,
                           gridspec_kw={'hspace': 0.55, 'wspace': 0.12})
  rows = []
  for b, model in enumerate(MODELS):
    d = sh[model].loc[sites]
    for g_i, g in enumerate(groups):
      ax = axes[2 * b + g_i // 4, g_i % 4]
      ps.style_axes(ax)
      for lu, mk in (('R', 'o'), ('F', '^')):
        dd = d[d.lu == lu]
        ax.plot(dd.AI, 100 * dd[g], mk, ms=3.6, color=MC[model], mec='white', mew=0.4, alpha=0.95, ls='')
      r, p = spearmanr(d.AI, d[g])
      rows.append({'model': model, 'group': g, 'rho': r, 'p': p})
      ax.set_title(short[g], loc='left', fontsize=7, pad=11, color=ps.INK)
      ax.text(0.0, 1.015, f'ρ = {r:+.2f}' + (' *' if p < 0.05 else ''), transform=ax.transAxes,
              fontsize=6.3, color=ps.INK2, ha='left', va='bottom')
      ax.set_ylim(0, ymax)
      ax.set_xlim(0, 1.3)
      if g_i % 4 == 0:
        ax.set_ylabel('Share (%)')
      if b == 1 and g_i // 4 == 1:
        ax.set_xlabel('Aridity index')
    ps.panel_letter(axes[2 * b, 0], 'ab'[b], x=-0.28, y=1.18)
    fig.text(0.075 if b == 0 else 0.075, 0.0, '', fontsize=1)
  # block labels
  for b, model in enumerate(MODELS):
    y = (axes[2 * b, 0].get_position().y1 + axes[2 * b + 1, 0].get_position().y0) / 2
    fig.text(0.015, y, ML[model], rotation=90, ha='center', va='center', fontsize=8, color=ps.INK,
             fontweight='bold')
  h = [plt.Line2D([], [], marker='o', ls='', ms=4, color=ps.INK2, mec='white', label='Rangeland'),
       plt.Line2D([], [], marker='^', ls='', ms=4, color=ps.INK2, mec='white', label='Forest')]
  fig.legend(handles=h, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
  fig.subplots_adjust(left=0.11, bottom=0.08, top=0.95)
  ps.save(fig, 'F05_feature_importance')
  tab = pd.DataFrame(rows)
  n_r, n_f = int((sh['transformer'].loc[sites].lu == 'R').sum()), int((sh['transformer'].loc[sites].lu == 'F').sum())
  ps.add_caption('F05_feature_importance',
    f'Attribution shares of the eight input groups along the aridity gradient for (a) the transformer and (b) '
    f'gradient boosting, for the {len(sites)} held-out rangeland ({n_r}, circles) and forest ({n_f}, triangles) '
    'towers. For each tower, the mean absolute attribution of every input over its records is summed within the '
    'group and expressed as a share of the tower total (mean over the three ensemble members). Attributions are '
    'expected gradients for the transformer and interventional TreeSHAP for gradient boosting, both with the same '
    '1,000 reference records from the training split. All panels share the same y-axis. ρ is the Spearman rank '
    'correlation between share and aridity index (precipitation / potential evapotranspiration) over the rangeland '
    'and forest towers; * marks p < 0.05 (not corrected for multiple tests).', CAP)
  return tab


# ==============================================================================
# cell helpers
# ==============================================================================
def cells():
  c = pd.read_csv(os.path.join(EV, 'cell_effects', 'cell_counts.csv'))
  return [(r.cell, r.eco, r.arid, int(r.n_towers)) for r in c.itertuples()]


def row_labels(cl):
  return [f'{e}, {ARID_SHORT[a]} ({n})' + ('' if n >= MIN_TOWERS else '*') for _, e, a, n in cl]


def separators(ax, cl, lw=0.5):
  prev = None
  for i, (_, e, _, _) in enumerate(cl):
    if prev is not None and e != prev:
      ax.axhline(i - 0.5, color='#9a988f', lw=lw)
    prev = e


def dots(ax, df, cl, series, colors, markers, valcol='mean'):
  """df rows per (cell, series) with mean/lo/hi and optional 'tv' list for small cells."""
  ps.style_axes(ax, grid='x', left_spine=False)
  offs = dict(zip(series, np.linspace(-0.17, 0.17, len(series)) if len(series) > 1 else [0.0]))
  for i, (cell, e, a, n) in enumerate(cl):
    for s in series:
      r = df[(df.cell == cell) & (df.series == s)]
      if r.empty:
        continue
      r = r.iloc[0]
      y = i + offs[s]
      if n >= MIN_TOWERS:
        ax.plot([r.lo, r.hi], [y, y], color=colors[s], lw=1.1, solid_capstyle='round', zorder=2)
        ax.plot(r[valcol], y, markers[s], ms=3.6, color=colors[s], mec='white', mew=0.5, zorder=3)
      else:
        for v in r.tv:
          ax.plot(v, y, markers[s], ms=3.4, mfc='white', mec=colors[s], mew=0.8, zorder=3)
  ax.set_ylim(len(cl) - 0.5, -0.5)
  ax.set_yticks(range(len(cl)))
  ax.tick_params(axis='y', length=0)
  separators(ax, cl)


def heat(ax, mat, cl, xlabels, cmap, norm, fmt, sig=None, fs=5.6):
  im = ax.imshow(mat, aspect='auto', cmap=cmap, norm=norm, interpolation='nearest')
  small = [n < MIN_TOWERS for *_r, n in cl]
  for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
      v = mat[i, j]
      if np.isnan(v):
        continue
      txt = fmt(v) + ('*' if sig is not None and sig[i, j] else '')
      ax.text(j, i, txt, ha='center', va='center', fontsize=fs,
              color=ps.INK if lum(im.cmap(im.norm(v))) > 0.55 else 'white',
              style='italic' if small[i] else 'normal')
  ax.set_xticks(range(len(xlabels)), xlabels)
  ax.set_yticks(range(len(cl)), [])
  ax.tick_params(length=0)
  for s in ax.spines.values():
    s.set_visible(False)
  separators(ax, cl, lw=0.7)
  return im


def sig_of(v):
  return v is True or (isinstance(v, str) and v.strip().lower() == 'true') or v == 1.0


# ==============================================================================
# F06 lag effects
# ==============================================================================
BINS = ['0', '1', '2', '3-7', '8-31']
WINDOWS = ['W21', 'W14', 'W7', 'W3', 'W1', 'W0']
# transformer only: look-back runs with the TDL restricted to the kept days, vs the matched all-input control
# (cell_effects_review.py); gradient boosting has no TDL, so its look-back columns are already matched
MATCHED = ['W3_tdl3', 'W1_tdl1', 'W0_noTDL']


def f06():
  cl = cells()
  att = pd.read_csv(os.path.join(EV, 'cell_effects', 'cell_lag_attribution.csv'))
  abl = pd.read_csv(os.path.join(EV, 'cell_effects', 'cell_lag_ablation.csv'))
  mat_abl = pd.read_csv(os.path.join(EV, 'cell_effects', 'cell_lag_ablation_matched.csv'))
  mat_abl = mat_abl[mat_abl.cfg.isin(MATCHED)].assign(model='transformer')
  abl = pd.concat([abl, mat_abl], ignore_index=True)
  mem = att[(att.metric == 'memory_pct') & (att.set == 'weather (11 variables)') & (att.k == 1)].copy()
  mem['series'] = mem.model
  mem['tv'] = mem.tower_values.map(tower_vals)
  prof = att[(att.metric == 'share_per_day_fraction') & (att.set == 'weather (14 variables)')]
  pm, am, sg = {}, {}, {}
  for model in MODELS:
    mat = np.full((len(cl), len(BINS)), np.nan)
    for i, (cell, *_r) in enumerate(cl):
      for j, b in enumerate(BINS):
        r = prof[(prof.model == model) & (prof.cell == cell) & (prof.bin.astype(str) == b)]
        if len(r):
          mat[i, j] = 100 * r['mean'].iat[0]
    pm[model] = mat
    cols = WINDOWS + MATCHED if model == 'transformer' else WINDOWS
    mat = np.full((len(cl), len(cols)), np.nan)
    sig = np.zeros_like(mat, dtype=bool)
    for i, (cell, *_r) in enumerate(cl):
      for j, w in enumerate(cols):
        r = abl[(abl.model == model) & (abl.cell == cell) & (abl.cfg == w)]
        if len(r):
          mat[i, j] = r.d_mse_pct.iat[0]
          sig[i, j] = sig_of(r.significant.iat[0])
    am[model], sg[model] = mat, sig
  pnorm = LogNorm(min(np.nanmin(v) for v in pm.values()), max(np.nanmax(v) for v in pm.values()))
  lim = max(np.nanmax(np.abs(v)) for v in am.values())
  anorm = TwoSlopeNorm(0, -lim, lim)
  xm0 = np.floor(min(mem.lo.min(), min(min(t) for t in mem.tv if t) if mem.tv.map(len).sum() else 100) / 10) * 10
  xm1 = np.ceil(max(mem.hi.max(), max(max(t) for t in mem.tv if t) if mem.tv.map(len).sum() else 0) / 10) * 10

  fig, axes = plt.subplots(2, 3, figsize=(ps.FULL_W, 8.4),
                           gridspec_kw={'width_ratios': [0.9, 0.9, 1.5], 'wspace': 0.05, 'hspace': 0.22,
                                        'left': 0.2, 'right': 0.99, 'top': 0.95, 'bottom': 0.13})
  letters = iter('abcdef')
  ims = {}
  for row, model in enumerate(MODELS):
    ax = axes[row, 0]
    dots(ax, mem, cl, [model], MC, {model: 'o'})
    ax.set_yticklabels(row_labels(cl))
    ax.set_xlim(xm0, xm1)
    ax.set_xlabel('Memory contribution (%)')
    ax.set_title(ML[model], loc='left', fontsize=8, color=ps.INK, fontweight='bold', pad=12)
    ps.panel_letter(ax, next(letters), x=-0.02, y=1.005)
    ax = axes[row, 1]
    ims['p'] = heat(ax, pm[model], cl, BINS, SEQ, pnorm, lambda v: f'{v:.1f}' if v < 10 else f'{v:.0f}')
    ax.set_xlabel('Lag bin (days)')
    ps.panel_letter(ax, next(letters), x=-0.01, y=1.005)
    ax = axes[row, 2]
    xl = ['21', '14', '7', '3', '1', '0'] + (['3', '1', '0'] if model == 'transformer' else [])
    ims['a'] = heat(ax, am[model], cl, xl, DIV, anorm, lambda v: f'{v:+.0f}', sig=sg[model])
    if model == 'transformer':
      ax.axvline(5.5, color='white', lw=3)
      ax.text(2.5, -0.75, 'TDL over all 32 days', ha='center', va='bottom', fontsize=5.8, color=ps.INK2)
      ax.text(7.0, -0.75, 'TDL to day k (matched)', ha='center', va='bottom', fontsize=5.8, color=ps.INK2)
    else:
      ax.text(2.5, -0.75, 'no TDL (objective unchanged)', ha='center', va='bottom', fontsize=5.8, color=ps.INK2)
    ax.set_xlabel('Weather kept up to day k')
    ps.panel_letter(ax, next(letters), x=-0.01, y=1.005)
  # colour bars under the heatmap columns
  for col, key, lab in ((1, 'p', 'Weather attribution per day (% of total)'),
                        (2, 'a', 'Change in MSE when retrained (%)')):
    pos = axes[1, col].get_position()
    cax = fig.add_axes([pos.x0 + 0.02 * pos.width, 0.045, 0.96 * pos.width, 0.012])
    cb = fig.colorbar(ims[key], cax=cax, orientation='horizontal')
    cb.set_label(lab, fontsize=6.5)
    if key == 'p':
      from matplotlib.ticker import FixedLocator, NullLocator
      cb.ax.xaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 20]))
      cb.ax.xaxis.set_minor_locator(NullLocator())
      cb.ax.set_xticklabels(['0.3', '1', '3', '10', '20'])
    cb.ax.tick_params(labelsize=6, length=2)
    cb.outline.set_linewidth(0.4)
  ps.save(fig, 'F06_lag_effects')
  ps.add_caption('F06_lag_effects',
    'Use of and need for antecedent weather by ecosystem and aridity class, for the transformer (a-c) and gradient '
    'boosting (d-f). Rows are the held-out towers grouped by ecosystem (grassland, shrubland, forest, cropland, '
    'wetland) and aridity class (arid: aridity index < 0.2; semi-arid: 0.2-0.5; humid: >= 0.5); numbers of towers '
    'in brackets; * after a row label marks groups with 1-2 towers, shown as individual towers (hollow markers in '
    'a, d; italic values in b, c, e, f) without confidence intervals. (a, d) Memory contribution: share of the '
    'weather attribution (11 meteorological variables) coming from lags of 1-31 days; mean with 95% tower-bootstrap '
    'confidence interval (2,000 resamples of towers within the group). (b, e) Weather attribution (11 meteorological '
    'variables and three soil-moisture layers) per day in each lag bin, as a percentage of the tower total '
    'attribution (signed attributions summed within the bin before taking absolute values); same logarithmic '
    'colour scale for both models. Attributions: expected gradients (transformer) and interventional TreeSHAP '
    '(gradient boosting). (c, f) Change in mean squared error (transformed evapotranspiration, record-weighted) of '
    'the model retrained without weather beyond day k relative to the same model retrained with all inputs '
    '(three-seed ensembles); orange means removing the lags increases the error; * marks 95% tower-bootstrap '
    'intervals excluding zero; same colour scale for both models.', CAP)


# ==============================================================================
# F07 Landsat effects
# ==============================================================================
COMP = ['reflectance bands', 'vegetation indices', 'surface temperature']
COMP_COLOR = {'reflectance bands': '#eda100', 'vegetation indices': '#1baf7a', 'surface temperature': '#e87ba4'}
COMP_LABEL = {'reflectance bands': 'Reflectance bands', 'vegetation indices': 'Vegetation indices',
              'surface temperature': 'Surface temperature'}
ABL_COLOR = {'L': ps.NEUTRAL, 'LST': '#e87ba4'}
ABL_LABEL = {'L': 'Landsat observation removed', 'LST': 'Surface temperature removed'}


def f07():
  cl = cells()
  land = pd.read_csv(os.path.join(EV, 'cell_effects', 'cell_landsat.csv'))
  share = land[(land.evidence == 'attribution share (%)') & (land.component == 'Landsat observation (total)')].copy()
  share['series'] = share.model
  share['tv'] = share.tower_values.map(tower_vals)
  abl = land[land.evidence == 'ablation'].copy().drop(columns=['mean', 'lo', 'hi'])
  abl = abl.rename(columns={'d_mse_pct': 'mean_', 'd_mse_pct_lo': 'lo', 'd_mse_pct_hi': 'hi'})
  abl['series'] = abl.cfg
  abl['tv'] = abl.tower_d_mse_pct.map(tower_vals)
  comp = land[(land.evidence == 'attribution share (%)') & land.component.isin(COMP)]
  s_hi = np.ceil(max(share.hi.max(), max((max(t) for t in share.tv if t), default=0)) / 5) * 5
  c_hi = np.ceil(comp.groupby(['model', 'cell'])['mean'].sum().max() / 5) * 5
  xmin, xmax = -80, 230
  fig, axes = plt.subplots(2, 3, figsize=(ps.FULL_W, 8.2),
                           gridspec_kw={'width_ratios': [0.95, 0.95, 1.1], 'wspace': 0.07, 'hspace': 0.22,
                                        'left': 0.2, 'right': 0.98, 'top': 0.95, 'bottom': 0.12})
  letters = iter('abcdef')
  for row, model in enumerate(MODELS):
    ax = axes[row, 0]
    dots(ax, share, cl, [model], MC, {model: 'o'})
    ax.set_yticklabels(row_labels(cl))
    ax.set_xlim(0, s_hi)
    ax.set_xlabel('Landsat share of attribution (%)')
    ax.set_title(ML[model], loc='left', fontsize=8, color=ps.INK, fontweight='bold', pad=12)
    ps.panel_letter(ax, next(letters), x=-0.02, y=1.005)
    ax = axes[row, 1]
    ps.style_axes(ax, grid='x', left_spine=False)
    for i, (cell, *_r) in enumerate(cl):
      left = 0.0
      for c in COMP:
        r = comp[(comp.model == model) & (comp.cell == cell) & (comp.component == c)]
        if r.empty:
          continue
        v = r['mean'].iat[0]
        ax.barh(i, v, left=left, height=0.6, color=COMP_COLOR[c], edgecolor='white', lw=0.5)
        left += v
    ax.set_ylim(len(cl) - 0.5, -0.5)
    ax.set_yticks(range(len(cl)), [])
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, c_hi)
    separators(ax, cl)
    ax.set_xlabel('Share of attribution (%)')
    ps.panel_letter(ax, next(letters), x=-0.01, y=1.005)
    ax = axes[row, 2]
    b = abl[abl.model == model]
    dots(ax, b, cl, ['L', 'LST'], ABL_COLOR, {'L': 'o', 'LST': 'o'}, valcol='mean_')
    ax.set_yticklabels([])
    ax.axvline(0, color=ps.INK2, lw=0.6, zorder=1)
    ax.set_xlim(xmin, xmax)
    offs = {'L': -0.17, 'LST': 0.17}
    for i, (cell, *_r) in enumerate(cl):
      for s in ('L', 'LST'):
        r = b[(b.cell == cell) & (b.series == s)]
        if r.empty:
          continue
        r = r.iloc[0]
        vals = [r.hi] if pd.notna(r.hi) else list(r.tv)
        top = max(vals + [r.mean_])
        if top > xmax:
          ax.annotate(f'{top:+.0f}%', xy=(xmax, i + offs[s]), xytext=(xmax - 8, i + offs[s] - 0.42),
                      ha='right', va='center', fontsize=5.6, color=ps.INK2,
                      arrowprops=dict(arrowstyle='-|>', color=ABL_COLOR[s], lw=0.7, shrinkA=0, shrinkB=0,
                                      mutation_scale=6))
    ax.set_xlabel('Change in MSE when retrained (%)')
    ps.panel_letter(ax, next(letters), x=-0.01, y=1.005)
  from matplotlib.patches import Patch
  h1 = [Patch(facecolor=COMP_COLOR[c], edgecolor='white', label=COMP_LABEL[c]) for c in COMP]
  h2 = [plt.Line2D([], [], marker='o', ls='', ms=4, color=ABL_COLOR[k], mec='white', label=ABL_LABEL[k])
        for k in ('L', 'LST')]
  p1, p2 = axes[1, 1].get_position(), axes[1, 2].get_position()
  fig.legend(handles=h1, loc='upper center', bbox_to_anchor=((p1.x0 + p1.x1) / 2, 0.07), ncol=1, frameon=False)
  fig.legend(handles=h2, loc='upper center', bbox_to_anchor=((p2.x0 + p2.x1) / 2, 0.07), ncol=1, frameon=False)
  ps.save(fig, 'F07_landsat_effects')
  ps.add_caption('F07_landsat_effects',
    'Use of and need for the day-0 Landsat observation by ecosystem and aridity class, for the transformer (a-c) '
    'and gradient boosting (d-f). Rows as in the lag-effects figure (ecosystem, aridity class, numbers of towers in brackets; '
    '* marks groups with 1-2 towers, shown as individual towers with hollow markers and no confidence interval). '
    '(a, d) Share of the total attribution going to the Landsat observation of the overpass day (six reflectance '
    'bands, land surface temperature, and the EVI, NDTI and NIRv vegetation indices), mean with 95% tower-bootstrap '
    'confidence interval; expected gradients (transformer) and interventional TreeSHAP (gradient boosting). '
    '(b, e) Composition of that share. (c, f) Change in mean squared error (transformed evapotranspiration, '
    'record-weighted) of the model retrained without the Landsat observation (dark grey) or without surface '
    'temperature only (pink), relative to the same model retrained with all inputs (three-seed ensembles), with '
    '95% tower-bootstrap confidence intervals. The axis is capped at +230%; arrows mark values beyond it, with the '
    'value given.', CAP)


# ==============================================================================
# FS lag bins (variable-level heatmaps)
# ==============================================================================
VARS = ['Precipitation', 'Shortwave radiation', 'VPD', 'Reference ET (ETo)', 'Tmax', 'Tmin', 'Wind (u + v)',
        'Soil moisture 0-10 cm', 'Soil moisture 10-40 cm', 'Soil moisture 40-200 cm']
VAR_SHORT = {'Reference ET (ETo)': 'Reference ET', 'Wind (u + v)': 'Wind', 'Soil moisture 0-10 cm': 'Soil moist. 0-10',
             'Soil moisture 10-40 cm': 'Soil moist. 10-40', 'Soil moisture 40-200 cm': 'Soil moist. 40-200'}
GROUPS = ['R AI<0.15', 'R 0.15-0.30', 'R AI>=0.30', 'F AI<0.65', 'F AI>=0.65']
GROUP_LABEL = {'R AI<0.15': 'Rangeland, AI < 0.15', 'R 0.15-0.30': 'Rangeland, 0.15-0.30',
               'R AI>=0.30': 'Rangeland, AI >= 0.30', 'F AI<0.65': 'Forest, AI < 0.65', 'F AI>=0.65': 'Forest, AI >= 0.65'}


def fs_lag_bins():
  d = pd.read_csv(os.path.join(EV, 'results_main', 'lag_bins_eg.csv'))
  d['bin'] = d['bin'].astype(str)
  ntow = d[(d.model == 'transformer') & (d.variable == VARS[0]) & (d['bin'] == '0')].set_index('group').n_towers
  norms = {}
  for v in VARS:
    x = 100 * d[d.variable == v]['mean']
    norms[v] = LogNorm(max(x.min(), 1e-3), x.max())
  for model in MODELS:
    fig, axes = plt.subplots(2, 5, figsize=(ps.FULL_W, 3.9),
                             gridspec_kw={'wspace': 0.1, 'hspace': 0.42, 'left': 0.17, 'right': 0.995,
                                          'top': 0.93, 'bottom': 0.1})
    for k, v in enumerate(VARS):
      ax = axes[k // 5, k % 5]
      mat = np.full((len(GROUPS), len(BINS)), np.nan)
      for i, g in enumerate(GROUPS):
        for j, b in enumerate(BINS):
          r = d[(d.model == model) & (d.variable == v) & (d.group == g) & (d['bin'] == b)]
          if len(r):
            mat[i, j] = 100 * r['mean'].iat[0]
      im = ax.imshow(mat, aspect='auto', cmap=SEQ, norm=norms[v], interpolation='nearest')
      for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
          val = mat[i, j]
          ax.text(j, i, f'{val:.2f}' if val < 1 else f'{val:.1f}', ha='center', va='center', fontsize=5.5,
                  color=ps.INK if lum(im.cmap(im.norm(val))) > 0.55 else 'white')
      ax.set_xticks(range(len(BINS)), BINS)
      ax.set_yticks(range(len(GROUPS)),
                    [f'{GROUP_LABEL[g]} ({int(ntow[g])})' for g in GROUPS] if k % 5 == 0 else [])
      ax.tick_params(length=0, labelsize=6)
      ax.axhline(2.5, color='white', lw=1.2)
      for s in ax.spines.values():
        s.set_visible(False)
      ax.set_title(VAR_SHORT.get(v, v), fontsize=7, loc='left', pad=3)
      ps.panel_letter(ax, 'abcdefghij'[k], x=-0.02, y=1.0)
      if k // 5 == 1 and k % 5 == 2:
        ax.set_xlabel('Lag bin (days before the overpass)')
    name = f'FS_lag_bins_{model}'
    ps.save(fig, name)
    other = 'gradient boosting' if model == 'transformer' else 'the transformer'
    method = 'expected gradients' if model == 'transformer' else 'interventional TreeSHAP'
    ps.add_caption(name,
      f'Variable-level lag importance for the {ML[model].lower() if model == "gbm" else "transformer"} '
      f'({method}), by aridity group of the held-out rangeland and forest towers (number of towers in brackets; '
      'rangeland: grassland and shrubland; aridity index AI = precipitation / potential evapotranspiration). '
      'Soil-moisture layers are 0-10, 10-40 and 40-200 cm (NLDAS). Each cell is the share of the tower total attribution per day in the lag bin (percent; signed attributions '
      'summed within the bin, and over the u and v wind components, before taking absolute values; mean over '
      f'towers). Each variable has its own logarithmic colour scale, identical to the corresponding panel for {other}; '
      'tower-bootstrap confidence intervals are given in Table S (lag_bins_eg.csv).', CAP)


# ==============================================================================
# FS IG baseline sensitivity
# ==============================================================================
def fs_ig_baseline():
  import ig_baseline_sensitivity as igb
  imps = {'mean': aa.site_importance(igb.load('')), 'median': aa.site_importance(igb.load('_median'))}
  shares = {k: aa.group_shares(v) for k, v in imps.items()}
  a, b = shares['mean'], shares['median'].loc[shares['mean'].index]
  rank_rho = pd.Series({s: spearmanr(a.loc[s], b.loc[s])[0] for s in a.index})
  col = {'mean': '#2a78d6', 'median': '#eda100'}
  lab = {'mean': 'Mean baseline (used)', 'median': 'Median baseline'}
  fig, axes = plt.subplots(2, 2, figsize=(ps.FULL_W, 5.0),
                           gridspec_kw={'wspace': 0.42, 'hspace': 0.55, 'left': 0.22, 'right': 0.98,
                                        'top': 0.95, 'bottom': 0.1})
  ax = axes[0, 0]
  ps.style_axes(ax, grid='x')
  y = np.arange(len(aa.GROUP_ORDER))
  for k, off in (('mean', -0.19), ('median', 0.19)):
    ax.barh(y + off, 100 * shares[k][aa.GROUP_ORDER].mean(), height=0.36, color=col[k], label=lab[k])
  ax.set_yticks(y, aa.GROUP_ORDER)
  ax.invert_yaxis()
  ax.set_xlabel('Mean share of attribution (%)')
  ax.legend(frameon=False, loc='lower right')
  ps.panel_letter(ax, 'a')
  ax = axes[0, 1]
  ps.style_axes(ax)
  lim = [0, 100 * max(a.max().max(), b.max().max()) * 1.05]
  ax.plot(lim, lim, color=ps.INK2, lw=0.6)
  ax.plot(100 * a.values.ravel(), 100 * b.values.ravel(), 'o', ms=2.6, alpha=0.5, color=ps.NEUTRAL, mec='none')
  ax.set_xlim(lim)
  ax.set_ylim(lim)
  ax.set_xlabel('Share, mean baseline (%)')
  ax.set_ylabel('Share, median baseline (%)')
  ax.text(0.04, 0.96, f'median per-station\nrank ρ = {rank_rho.median():.2f}', transform=ax.transAxes, va='top',
          fontsize=6.3, color=ps.INK2)
  ps.panel_letter(ax, 'b')
  for ax, letter, (name, variables) in ((axes[1, 0], 'c', ('Precipitation', ['precipitation'])),
                                        (axes[1, 1], 'd', ('Soil moisture', aa.SOILM))):
    ps.style_axes(ax)
    for k in ('mean', 'median'):
      prof = aa.lag_profiles(imps[k], variables).mean()
      ax.plot(prof.index, 100 * prof.values, '-', lw=1.2, color=col[k], label=lab[k])
    ax.set_title(name, loc='left', fontsize=7, pad=3)
    ax.set_xlabel('Lag (days before the overpass)')
    ax.set_ylabel('Share of attribution (%)')
    ps.panel_letter(ax, letter)

  ps.save(fig, 'FS_ig_baseline')
  ps.add_caption('FS_ig_baseline',
    f'Sensitivity of the integrated-gradients attributions to the baseline, for one transformer ensemble member on '
    f'the {len(a)} held-out towers: the zero baseline used (training-split mean of every input in transformed space) '
    'versus the training-split median of every input. (a) Mean share of the attribution per input group. (b) Share '
    'of each input group at each tower (one point per tower and group, 1:1 line); the median per-tower Spearman rank '
    'correlation of the eight group shares between the two baselines is given. (c, d) Lag profiles (share of the '
    'tower total attribution per lag day, mean over towers) for precipitation and for soil moisture (three layers '
    'summed).', CAP)


if __name__ == '__main__':
  f05()
  f06()
  f07()
  fs_lag_bins()
  fs_ig_baseline()
  print('outputs in', ps.OUT)
