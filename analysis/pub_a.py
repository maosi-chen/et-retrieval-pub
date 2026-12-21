# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Publication figures, group A: study area, NSE across aridity, NSE of the other
products (supporting), NSE differences (supporting), transformer diagnostics
(supporting), learning curves (supporting).

Uses pubstyle (print size, no titles/footnotes in the images, captions written to
figures_pub/captions_a.md). Inputs: station table, basemap, record tables, the
CSVs of performance_nse.py, ablation histories. The basemap is the Natural Earth 1:50m
"admin 1 states provinces lakes" layer (public domain, https://www.naturalearthdata.com),
saved as GeoJSON in <ET_DATA_ROOT>/data/basemap/ne_50m_admin_1_states_provinces_lakes.geojson.
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import _paths as P
import pubstyle as ps

ps.use()
CAP = 'captions_a.md'
GROUPS = ['R AI<0.15', 'R 0.15-0.30', 'R AI>=0.30', 'F AI<0.65', 'F AI>=0.65', 'Croplands', 'Wetlands']
SHORT = dict(zip(GROUPS, ['R1', 'R2', 'R3', 'F1', 'F2', 'C', 'W']))
POS = {g: i + (0.6 if i >= 5 else 0) for i, g in enumerate(GROUPS)}
SPLIT_FILES = {s: P.pinned(os.path.join(P.SB_DIR, f'record_table_embfix_ens_{s}_20261016.parquet'))
               for s in ('train', 'eval', 'test')}
TRAIN_COLOR = '#8a8780'


def eco_of(general):
  return ps.ECO_FROM_CLASS.get(general, general)


# ==============================================================================
# F01 study area
# ==============================================================================
def f01_study_area():
  st = pd.read_csv(P.STATIONS, index_col=0).rename(columns={'Site ID': 'site_id'})
  split = {}
  for s, f in SPLIT_FILES.items():
    for site in pd.read_parquet(f, columns=['site_id']).site_id.unique():
      split[site] = s
  st['split'] = st.site_id.map(split)
  missing = st[st.split.isna()].site_id.tolist()
  st = st.dropna(subset=['split'])
  st['eco'] = st['General classification'].map(eco_of)

  gj = json.load(open(os.path.join(P.DATA, 'basemap', 'ne_50m_admin_1_states_provinces_lakes.geojson'),
                      encoding='utf-8'))
  fig = plt.figure(figsize=(ps.FULL_W, 4.3))
  ax = fig.add_axes([0.06, 0.30, 0.90, 0.68])
  for f in gj['features']:
    pr = f['properties']
    if pr.get('adm0_a3') != 'USA' or pr.get('name') in ('Alaska', 'Hawaii'):
      continue
    g = f['geometry']
    polys = g['coordinates'] if g['type'] == 'MultiPolygon' else [g['coordinates']]
    for poly in polys:
      ring = np.asarray(poly[0])
      ax.fill(ring[:, 0], ring[:, 1], facecolor='#f4f3f0', edgecolor='#a9a7a1', lw=0.4, zorder=1)
  for eco in ps.ECO_COLOR:
    for s in ('train', 'eval', 'test'):
      d = st[(st.eco == eco) & (st.split == s)]
      if d.empty:
        continue
      kw = dict(marker=ps.ECO_MARKER[eco], s=16, zorder=3, linewidths=0.8)
      if s == 'train':
        ax.scatter(d.Longitude, d.Latitude, c=ps.ECO_COLOR[eco], edgecolors='white', **kw)
      elif s == 'eval':
        ax.scatter(d.Longitude, d.Latitude, facecolors='white', edgecolors=ps.ECO_COLOR[eco], **kw)
      else:   # test: hollow marker with a thick black edge ring
        ax.scatter(d.Longitude, d.Latitude, facecolors='white', edgecolors='black', s=34,
                   marker=ps.ECO_MARKER[eco], linewidths=0.6, zorder=2)
        ax.scatter(d.Longitude, d.Latitude, facecolors='white', edgecolors=ps.ECO_COLOR[eco], **kw)
  ax.set_xlim(-125.5, -66.5)
  ax.set_ylim(24.3, 49.8)
  ax.set_aspect(1 / np.cos(np.deg2rad(38)))
  ax.set_xticks(range(-120, -65, 10), [f'{abs(x)}°W' for x in range(-120, -65, 10)])
  ax.set_yticks(range(25, 51, 5), [f'{y}°N' for y in range(25, 51, 5)])
  ps.style_axes(ax, grid=None)
  for sp in ax.spines.values():
    sp.set_visible(True)
    sp.set_color('#bdbbb5')
  ps.panel_letter(ax, 'a')
  # legends
  from matplotlib.lines import Line2D
  h_eco = [Line2D([], [], ls='', marker=ps.ECO_MARKER[e], color=ps.ECO_COLOR[e], mec='white', ms=5, label=e)
           for e in ps.ECO_COLOR]
  h_split = [Line2D([], [], ls='', marker='o', color=ps.NEUTRAL, mec='white', ms=5, label='Training'),
             Line2D([], [], ls='', marker='o', mfc='white', mec=ps.NEUTRAL, mew=0.8, ms=5, label='Validation'),
             Line2D([], [], ls='', marker='o', mfc='white', mec='black', mew=1.6, ms=6, label='Test')]
  l1 = ax.legend(handles=h_eco, loc='lower left', frameon=True, framealpha=0.9, edgecolor='none',
                 title='Ecosystem', borderpad=0.4)
  ax.add_artist(l1)
  ax.legend(handles=h_split, loc='lower right', frameon=True, framealpha=0.9, edgecolor='none',
            title='Split', borderpad=0.4)
  # b: AI by split (strip)
  bx = fig.add_axes([0.10, 0.07, 0.84, 0.14])
  ps.style_axes(bx, grid='x', left_spine=False)
  rng = np.random.default_rng(1)
  for i, s in enumerate(['train', 'eval', 'test']):
    d = st[st.split == s]
    y = np.full(len(d), i) + rng.uniform(-0.18, 0.18, len(d))
    col = {'train': TRAIN_COLOR, 'eval': ps.SPLIT_COLOR['eval'], 'test': ps.SPLIT_COLOR['test']}[s]
    bx.scatter(d.AI, y, s=7, c=col, edgecolors='white', linewidths=0.3, zorder=3)
  bx.set_yticks([0, 1, 2], [f'Training ({(st.split == "train").sum()})', f'Validation ({(st.split == "eval").sum()})',
                            f'Test ({(st.split == "test").sum()})'])
  bx.set_ylim(2.6, -0.6)
  bx.tick_params(axis='y', length=0)
  bx.set_xlabel('Aridity index (P/PET)')
  ps.panel_letter(bx, 'b', x=-0.09)
  name = 'F01_study_area'
  ps.save(fig, name)
  n_split = st.split.value_counts()
  ps.add_caption(name, (
    f'Flux tower locations and data splits. (a) The {len(st)} towers used in this study over the conterminous '
    'United States, by ecosystem (marker shape and color: grassland, shrubland, forest = evergreen and mixed '
    'forests, cropland, wetland/riparian) and split (filled = training, '
    f'{n_split["train"]} towers; hollow = validation, {n_split["eval"]}; hollow with a black ring = test, '
    f'{n_split["test"]}). Validation and test towers are not used in training. (b) Aridity index (AI, mean annual '
    'precipitation divided by potential evapotranspiration) of the towers in each split (points jittered '
    f'vertically). Station {", ".join(missing)} is listed in the station table but has no records in the dataset '
    'and is not shown. State boundaries: Natural Earth (public domain).'), CAP)
  return name


# ==============================================================================
# NSE helpers
# ==============================================================================
def nse_table():
  d = pd.read_csv(os.path.join(P.EVAL_DIR, 'results_main', 'nse_per_site.csv'))
  d['eco_s'] = d.eco.map(eco_of)
  return d


def nse_box(ax, d, col, ylim=(-1, 1), arrow_below=True, show_points=True, rng_seed=3):
  rng = np.random.default_rng(rng_seed)
  inc = d[d.included]
  for g in GROUPS:
    v = inc.loc[inc.group == g, col].dropna()
    if v.empty:
      continue
    ax.boxplot([v.clip(lower=ylim[0])], positions=[POS[g]], widths=0.55, whis=(0, 100), showfliers=False,
               patch_artist=True, medianprops=dict(color='black', lw=1.2),
               boxprops=dict(facecolor='#f1f0ec', edgecolor='#6f6d68', lw=0.6),
               whiskerprops=dict(color='#6f6d68', lw=0.6), capprops=dict(color='#6f6d68', lw=0.6), zorder=2)
    if show_points:
      for _, r in inc[inc.group == g].iterrows():
        val = r[col]
        if pd.isna(val):
          continue
        x = POS[g] + rng.uniform(-0.17, 0.17)
        if val < ylim[0]:
          ax.annotate('', xy=(x, ylim[0]), xytext=(x, ylim[0] + 0.12),
                      arrowprops=dict(arrowstyle='->', color=ps.ECO_COLOR[r.eco_s], lw=0.8), zorder=4)
        else:
          ax.scatter(x, val, s=10, marker=ps.ECO_MARKER[r.eco_s], c=ps.ECO_COLOR[r.eco_s], edgecolors='white',
                     linewidths=0.3, zorder=4)
  ax.axhline(0, color=ps.INK2, lw=0.6, zorder=1)
  ax.axvline((POS['F AI>=0.65'] + POS['Croplands']) / 2, color='#bdbbb5', lw=0.6)
  n = inc.groupby('group').size()
  ax.set_xticks([POS[g] for g in GROUPS], [f'{SHORT[g]}\n({int(n.get(g, 0))})' for g in GROUPS])
  ax.set_xlim(-0.6, POS[GROUPS[-1]] + 0.6)
  ax.set_ylim(*ylim)
  ps.style_axes(ax, grid='y')


def eco_handles(ms=4.5):
  from matplotlib.lines import Line2D
  return [Line2D([], [], ls='', marker=ps.ECO_MARKER[e], color=ps.ECO_COLOR[e], mec='white', ms=ms, label=e)
          for e in ps.ECO_COLOR]


GROUP_TEXT = ('R1, R2, R3 = rangelands (grassland and shrubland) with AI < 0.15, 0.15-0.30 and >= 0.30; '
              'F1, F2 = forests with AI < 0.65 and >= 0.65; C = croplands; W = wetland/riparian; number of stations '
              'in parentheses')


def f02_nse_aridity():
  d = nse_table()
  inc = d[d.included]
  fig, axes = plt.subplots(1, 2, figsize=(ps.FULL_W, 2.9), gridspec_kw={'width_ratios': [1.45, 1], 'wspace': 0.22})
  ax = axes[0]
  nse_box(ax, d, 'nse_transformer')
  ax.set_ylabel('NSE per station')
  ps.panel_letter(ax, 'a')
  ax = axes[1]
  ps.style_axes(ax)
  for _, r in inc.iterrows():
    v = r.nse_transformer
    if v < -1:
      ax.annotate('', xy=(r.AI, -1), xytext=(r.AI, -0.88),
                  arrowprops=dict(arrowstyle='->', color=ps.ECO_COLOR[r.eco_s], lw=0.8))
    else:
      ax.scatter(r.AI, v, s=12, marker=ps.ECO_MARKER[r.eco_s], c=ps.ECO_COLOR[r.eco_s], edgecolors='white',
                 linewidths=0.3, zorder=3)
  ax.axhline(0, color=ps.INK2, lw=0.6)
  ax.set_ylim(-1, 1)
  ax.set_xlim(0, 1.3)
  ax.set_xlabel('Aridity index (P/PET)')
  ax.set_yticklabels([])
  ax.legend(handles=eco_handles(), loc='lower right', frameon=True, framealpha=0.9, edgecolor='none', ncol=1)
  sp = pd.read_csv(os.path.join(P.EVAL_DIR, 'results_main', 'nse_aridity_spearman.csv'))
  sp = sp[(sp.group == 'R+F') & (sp['product'] == 'transformer')].iloc[0]
  ax.text(0.22, 0.40, f'Rangeland and forest ({sp.n_towers}):\nSpearman $\\rho$ = {sp.rho:.2f} ({sp.lo:.2f} to {sp.hi:.2f})',
          transform=ax.transAxes, fontsize=6.5, color=ps.INK, va='bottom', ha='left')
  ps.panel_letter(ax, 'b')
  name = 'F02_nse_aridity'
  ps.save(fig, name)
  excl = d[~d.included]
  med = inc.groupby('group').nse_transformer.median()
  ps.add_caption(name, (
    'Transformer accuracy at unseen towers across the aridity gradient. (a) Nash-Sutcliffe efficiency (NSE) per '
    'held-out tower (validation and test) by aridity group: box = interquartile range, line = median, whiskers = '
    f'range; points = towers, marker shape and color by ecosystem. {GROUP_TEXT}. Median NSE: '
    + ', '.join(f'{SHORT[g]} {med[g]:.2f}' for g in GROUPS) + f'; all towers {inc.nse_transformer.median():.2f}. '
    '(b) NSE per tower versus aridity index (AI = P/PET). NSE is computed from smearing-corrected daily '
    'evapotranspiration (mm/day) on the overpass-day records where all six evaluated products are available, '
    f'for the {len(inc)} towers with at least 20 such records; excluded towers: '
    + ', '.join(f'{r.site_id} ({r.n})' for _, r in excl.iterrows()) + '. Values below -1 are drawn at the axis '
    'with an arrow.'), CAP)
  return name


def grid_2x3(names_cols, d, ylim, ylabel, fname, diff=False):
  fig, axes = plt.subplots(2, 3, figsize=(ps.FULL_W, 5.2), sharey=True, gridspec_kw={'hspace': 0.42, 'wspace': 0.08})
  letters = 'abcde'
  for k, (key, col) in enumerate(names_cols):
    ax = axes.flat[k]
    if diff:
      dd = d.copy()
      dd['_v'] = dd[col] - dd['nse_transformer']
      nse_box(ax, dd, '_v', ylim=ylim)
      # values above the top: arrow up
      inc = dd[dd.included]
      rng = np.random.default_rng(5)
      for g in GROUPS:
        for _, r in inc[inc.group == g].iterrows():
          if r['_v'] > ylim[1]:
            x = POS[g] + rng.uniform(-0.17, 0.17)
            ax.annotate('', xy=(x, ylim[1]), xytext=(x, ylim[1] - 0.12),
                        arrowprops=dict(arrowstyle='->', color=ps.ECO_COLOR[r.eco_s], lw=0.8), zorder=4)
    else:
      nse_box(ax, d, col, ylim=ylim)
    ax.set_title(ps.PRODUCT_LABEL[key], loc='left', pad=3)
    if k % 3 == 0:
      ax.set_ylabel(ylabel)
    ps.panel_letter(ax, letters[k])
  ax = axes.flat[5]
  ax.axis('off')
  ax.legend(handles=eco_handles(5), loc='center', frameon=False, title='Ecosystem')
  ps.save(fig, fname)


PRODUCTS = [('gbm', 'nse_gbm'), ('rf', 'nse_rf'), ('gru', 'nse_gru'), ('ridge', 'nse_ridge'), ('ssebop', 'nse_ssebop')]


def fs_nse_models():
  d = nse_table()
  name = 'FS_nse_models'
  grid_2x3(PRODUCTS, d, (-1, 1), 'NSE per station', name)
  inc = d[d.included]
  ps.add_caption(name, (
    'Accuracy of the comparison products at the same towers and records as Figure F02a. Per-tower NSE by aridity '
    'group for (a) gradient boosting, (b) random forest, (c) gated recurrent unit network (GRU), (d) ridge '
    'regression and (e) OpenET-SSEBop. Median NSE over all towers: '
    + ', '.join(f'{ps.PRODUCT_LABEL[k]} {inc[c].median():.2f}' for k, c in PRODUCTS)
    + f' (transformer {inc.nse_transformer.median():.2f}). {GROUP_TEXT}; boxes, points and arrows as in Figure F02.'),
    CAP)
  return name


def fs_nse_diff():
  d = nse_table()
  name = 'FS_nse_diff'
  grid_2x3(PRODUCTS, d, (-1, 1), 'NSE minus transformer NSE', name, diff=True)
  ps.add_caption(name, (
    'Per-tower NSE of each comparison product minus that of the transformer, at the same towers and records '
    '(positive = product better than the transformer): (a) gradient boosting, (b) random forest, (c) GRU, '
    f'(d) ridge regression, (e) OpenET-SSEBop. {GROUP_TEXT}. Differences beyond +/-1 are drawn at the axis with '
    'an arrow.'), CAP)
  return name


# ==============================================================================
# FS diagnostics
# ==============================================================================
def fs_diagnostics():
  tabs = {s: pd.read_parquet(f) for s, f in SPLIT_FILES.items()}
  col = {'train': TRAIN_COLOR, 'eval': ps.SPLIT_COLOR['eval'], 'test': ps.SPLIT_COLOR['test']}
  lab = {'train': 'Training', 'eval': 'Validation', 'test': 'Test'}
  fig, axes = plt.subplots(2, 3, figsize=(ps.FULL_W, 4.9), gridspec_kw={'hspace': 0.45, 'wspace': 0.42})
  stats_txt = {}
  for k, s in enumerate(['train', 'eval', 'test']):
    t = tabs[s]
    y, p = t.y_true_mm.to_numpy(), t.y_pred_mmsm.to_numpy()
    e = p - y
    rmse, bias = np.sqrt(np.mean(e ** 2)), e.mean()
    r2 = float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))   # coefficient of determination, as in Table 2
    stats_txt[s] = (len(t), t.site_id.nunique(), rmse, bias, r2)
    ax = axes[0, k]
    ax.hexbin(y, p, gridsize=45, extent=(0, 16, 0, 16), cmap='Greys', mincnt=1, bins='log', lw=0)
    ax.plot([0, 16], [0, 16], color=col[s], lw=0.9, ls='--')
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 16)
    ax.set_aspect('equal')
    ps.style_axes(ax, grid=None)
    ax.set_xlabel('Observed ET (mm day$^{-1}$)')
    if k == 0:
      ax.set_ylabel('Predicted ET (mm day$^{-1}$)')
    ax.text(0.04, 0.96, f'{lab[s]}\nRMSE {rmse:.2f}\nbias {bias:+.2f}\nR$^2$ {r2:.2f}', transform=ax.transAxes,
            va='top', fontsize=6.5, color=ps.INK)
    ps.panel_letter(ax, 'abc'[k])
  # residual histograms
  ax = axes[1, 0]
  ps.style_axes(ax)
  bins = np.linspace(-6, 6, 61)
  for s in ['train', 'eval', 'test']:
    t = tabs[s]
    ax.hist(t.y_pred_mmsm - t.y_true_mm, bins=bins, density=True, histtype='step', lw=1.0, color=col[s], label=lab[s])
  ax.axvline(0, color=ps.INK2, lw=0.6)
  ax.set_xlabel('Residual, predicted - observed (mm day$^{-1}$)')
  ax.set_ylabel('Density')
  ax.legend(frameon=False, loc='upper left')
  ps.panel_letter(ax, 'd')
  # mean residual vs observed ET
  ax = axes[1, 1]
  ps.style_axes(ax)
  edges = np.arange(0, 17, 1.0)
  for s in ['train', 'eval', 'test']:
    t = tabs[s]
    b = pd.cut(t.y_true_mm, edges)
    g = (t.y_pred_mmsm - t.y_true_mm).groupby(b, observed=True).agg(['mean', 'size'])
    g = g[g['size'] >= 10]
    mid = [iv.mid for iv in g.index]
    ax.plot(mid, g['mean'], '-o', color=col[s], ms=3, lw=1.0, label=lab[s])
  ax.axhline(0, color=ps.INK2, lw=0.6)
  ax.set_xlabel('Observed ET (mm day$^{-1}$)')
  ax.set_ylabel('Mean residual (mm day$^{-1}$)')
  ps.panel_letter(ax, 'e')
  # Q-Q
  ax = axes[1, 2]
  ps.style_axes(ax)
  for s in ['train', 'eval', 'test']:
    t = tabs[s]
    r = (t.y_pred_mmsm - t.y_true_mm).to_numpy()
    r = (r - r.mean()) / r.std()
    osm, osr = stats.probplot(r, dist='norm', fit=False)
    ax.scatter(osm, osr, s=2, c=col[s], linewidths=0, label=lab[s], rasterized=True)
  ax.plot([-4, 4], [-4, 4], color=ps.INK2, lw=0.6, ls='--')
  ax.set_xlabel('Theoretical normal quantile')
  ax.set_ylabel('Standardized residual')
  ps.panel_letter(ax, 'f')
  name = 'FS_diagnostics'
  ps.save(fig, name)
  ps.add_caption(name, (
    'Diagnostics of the transformer (3-seed ensemble, smearing-corrected daily evapotranspiration, mm/day). '
    '(a-c) Predicted versus observed evapotranspiration for the training split (reference only), validation and '
    'test (towers unseen in training); gray shading = number of records per hexagon (log scale), dashed line = 1:1. '
    + ' '.join(f'{lab[s]}: {n} records at {m} towers, RMSE {r:.2f} mm/day, bias {b:+.2f} mm/day, R2 {q:.2f}.'
               for s, (n, m, r, b, q) in stats_txt.items())
    + ' (d) Distribution of residuals (predicted minus observed). (e) Mean residual in 1 mm/day bins of observed '
    'evapotranspiration (bins with at least 10 records). (f) Normal quantile-quantile plot of standardized '
    'residuals. Colors: gray = training, purple = validation, green = test.'), CAP)
  return name


# ==============================================================================
# FS learning curves
# ==============================================================================
def fs_learning_curves():
  cfgs = [('FULL', 'Full model'), ('noLMM', 'Without manifold mixup'), ('noTDL', 'Without temporal-derivative loss')]
  fig, axes = plt.subplots(1, 3, figsize=(ps.FULL_W, 2.5), sharey=True, gridspec_kw={'wspace': 0.08})
  rows = []
  for k, (cfg, title) in enumerate(cfgs):
    ax = axes[k]
    ps.style_axes(ax)
    files = sorted(glob.glob(os.path.join(P.METRICS, f'seq_ET_TRFM_ResMLP_LF_CGF_LMM_TDL_EMBFIX_ABL_{cfg}',
                                          'TrainerDirect', '*', 'history.csv')))
    for i, f in enumerate(files):
      h = pd.read_csv(f)
      sel = 'val_et_output_raw_mse_ema' if 'val_et_output_raw_mse_ema' in h else 'val_et_output_raw_mse'
      best = h.loc[h[sel].idxmin()]
      ax.plot(h.epoch, h.et_output_raw_mse, color=TRAIN_COLOR, lw=0.9, label='Training' if i == 0 else None)
      ax.plot(h.epoch, h.val_et_output_raw_mse, color=ps.SPLIT_COLOR['eval'], lw=0.9,
              label='Validation' if i == 0 else None)
      ax.plot(best.epoch, best.val_et_output_raw_mse, 'o', ms=3.5, color=ps.SPLIT_COLOR['eval'], mec='white',
              mew=0.6, label='Selected epoch' if i == 0 else None)
      rows.append((cfg, len(h), int(best.epoch), best.val_et_output_raw_mse))
    ax.set_ylim(0.1, 0.5)
    ax.set_xlabel('Epoch')
    ax.set_title(title, loc='left', pad=3)
    if k == 0:
      ax.set_ylabel('MSE (transformed ET)')
      ax.legend(frameon=False, loc='upper right')
    ps.panel_letter(ax, 'abc'[k])
  name = 'FS_learning_curves'
  ps.save(fig, name)
  sel = pd.DataFrame(rows, columns=['cfg', 'epochs', 'best', 'val'])
  ps.add_caption(name, (
    'Training curves of the transformer: mean squared error (MSE, transformed evapotranspiration) on the training '
    'split (gray, logged with dropout active) and on the validation towers (purple) per epoch, for three seeds of '
    '(a) the full model, (b) the model without manifold mixup and (c) the model without the temporal-derivative '
    'loss; dots = epoch selected by early stopping on the smoothed validation MSE. Selected epochs: '
    + '; '.join(f'{c}: ' + ', '.join(str(b) for b in g.best) for c, g in sel.groupby('cfg', sort=False))
    + '. Epochs 0-1 (MSE > 0.5) are outside the plotted range.'), CAP)
  return name


if __name__ == '__main__':
  for fn in (f01_study_area, f02_nse_aridity, fs_nse_models, fs_nse_diff, fs_diagnostics, fs_learning_curves):
    print(fn.__name__, '->', fn())
