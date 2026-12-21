# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Lag effects and day-0 Landsat effects per ecosystem x aridity cell.

Held-out towers (validation + test). Ecosystem from the station table
(Grassland, Shrubland, Forest = evergreen + mixed, Cropland, Wetland); aridity
class from AI = P/PET (UNEP-based): arid AI < 0.2 (hyper-arid + arid), semi-arid
0.2 <= AI < 0.5, subhumid/humid AI >= 0.5. Cells with >= 3 towers get 95%
tower-bootstrap CIs (resampling towers within the cell); cells with 1-2 towers
are reported as individual tower values only.

Two lines of evidence per analysis:
  what the model uses  : Expected Gradients (transformer, 3-member mean) and
                         interventional TreeSHAP (GBM, 3-seed mean), with the
                         signed-within-bin lag method of lag_bins.py;
  what the model needs : retraining ablations (3-seed ensembles) vs the
                         retrained full model; record-weighted delta MSE per
                         cell (transformed space), as % of the cell's full-model
                         MSE, and delta RMSE in mm/day.

1. Lag effects: weather lag profile (14 weather / soil-moisture variables; also
   precipitation, VPD, soil moisture), memory contribution (share of weather
   attribution from lags >= 1, >= 3), and the look-back-window ablations
   W21 ... W0 (weather removed beyond day k).
2. Day-0 Landsat effects: attribution share of the Landsat observation
   (reflectance bands, VIs, surface temperature) and the ablations L (Landsat
   observation removed) and LST (surface temperature removed).

Outputs (DATA_ROOT/metrics/model_eval/cell_effects/): cell_counts.csv,
cell_lag_attribution.csv, cell_lag_ablation.csv, cell_landsat.csv,
cell_lag_effects.png, cell_landsat_effects.png.
"""
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import _paths as P
import attribution_analysis as aa

HERE = P.out_dir('cell_effects')
N_BOOT = 2000
RNG = np.random.default_rng(23)
MIN_TOWERS = 3
TRF_PREFIX, GBM_PREFIX = 'eg_records_embfix', 'shapi_records_gbm'

ECO = {'Grasslands': 'Grassland', 'Shrublands': 'Shrubland', 'Evergreen Forests': 'Forest',
       'Mixed Forests': 'Forest', 'Croplands': 'Cropland', 'Wetland/Riparian': 'Wetland'}
ECO_ORDER = ['Grassland', 'Shrubland', 'Forest', 'Cropland', 'Wetland']
ARID_ORDER = ['arid', 'semi-arid', 'humid']
ARID_LABEL = {'arid': 'arid (AI < 0.2)', 'semi-arid': 'semi-arid (0.2-0.5)', 'humid': 'subhumid/humid (AI >= 0.5)'}

BINS = {'0': [0], '1': [1], '2': [2], '3-7': list(range(3, 8)), '8-31': list(range(8, 32))}
# weather variables; wind u and v treated as one variable (signed sums over both)
WEATHER_VARS = {
  'precipitation': ['precipitation'], 'shortwave': ['surface_solar_radiation_downwards_sum'],
  'longwave': ['surface_thermal_radiation_downwards_sum'], 'vpd': ['vpd'], 'vp': ['vp'], 'eto': ['eto'],
  'tmax': ['tmax'], 'tmin': ['tmin'], 'wind': ['u_component_of_wind_10m', 'v_component_of_wind_10m'],
  'pressure': ['surface_pressure'],
  'soilm_0_10': ['soilm_0_10cm'], 'soilm_10_40': ['soilm_10_40cm'], 'soilm_40_200': ['soilm_40_200cm'],
}
PROFILE_SETS = {
  'weather (14 variables)': list(WEATHER_VARS),
  'precipitation': ['precipitation'],
  'VPD': ['vpd'],
  'soil moisture (3 layers)': ['soilm_0_10', 'soilm_10_40', 'soilm_40_200'],
}
MEMORY_SETS = {
  'weather (11 variables)': [v for v in WEATHER_VARS if not v.startswith('soilm')],
  'weather + soil moisture (14)': list(WEATHER_VARS),
}
WINDOWS = ['W21', 'W14', 'W7', 'W3', 'W1', 'W0']
WINDOW_LABEL = {'W21': 'k = 21', 'W14': 'k = 14', 'W7': 'k = 7', 'W3': 'k = 3', 'W1': 'k = 1', 'W0': 'k = 0'}
LANDSAT = {'reflectance bands': ['blue', 'green', 'red', 'nir', 'swir_1', 'swir_2'],
           'vegetation indices': ['evi', 'ndti', 'ndviv'],
           'surface temperature': ['surface_temperature']}

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
MODEL_COLOR = {'transformer': '#2a78d6', 'gbm': '#eb6834'}
MODEL_LABEL = {'transformer': 'Transformer (expected gradients)', 'gbm': 'Gradient boosting (interventional SHAP)'}
ABL_COLOR = {'L': '#52514e', 'LST': '#e87ba4'}   # LST matches its colour in the composition panel
ABL_LABEL = {'L': 'Landsat observation removed (L)', 'LST': 'surface temperature removed (LST)'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.edgecolor': GRID,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})


# ==============================================================================
# Cells
# ==============================================================================
def arid_class(ai):
  return 'arid' if ai < 0.2 else ('semi-arid' if ai < 0.5 else 'humid')


def towers():
  """Held-out towers with ecosystem, aridity class and cell label."""
  st = pd.read_csv(P.STATIONS, index_col=0).rename(columns={'Site ID': 'site_id'})
  held = set()
  for split in ('eval', 'test'):
    held |= set(pd.read_parquet(newest('abl_FULL_ens', split), columns=['site_id']).site_id)
  st = st[st.site_id.isin(held)].copy()
  st['eco'] = st['General classification'].map(ECO)
  st['arid'] = st.AI.map(arid_class)
  st['cell'] = st.eco + ' | ' + st.arid
  return st.set_index('site_id')[['eco', 'arid', 'cell', 'AI', 'General classification']]


def cell_order(st):
  """Non-empty cells, ecosystem-major, with tower counts."""
  out = []
  for e in ECO_ORDER:
    for a in ARID_ORDER:
      n = int(((st.eco == e) & (st.arid == a)).sum())
      if n:
        out.append((f'{e} | {a}', e, a, n))
  return out


def newest(tag, split):
  pat = re.compile(rf'^record_table_{re.escape(tag)}_{split}_\d{{8}}\.parquet$')
  files = sorted(f for f in os.listdir(P.SB_DIR) if pat.match(f))
  if not files:
    raise FileNotFoundError(f'{tag} {split}')
  return os.path.join(P.SB_DIR, files[-1])


def boot(values, weights=None):
  """Mean (weighted by `weights`, e.g. record counts) and 95% tower-bootstrap CI."""
  v = np.asarray(values, float)
  w = np.ones_like(v) if weights is None else np.asarray(weights, float)
  m = float((v * w).sum() / w.sum())
  if len(v) < MIN_TOWERS:
    return m, np.nan, np.nan
  idx = RNG.integers(0, len(v), (N_BOOT, len(v)))
  b = (v[idx] * w[idx]).sum(1) / w[idx].sum(1)
  return m, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ==============================================================================
# Attribution: lag profiles, memory, Landsat shares (per tower)
# ==============================================================================
def tower_attribution(prefix):
  """Per tower: binned per-day lag shares (set x bin), memory contributions and
  Landsat shares, all as fractions of the tower's total attribution."""
  attr = aa.load_model(prefix)
  imp = aa.site_importance(attr)
  total = imp.drop(columns=[c for c in imp.columns if c.startswith('lt_')]).sum(axis=1)
  # per variable and bin: |sum of signed attributions over the bin's lags| per record -> tower mean
  vb = {}
  for v, comps in WEATHER_VARS.items():
    for b, lags in BINS.items():
      cols = [f'{c}_{l}' for c in comps for l in lags]
      vb[(v, b)] = attr[cols].sum(axis=1).abs().groupby(attr.site_id).mean()
  prof = []
  for name, vs in PROFILE_SETS.items():
    for b, lags in BINS.items():
      val = sum(vb[(v, b)] for v in vs) / len(lags) / total
      prof.append(pd.DataFrame({'site_id': val.index, 'set': name, 'bin': b, 'share_per_day': val.values}))
  mem = []
  for name, vs in MEMORY_SETS.items():
    tot = sum(vb[(v, b)] for v in vs for b in BINS)
    for k in (1, 3):
      deep = sum(vb[(v, b)] for v in vs for b, lags in BINS.items() if min(lags) >= k)
      mem.append(pd.DataFrame({'site_id': tot.index, 'set': name, 'k': k,
                               'memory_pct': (100 * deep / tot).values}))
  land = {name: imp[cols].sum(axis=1) / total for name, cols in LANDSAT.items()}
  land['Landsat observation (total)'] = sum(land.values())
  land = pd.DataFrame({k: 100 * v for k, v in land.items()}).rename_axis('site_id').reset_index()
  return pd.concat(prof, ignore_index=True), pd.concat(mem, ignore_index=True), land


# ==============================================================================
# Ablations: per-tower SSE (transformed) and SE (mm/day) for each config
# ==============================================================================
def tower_errors(cfgs, prefix='abl'):
  """Per tower and config: n, SSE (transformed space), SSE (mm/day, smearing-corrected).
  prefix: 'abl' (transformer ablations) or 'abl_gbm' (gradient-boosting ablations)."""
  rows = []
  for split in ('eval', 'test'):
    full = pd.read_parquet(newest(f'{prefix}_FULL_ens', split))[['key', 'site_id', 'y_true', 'y_true_mm', 'y_pred', 'y_pred_mmsm']]
    for cfg in ['FULL'] + cfgs:
      t = full if cfg == 'FULL' else pd.read_parquet(newest(f'{prefix}_{cfg}_ens', split))[['key', 'y_true', 'y_pred', 'y_pred_mmsm']]
      m = full[['key', 'site_id', 'y_true', 'y_true_mm']].merge(t, on='key', suffixes=('', '_c'), validate='one_to_one')
      if len(m) != len(full) or (cfg != 'FULL' and not np.allclose(m.y_true, m.y_true_c)):
        raise RuntimeError(f'{cfg} {split}: records or y_true differ from FULL')
      g = pd.DataFrame({'site_id': m.site_id, 'se': (m.y_pred - m.y_true) ** 2,
                        'se_mm': (m.y_pred_mmsm - m.y_true_mm) ** 2})
      a = g.groupby('site_id').agg(n=('se', 'size'), sse=('se', 'sum'), sse_mm=('se_mm', 'sum')).reset_index()
      a['cfg'] = cfg
      rows.append(a)
  return pd.concat(rows, ignore_index=True)


def ablation_by_cell(err, cfgs, st, cells):
  """Record-weighted delta MSE (cfg - FULL) per cell, % of FULL MSE, delta RMSE mm/day."""
  full = err[err.cfg == 'FULL'].set_index('site_id')
  rows = []
  for cfg in cfgs:
    c = err[err.cfg == cfg].set_index('site_id').reindex(full.index)
    for cell, e, a, n in cells:
      sites = st.index[st.cell == cell]
      nn = full.loc[sites, 'n'].to_numpy(float)
      s_f, s_c = full.loc[sites, 'sse'].to_numpy(), c.loc[sites, 'sse'].to_numpy()
      m_f, m_c = full.loc[sites, 'sse_mm'].to_numpy(), c.loc[sites, 'sse_mm'].to_numpy()
      stat = lambda i: ((s_c[i].sum() - s_f[i].sum()) / nn[i].sum(),
                        100 * (s_c[i].sum() - s_f[i].sum()) / s_f[i].sum(),
                        np.sqrt(m_c[i].sum() / nn[i].sum()) - np.sqrt(m_f[i].sum() / nn[i].sum()))
      all_i = np.arange(len(sites))
      d, pct, drmse = stat(all_i)
      row = {'cfg': cfg, 'cell': cell, 'eco': e, 'arid': a, 'n_towers': n, 'n_records': int(nn.sum()),
             'mse_full': s_f.sum() / nn.sum(), 'd_mse': d, 'd_mse_pct': pct, 'd_rmse_mm': drmse}
      if n >= MIN_TOWERS:
        b = np.array([stat(RNG.integers(0, n, n)) for _ in range(N_BOOT)])
        for j, k in enumerate(('d_mse', 'd_mse_pct', 'd_rmse_mm')):
          row[f'{k}_lo'], row[f'{k}_hi'] = np.percentile(b[:, j], [2.5, 97.5])
        row['significant'] = bool(row['d_mse_lo'] > 0 or row['d_mse_hi'] < 0)
      else:
        row['significant'] = np.nan
        row['tower_d_mse_pct'] = '; '.join(
          f'{s}: {100 * (c.loc[s, "sse"] - full.loc[s, "sse"]) / full.loc[s, "sse"]:+.0f}%' for s in sites)
      rows.append(row)
  return pd.DataFrame(rows)


def summarise_attr(df, keys, value, st, cells):
  df = df.assign(cell=df.site_id.map(st.cell))
  rows = []
  for cell, e, a, n in cells:
    g = df[df.cell == cell]
    for k, gg in g.groupby(keys if len(keys) > 1 else keys[0]):
      k = k if isinstance(k, tuple) else (k,)
      m, lo, hi = boot(gg[value])
      row = {**dict(zip(keys, k)), 'cell': cell, 'eco': e, 'arid': a, 'n_towers': n, 'mean': m, 'lo': lo, 'hi': hi}
      if n < MIN_TOWERS:
        row['tower_values'] = '; '.join(f'{s}: {v:.3g}' for s, v in zip(gg.site_id, gg[value]))
      rows.append(row)
  return pd.DataFrame(rows)


# ==============================================================================
# Figures
# ==============================================================================
def style(ax, grid='x'):
  ax.set_facecolor(SURFACE)
  for s in ('top', 'right', 'left'):
    ax.spines[s].set_visible(False)
  ax.tick_params(length=0)
  if grid:
    ax.grid(axis=grid, color=GRID, lw=0.7)
  ax.set_axisbelow(True)


def row_labels(cells):
  return [f'{e}, {a}  ({n})' + ('' if n >= MIN_TOWERS else ' *') for _, e, a, n in cells]


def eco_separators(ax, cells, horizontal=True):
  prev = None
  for i, (_, e, _, _) in enumerate(cells):
    if prev is not None and e != prev:
      ax.axhline(i - 0.5, color=INK2, lw=0.6, alpha=0.5)
    prev = e


def dot_panel(ax, summ, cells, series, colors, labels, value_fmt=None, offs=None, tower_df=None, tower_col=None,
              markers=None):
  """Dot + CI per cell for several series; 1-2 tower cells as hollow tower points."""
  style(ax)
  offs = offs or dict(zip(series, np.linspace(-0.18, 0.18, len(series)) if len(series) < 4
                          else np.linspace(-0.3, 0.3, len(series))))
  markers = markers or {s_: 'o' for s_ in series}
  for i, (cell, e, a, n) in enumerate(cells):
    for s in series:
      r = summ[(summ.cell == cell) & (summ.series == s)]
      if r.empty:
        continue
      r = r.iloc[0]
      y = i + offs[s]
      if n >= MIN_TOWERS:
        ax.plot([r.lo, r.hi], [y, y], color=colors[s], lw=1.8, solid_capstyle='round', zorder=2)
        ax.plot(r['mean'], y, markers[s], ms=6, color=colors[s], mec=SURFACE, mew=1.0, zorder=3)
      else:
        tv = tower_df[(tower_df.cell == cell) & (tower_df.series == s)][tower_col]
        ax.plot(tv, [y] * len(tv), markers[s], ms=5.5, mfc=SURFACE, mec=colors[s], mew=1.3, zorder=3)
  for s in series:
    ax.plot([], [], markers[s], ms=6, color=colors[s], mec=SURFACE, label=labels[s])
  ax.set_yticks(range(len(cells)), row_labels(cells))
  ax.set_ylim(len(cells) - 0.5, -0.5)
  eco_separators(ax, cells)


def heat_panel(ax, mat, cells, cols, col_labels, cmap, norm, fmt, sig=None, small=None):
  ax.set_facecolor(SURFACE)
  im = ax.imshow(mat, aspect='auto', cmap=cmap, norm=norm)
  for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
      v = mat[i, j]
      if np.isnan(v):
        continue
      txt = fmt(v) + ('*' if sig is not None and sig[i, j] else '')
      rgba = im.cmap(im.norm(v))
      lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
      color = INK if lum > 0.55 else SURFACE
      ax.text(j, i, txt, ha='center', va='center', fontsize=7.2, color=color,
              style='italic' if (small is not None and small[i]) else 'normal')
  ax.set_xticks(range(len(cols)), col_labels)
  ax.set_yticks(range(len(cells)), [])
  ax.tick_params(length=0)
  for s in ax.spines.values():
    s.set_visible(False)
  eco_separators(ax, cells)
  return im


MODEL_ROW = {'transformer': 'Transformer', 'gbm': 'Gradient boosting'}
ATTR_NAME = {'transformer': 'expected gradients', 'gbm': 'interventional SHAP'}


def letter(ax, txt):
  ax.text(-0.02, 1.03, txt, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom', ha='right')


def row_title(ax, model):
  ax.set_title(f'{MODEL_ROW[model]}', loc='left', fontsize=9.5, color=INK, pad=6)


def plot_lags(mem, prof, abl, cells, fname):
  """Rows: transformer, gradient boosting. Columns: memory contribution
  (attribution), weather lag profile (attribution), look-back ablations."""
  models = ['transformer', 'gbm']
  fig, axes = plt.subplots(2, 3, figsize=(14.5, 12.0), facecolor=SURFACE,
                           gridspec_kw={'width_ratios': [1.0, 0.95, 1.1], 'wspace': 0.06, 'hspace': 0.32})
  small = [n < MIN_TOWERS for *_r, n in cells]
  # memory contribution
  m = mem[(mem.set == 'weather (11 variables)') & (mem.k == 1)].rename(columns={'model': 'series'})
  xlo = np.floor(np.nanmin(TOWER_MEM.memory_pct) / 5) * 5 - 2
  xhi = np.ceil(np.nanmax(TOWER_MEM.memory_pct) / 5) * 5 + 2
  # lag profiles (shared log colour scale)
  pm = {}
  for model in models:
    pp = prof[(prof.model == model) & (prof.set == 'weather (14 variables)')]
    mat = np.full((len(cells), len(BINS)), np.nan)
    for i, (cell, *_r) in enumerate(cells):
      for j, b in enumerate(BINS):
        r = pp[(pp.cell == cell) & (pp.bin == b)]
        if len(r):
          mat[i, j] = 100 * r['mean'].iat[0]
    pm[model] = mat
  plo = np.log10(min(np.nanmin(v) for v in pm.values()))
  phi = np.log10(max(np.nanmax(v) for v in pm.values()))
  seq = LinearSegmentedColormap.from_list('seq', ['#f3f6fb', '#9cc0ea', '#2a78d6', '#123f78'])
  # ablations (shared diverging scale)
  am, sg = {}, {}
  for model in models:
    a = abl[abl.model == model]
    mat = np.full((len(cells), len(WINDOWS)), np.nan)
    sig = np.zeros_like(mat, dtype=bool)
    for i, (cell, *_r) in enumerate(cells):
      for j, w in enumerate(WINDOWS):
        r = a[(a.cell == cell) & (a.cfg == w)]
        if len(r):
          mat[i, j] = r.d_mse_pct.iat[0]
          sig[i, j] = bool(r.significant.iat[0] is True or r.significant.iat[0] == True)
    am[model], sg[model] = mat, sig
  lim = np.nanmax([np.nanmax(np.abs(v)) for v in am.values() if np.isfinite(v).any()])
  div = LinearSegmentedColormap.from_list('div', ['#2a78d6', '#e4e3df', '#eb6834'])
  letters = iter('abcdef')
  for row, model in enumerate(models):
    ax = axes[row, 0]
    dot_panel(ax, m, cells, [model], MODEL_COLOR, MODEL_LABEL, tower_df=TOWER_MEM, tower_col='memory_pct')
    ax.set_xlim(xlo, xhi)
    ax.set_xlabel('Memory contribution (%): weather attribution from lags >= 1 day')
    row_title(ax, model)
    letter(ax, next(letters))
    ax = axes[row, 1]
    heat_panel(ax, np.log10(pm[model]), cells, list(BINS), ['0', '1', '2', '3-7', '8-31'], seq,
               plt.Normalize(plo, phi), lambda v: f'{10 ** v:.2f}' if 10 ** v < 10 else f'{10 ** v:.0f}', small=small)
    ax.set_xlabel('Lag bin (days before overpass)\nweather attribution per day (% of total)')
    letter(ax, next(letters))
    ax = axes[row, 2]
    if np.isfinite(am[model]).any():
      heat_panel(ax, am[model], cells, WINDOWS, [WINDOW_LABEL[w] for w in WINDOWS], div,
                 TwoSlopeNorm(0, -lim, lim), lambda v: f'{v:+.0f}', sig=sg[model], small=small)
      ax.set_xlabel('Retrained without weather beyond day k\nchange in MSE vs full model (%)')
    else:
      ax.axis('off')
      ax.text(0.5, 0.5, 'ablations not available', ha='center', va='center', transform=ax.transAxes, color=INK2)
    letter(ax, next(letters))
  fig.text(0.5, 0.045, 'Held-out towers; rows of each panel = ecosystem, aridity class (number of towers). * after a row '
           'label: 1-2 towers, shown as individual towers (hollow markers in a, d; italic values in b, c, e, f), no confidence '
           'interval.\na, d: mean memory contribution with 95% tower-bootstrap CI (transformer: expected gradients; gradient '
           'boosting: interventional SHAP). b, e: share of total attribution per day in each lag bin (same colour scale).\n'
           'c, f: record-weighted change in MSE (transformed space) of the model retrained without weather beyond day k vs '
           'the same model retrained with all inputs (3-seed ensembles); * = 95% tower-bootstrap CI excludes 0; orange = '
           'removing the lags hurts (same colour scale).', ha='center', va='top', fontsize=7.5, color=INK2)
  fig.savefig(os.path.join(HERE, fname), dpi=300, bbox_inches='tight', facecolor=SURFACE)
  plt.close(fig)


def plot_landsat(land, abl, cells, fname):
  """Rows: transformer, gradient boosting. Columns: Landsat attribution share,
  its composition, retraining ablations L and LST."""
  from matplotlib.patches import Patch
  models = ['transformer', 'gbm']
  fig, axes = plt.subplots(2, 3, figsize=(14.5, 12.0), facecolor=SURFACE,
                           gridspec_kw={'width_ratios': [1.0, 1.0, 1.1], 'wspace': 0.08, 'hspace': 0.32})
  a = land[land.component == 'Landsat observation (total)'].rename(columns={'model': 'series'})
  share_hi = np.ceil(max(np.nanmax(a.hi), np.nanmax(TOWER_LAND.value)) / 5) * 5
  comp_col = {'reflectance bands': '#eda100', 'vegetation indices': '#1baf7a', 'surface temperature': '#e87ba4'}
  comp_hi = 0
  for model in models:
    tot = land[(land.model == model) & (land.component.isin(list(LANDSAT)))].groupby('cell')['mean'].sum()
    comp_hi = max(comp_hi, tot.max())
  xmin, xmax = -80, 230
  letters = iter('abcdef')
  for row, model in enumerate(models):
    # share
    ax = axes[row, 0]
    dot_panel(ax, a, cells, [model], MODEL_COLOR, MODEL_LABEL, tower_df=TOWER_LAND, tower_col='value')
    ax.set_xlim(0, share_hi)
    ax.set_xlabel('Share of attribution (%): day-0 Landsat observation')
    row_title(ax, model)
    letter(ax, next(letters))
    # composition
    ax = axes[row, 1]
    style(ax)
    for i, (cell, *_r) in enumerate(cells):
      left = 0.0
      for comp in LANDSAT:
        r = land[(land.cell == cell) & (land.model == model) & (land.component == comp)]
        if r.empty:
          continue
        v = r['mean'].iat[0]
        ax.barh(i, v, left=left, height=0.55, color=comp_col[comp], edgecolor=SURFACE, lw=0.8)
        left += v
    ax.set_yticks(range(len(cells)), [])
    ax.set_ylim(len(cells) - 0.5, -0.5)
    ax.set_xlim(0, np.ceil(comp_hi / 5) * 5)
    eco_separators(ax, cells)
    ax.set_xlabel('Share of attribution (%), mean over towers')
    letter(ax, next(letters))
    # ablations
    ax = axes[row, 2]
    b = abl[(abl.model == model) & abl.cfg.isin(['L', 'LST'])].assign(series=lambda d: d.cfg).rename(
      columns={'d_mse_pct': 'mean', 'd_mse_pct_lo': 'lo', 'd_mse_pct_hi': 'hi'})
    tw = TOWER_ABL[TOWER_ABL.series.str.startswith(model + ':')].assign(series=lambda d: d.series.str.split(':').str[1])
    if b.empty:
      ax.axis('off')
      ax.text(0.5, 0.5, 'ablations not available', ha='center', va='center', transform=ax.transAxes, color=INK2)
    else:
      dot_panel(ax, b, cells, ['L', 'LST'], ABL_COLOR, ABL_LABEL, tower_df=tw, tower_col='pct')
      ax.set_yticks(range(len(cells)), [])
      ax.axvline(0, color=INK2, lw=0.9, zorder=1)
      ax.set_xlim(xmin, xmax)
      offs = dict(zip(['L', 'LST'], np.linspace(-0.18, 0.18, 2)))
      for i, (cell, *_r) in enumerate(cells):
        for s_ in ('L', 'LST'):
          r = b[(b.cell == cell) & (b.series == s_)]
          if r.empty:
            continue
          r = r.iloc[0]
          vals = [r.hi] if pd.notna(r.get('hi')) else list(tw[(tw.cell == cell) & (tw.series == s_)].pct)
          top = max(vals + [r['mean']])
          if top > xmax:
            ax.annotate(f'{top:+.0f}%', xy=(xmax, i + offs[s_]), xytext=(xmax - 6, i + offs[s_] - 0.32),
                        ha='right', va='center', fontsize=6.5, color=INK2,
                        arrowprops=dict(arrowstyle='-|>', color=ABL_COLOR[s_], lw=1.0, shrinkA=0, shrinkB=0))
      ax.set_xlabel('Retrained without the input: change in MSE vs full model (%)')
    letter(ax, next(letters))
  # shared legends below the figure
  h1 = [Patch(facecolor=comp_col[c], edgecolor=SURFACE, label=c) for c in LANDSAT]
  h2 = [plt.Line2D([], [], marker='o', ls='', ms=6, color=ABL_COLOR[k], mec=SURFACE, label=ABL_LABEL[k]) for k in ('L', 'LST')]
  fig.legend(handles=h1, loc='lower center', bbox_to_anchor=(0.45, -0.005), ncol=3, frameon=False, fontsize=8,
             title='b, e: composition', title_fontsize=8)
  fig.legend(handles=h2, loc='lower center', bbox_to_anchor=(0.80, -0.005), ncol=2, frameon=False, fontsize=8,
             title='c, f: ablation', title_fontsize=8)
  fig.text(0.5, -0.045, 'Held-out towers; rows of each panel = ecosystem, aridity class (number of towers). * after a row '
           'label: 1-2 towers, shown as individual towers (hollow markers), no confidence interval.\na, d: share of total '
           'attribution going to the day-0 Landsat observation (6 reflectance bands, surface temperature, EVI, NDTI, NIRv), mean '
           'with 95% tower-bootstrap CI (transformer: expected gradients; gradient boosting: interventional SHAP); b, e: its '
           'composition.\nc, f: record-weighted change in MSE of the model retrained without the input vs the same model '
           'retrained with all inputs (3-seed ensembles), 95% tower-bootstrap CI; axis capped at +230%, arrows mark '
           'values beyond it.', ha='center', va='top', fontsize=7.5, color=INK2)
  fig.savefig(os.path.join(HERE, fname), dpi=300, bbox_inches='tight', facecolor=SURFACE)
  plt.close(fig)


# ==============================================================================
def main():
  global TOWER_MEM, TOWER_LAND, TOWER_ABL
  st = towers()
  cells = cell_order(st)
  pd.DataFrame(cells, columns=['cell', 'eco', 'arid', 'n_towers']).assign(
    towers=[', '.join(sorted(st.index[st.cell == c])) for c, *_ in cells]).to_csv(
    os.path.join(HERE, 'cell_counts.csv'), index=False)
  print('cells:', [(c, n) for c, _, _, n in cells])

  # attribution
  profs, mems, lands, tmem, tland = [], [], [], [], []
  for model, prefix in (('transformer', TRF_PREFIX), ('gbm', GBM_PREFIX)):
    prof, mem, land = tower_attribution(prefix)
    profs.append(summarise_attr(prof, ['set', 'bin'], 'share_per_day', st, cells).assign(model=model))
    mems.append(summarise_attr(mem, ['set', 'k'], 'memory_pct', st, cells).assign(model=model))
    ll = land.melt(id_vars='site_id', var_name='component', value_name='value')
    lands.append(summarise_attr(ll, ['component'], 'value', st, cells).assign(model=model))
    tm = mem[(mem.set == 'weather (11 variables)') & (mem.k == 1)].assign(series=model, cell=lambda d: d.site_id.map(st.cell))
    tmem.append(tm)
    tl = ll[ll.component == 'Landsat observation (total)'].assign(series=model, cell=lambda d: d.site_id.map(st.cell))
    tland.append(tl)
  prof, mem, land = (pd.concat(x, ignore_index=True) for x in (profs, mems, lands))
  TOWER_MEM, TOWER_LAND = pd.concat(tmem, ignore_index=True), pd.concat(tland, ignore_index=True)
  lag_attr = pd.concat([prof.assign(metric='share_per_day_fraction'),
                        mem.assign(metric='memory_pct', bin=mem.k.map(lambda k: f'>= {k}'))], ignore_index=True)
  lag_attr.to_csv(os.path.join(HERE, 'cell_lag_attribution.csv'), index=False)

  # ablations: transformer, and gradient boosting when its ablation tables exist
  cfgs = WINDOWS + ['L', 'LST']
  abls, ta = [], []
  for model, prefix in (('transformer', 'abl'), ('gbm', 'abl_gbm')):
    try:
      err = tower_errors(cfgs, prefix)
    except FileNotFoundError as exc:
      print(f'[info] {model} ablations not found ({exc}); shown as not available')
      continue
    abls.append(ablation_by_cell(err, cfgs, st, cells).assign(model=model))
    full = err[err.cfg == 'FULL'].set_index('site_id')
    for cfg in ('L', 'LST'):
      c = err[err.cfg == cfg].set_index('site_id')
      ta.append(pd.DataFrame({'site_id': full.index, 'series': f'{model}:{cfg}',
                              'pct': 100 * (c.loc[full.index, 'sse'] - full.sse) / full.sse}).assign(
        cell=lambda d: d.site_id.map(st.cell)))
  abl = pd.concat(abls, ignore_index=True)
  TOWER_ABL = pd.concat(ta, ignore_index=True)
  abl[abl.cfg.isin(WINDOWS)].to_csv(os.path.join(HERE, 'cell_lag_ablation.csv'), index=False)
  land_out = pd.concat([land.assign(evidence='attribution share (%)'),
                        abl[abl.cfg.isin(['L', 'LST'])].assign(evidence='ablation')], ignore_index=True)
  land_out.to_csv(os.path.join(HERE, 'cell_landsat.csv'), index=False)

  plot_lags(mem, prof, abl, cells, 'cell_lag_effects.png')
  plot_landsat(land, abl, cells, 'cell_landsat_effects.png')

  # console summary
  def fmt(r, k='d_mse_pct'):
    ci = '' if np.isnan(r.get(f'{k}_lo', np.nan)) else f' [{r[f"{k}_lo"]:+.0f}, {r[f"{k}_hi"]:+.0f}]'
    return f'{r[k]:+.0f}%{ci}{"*" if r.significant is True else ""}'
  for model, a in abl.groupby('model'):
    print(f'\nablation delta MSE (% of full) per cell: {model}')
    print(a.assign(v=a.apply(fmt, axis=1)).pivot(index='cell', columns='cfg', values='v')
          .reindex([c for c, *_ in cells])[WINDOWS + ['L', 'LST']].to_string())
  m1 = mem[(mem.set == 'weather (11 variables)') & (mem.k == 1)]
  print('\nmemory contribution (weather, lags >= 1, %)')
  print(m1.assign(v=m1.apply(lambda r: f"{r['mean']:.0f}" + ('' if np.isnan(r.lo) else f' [{r.lo:.0f}, {r.hi:.0f}]'), axis=1))
        .pivot(index='cell', columns='model', values='v').reindex([c for c, *_ in cells]).to_string())
  lt = land[land.component == 'Landsat observation (total)']
  print('\nLandsat observation share of attribution (%)')
  print(lt.assign(v=lt.apply(lambda r: f"{r['mean']:.1f}" + ('' if np.isnan(r.lo) else f' [{r.lo:.1f}, {r.hi:.1f}]'), axis=1))
        .pivot(index='cell', columns='model', values='v').reindex([c for c, *_ in cells]).to_string())
  print('\noutputs in', HERE)


if __name__ == '__main__':
  main()
