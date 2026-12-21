# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Per-tower attributions along aridity: IG (transformer) vs TreeSHAP (GBM).

Inputs : metrics/attributions/{ig_records_embfix_s14x,shap_records_gbm_s14x}_{eval,test}.parquet
         data/station_info_lu.csv (AI, land-use type)
Ensemble attributions = member mean (IG and SHAP are linear in the model
output, so this is the attribution of the ensemble-mean prediction).
Importance per tower = mean |attribution| per input over the tower's records,
summed within input groups and expressed as a share of the tower's total, so
the two models (different references and scales) are compared on shares.

Outputs (this folder):
  attr_group_shares_by_site.csv, attr_group_shares_vs_aridity.png
  attr_soil_moisture_depth.png, attr_lag_profiles.png
  attr_group_shares_overall.csv, attr_aridity_correlations.csv
  attr_dryland_underestimation.csv   (towers where the transformer underestimates peaks)
"""
import glob
import os
import re

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

import _paths as P

HERE = P.out_dir('aridity')   # outputs: DATA_ROOT/metrics/model_eval/aridity/
ROOT = P.DATA_ROOT
ATTR = os.path.join(ROOT, 'metrics', 'attributions')
STATIONS = P.STATIONS
KEYS = ['site_id', 'date', 'landsat']
META = KEYS + ['y_pred', 'f_base', 'expected_value']
PRIOR_DAYS = 31

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
MODEL_COLOR = {'transformer': '#2a78d6', 'gbm': '#eb6834'}
MODEL_LABEL = {'transformer': 'Transformer (IG)', 'gbm': 'Gradient boosting (SHAP)'}
CLASS_ORDER = ['R, AI<0.30', 'R, AI>=0.30', 'F', 'C', 'W']
CLASS_COLOR = dict(zip(CLASS_ORDER, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                     'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK})

SOILM = ['soilm_0_10cm', 'soilm_10_40cm', 'soilm_40_200cm']
SOILM_LABEL = dict(zip(SOILM, ['0-10 cm', '10-40 cm', '40-200 cm']))
ATMOS = ['tmax', 'tmin', 'eto', 'surface_solar_radiation_downwards_sum',
         'surface_thermal_radiation_downwards_sum', 'u_component_of_wind_10m',
         'v_component_of_wind_10m', 'surface_pressure', 'vp', 'vpd']
GROUP_ORDER = ['Landsat bands + VIs', 'AlphaEarth', 'Soil properties', 'Location + climate normals',
               'Season (day of year)', 'Weather (excl. precip.)', 'Precipitation', 'Soil moisture']
LAG_VARS = {'Soil moisture': SOILM, 'Precipitation': ['precipitation'], 'VPD': ['vpd'],
            'Reference ET (eto)': ['eto']}


def style(ax, grid_axis='y'):
  ax.set_facecolor(SURFACE)
  for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
  ax.tick_params(length=0)
  ax.grid(axis=grid_axis, color=GRID, lw=0.7)
  ax.set_axisbelow(True)


def parse(col):
  """input name -> (group, variable, lag or None)."""
  m = re.match(r'^(.*)_(\d+)$', col)
  if m and m.group(1) in ATMOS + SOILM + ['precipitation', 'dt_cos', 'dt_sin']:
    var, lag = m.group(1), int(m.group(2))
    if var in SOILM:
      return 'Soil moisture', var, lag
    if var == 'precipitation':
      return 'Precipitation', var, lag
    if var in ('dt_cos', 'dt_sin'):
      return 'Season (day of year)', var, lag
    return 'Weather (excl. precip.)', var, lag
  if re.match(r'^a\d\d$', col):
    return 'AlphaEarth', col, None
  if re.match(r'^(clay|sand|silt|bdod|cec|phh2o|ocd|soc|nitrogen)_lyr\d$', col):
    return 'Soil properties', col, None
  if col in ('latitude', 'elevation', 'clim_prec', 'clim_tavg', 'clim_tmax', 'clim_tmin'):
    return 'Location + climate normals', col, None
  if col.startswith('lt_'):
    return 'Sensor', col, None
  return 'Landsat bands + VIs', col, None


def load_model(prefix):
  """Ensemble (member-mean) signed attributions for eval + test."""
  out = []
  for split in ('eval', 'test'):
    files = sorted(glob.glob(os.path.join(ATTR, f'{prefix}_s14?_{split}.parquet')))
    frames = [pd.read_parquet(f).set_index(KEYS) for f in files]
    cols = [c for c in frames[0].columns if c not in META]
    mean = sum(f[cols] for f in frames) / len(frames)
    out.append(mean.reset_index())
  return pd.concat(out, ignore_index=True)


def site_importance(attr):
  """Per tower: mean |attribution| per input (towers x inputs)."""
  cols = [c for c in attr.columns if c not in KEYS]
  return attr[cols].abs().groupby(attr.site_id).mean()


def group_shares(imp):
  groups = pd.Series({c: parse(c)[0] for c in imp.columns})
  g = imp.T.groupby(groups).sum().T
  g = g.drop(columns=[c for c in g.columns if c == 'Sensor'])
  return g.div(g.sum(axis=1), axis=0)[GROUP_ORDER]


def lag_profiles(imp, variables):
  """Per tower: share of the tower total for each lag 0..31 of the variables (summed)."""
  total = imp.drop(columns=[c for c in imp.columns if c.startswith('lt_')]).sum(axis=1)
  cols = {lag: [f'{v}_{lag}' for v in variables if f'{v}_{lag}' in imp.columns]
          for lag in range(PRIOR_DAYS + 1)}
  prof = pd.DataFrame({lag: imp[c].sum(axis=1) for lag, c in cols.items()})
  return prof.div(total, axis=0)


def aridity_class(lu, ai):
  if lu == 'R':
    return 'R, AI<0.30' if ai < 0.30 else 'R, AI>=0.30'
  return lu


def main():
  st = pd.read_csv(STATIONS, index_col=0).rename(columns={'Site ID': 'site_id', 'type': 'lu'})
  st = st.set_index('site_id')[['lu', 'AI', 'General classification']]
  st['cls'] = [aridity_class(l, a) for l, a in zip(st.lu, st.AI)]

  imps, shares = {}, {}
  for model, prefix in (('transformer', 'ig_records_embfix'), ('gbm', 'shap_records_gbm')):
    imps[model] = site_importance(load_model(prefix))
    shares[model] = group_shares(imps[model])
  rows = []
  for model, sh in shares.items():
    d = sh.join(st)
    d.insert(0, 'model', model)
    rows.append(d.reset_index())
  long = pd.concat(rows, ignore_index=True)
  long.to_csv(os.path.join(HERE, 'attr_group_shares_by_site.csv'), index=False)

  # overall (mean of tower shares) and correlation with AI
  overall = pd.DataFrame({m: sh.mean() for m, sh in shares.items()})
  overall.to_csv(os.path.join(HERE, 'attr_group_shares_overall.csv'))
  print('mean share of attribution per input group (52 held-out towers)\n'
        + (100 * overall).round(1).to_string())
  corr = []
  for model, sh in shares.items():
    d = sh.join(st)
    for subset, mask in (('R+F', d.lu.isin(['R', 'F'])), ('all', d.lu.notna())):
      for g in GROUP_ORDER + ['SM 0-10', 'SM 10-40', 'SM 40-200']:
        if g.startswith('SM'):
          var = SOILM[['SM 0-10', 'SM 10-40', 'SM 40-200'].index(g)]
          cols = [c for c in imps[model].columns if c.startswith(var + '_')]
          tot = imps[model].drop(columns=[c for c in imps[model].columns if c.startswith('lt_')]).sum(axis=1)
          val = (imps[model][cols].sum(axis=1) / tot).reindex(d.index)
        else:
          val = d[g]
        r, p = spearmanr(d.AI[mask], val[mask])
        corr.append({'model': model, 'towers': subset, 'n': int(mask.sum()), 'group': g,
                     'spearman_vs_AI': r, 'p': p})
  corr = pd.DataFrame(corr)
  corr.to_csv(os.path.join(HERE, 'attr_aridity_correlations.csv'), index=False)
  print('\nSpearman correlation of attribution share with AI (rangelands + forests)\n'
        + corr[corr.towers == 'R+F'].pivot(index='group', columns='model',
                                            values='spearman_vs_AI').round(2).to_string())

  # ---- figure 1: group shares vs AI --------------------------------------------
  fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), facecolor=SURFACE, sharex=True,
                           gridspec_kw={'hspace': 0.38, 'wspace': 0.25})
  for ax, g in zip(axes.flat, GROUP_ORDER):
    style(ax, 'both')
    for model, sh in shares.items():
      d = sh.join(st)
      rf = d.lu.isin(['R', 'F'])
      ax.plot(d.AI[rf], 100 * d[g][rf], 'o', ms=6, color=MODEL_COLOR[model], mec=SURFACE,
              mew=0.8, label=MODEL_LABEL[model])
      ax.plot(d.AI[~rf], 100 * d[g][~rf], 'o', ms=6, mfc=SURFACE, mec=MODEL_COLOR[model],
              mew=1.2, label=f'{MODEL_LABEL[model]}, C/W towers')
      r = corr[(corr.model == model) & (corr.towers == 'R+F') & (corr.group == g)].spearman_vs_AI.iat[0]
      ax.text(0.98, 0.95 - 0.09 * list(shares).index(model), f"{'Transformer' if model == 'transformer' else 'GBM'} ρ {r:+.2f}",
              transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color=INK2)
    ax.set_title(g, loc='left', fontsize=9.5, color=INK)
  for ax in axes[1]:
    ax.set_xlabel('Aridity index (P/PET)')
  for ax in axes[:, 0]:
    ax.set_ylabel('Share of attribution (%)')
  h, l = axes[0, 0].get_legend_handles_labels()
  fig.legend(h, l, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
  fig.text(0.5, -0.08, 'Per held-out tower: mean |attribution| per input, summed by group, as a share of '
           'the tower total. Filled = rangelands/forests (ρ = Spearman with AI over these 31 towers); '
           'hollow = croplands/wetlands.',
           ha='center', fontsize=8, color=INK2)
  fig.savefig(os.path.join(HERE, 'attr_group_shares_vs_aridity.png'), dpi=300,
              bbox_inches='tight', facecolor=SURFACE)
  plt.close(fig)

  # ---- figure 2: soil-moisture importance by depth vs AI ------------------------
  fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), facecolor=SURFACE, sharey=True,
                           gridspec_kw={'wspace': 0.08})
  for ax, var in zip(axes, SOILM):
    style(ax, 'both')
    for model, imp in imps.items():
      tot = imp.drop(columns=[c for c in imp.columns if c.startswith('lt_')]).sum(axis=1)
      val = imp[[c for c in imp.columns if c.startswith(var + '_')]].sum(axis=1) / tot
      d = st.join(val.rename('v'), how='inner')
      ax.plot(d.AI, 100 * d.v, 'o', ms=6, color=MODEL_COLOR[model], mec=SURFACE, mew=0.8,
              label=MODEL_LABEL[model])
    ax.set_title(f'Soil moisture {SOILM_LABEL[var]} (all lags)', loc='left', color=INK)
    ax.set_xlabel('Aridity index (P/PET)')
  axes[0].set_ylabel('Share of attribution (%)')
  axes[0].legend(frameon=False, fontsize=8)
  fig.savefig(os.path.join(HERE, 'attr_soil_moisture_depth.png'), dpi=300,
              bbox_inches='tight', facecolor=SURFACE)
  plt.close(fig)

  # ---- figure 3: lag profiles by aridity class ----------------------------------
  fig, axes = plt.subplots(2, len(LAG_VARS), figsize=(15, 6.2), facecolor=SURFACE,
                           gridspec_kw={'hspace': 0.35, 'wspace': 0.22})
  for i, model in enumerate(imps):
    for j, (name, variables) in enumerate(LAG_VARS.items()):
      ax = axes[i, j]
      style(ax, 'both')
      prof = lag_profiles(imps[model], variables).join(st.cls)
      for cls in CLASS_ORDER:
        p = prof[prof.cls == cls].drop(columns='cls')
        if len(p):
          ax.plot(p.columns, 100 * p.mean(), '-', lw=2, color=CLASS_COLOR[cls],
                  label=f'{cls} ({len(p)})')
      ax.set_title(f'{name}: {MODEL_LABEL[model]}', loc='left', fontsize=9, color=INK)
      if i == 1:
        ax.set_xlabel('Lag (days before the overpass)')
      if j == 0:
        ax.set_ylabel('Share of attribution (%)')
  axes[0, 0].legend(frameon=False, fontsize=7.5)
  fig.text(0.5, 0.0, 'Mean over towers in each class of the per-lag share of the tower total '
           '(soil moisture: 3 layers summed). Y scales differ between panels.',
           ha='center', fontsize=8, color=INK2)
  fig.savefig(os.path.join(HERE, 'attr_lag_profiles.png'), dpi=300, bbox_inches='tight',
              facecolor=SURFACE)
  plt.close(fig)

  # ---- dryland towers where the transformer underestimates peaks ----------------
  ps = pd.read_csv(os.path.join(HERE, 'per_site_metrics.csv')).set_index('site_id')
  focus = ['ET_1', 'US-LS1', 'US-Rwf']
  dry = st[(st.lu == 'R') & (st.AI < 0.45)].index.intersection(shares['transformer'].index)
  rows = []
  for model, sh in shares.items():
    for s in focus:
      rows.append({'model': model, 'towers': s, 'bias_transformer': ps.bias_transformer.get(s),
                   **(100 * sh.loc[s]).round(1).to_dict()})
    rows.append({'model': model, 'towers': f'other dry rangelands ({len(dry) - len(focus)})',
                 **(100 * sh.loc[dry.difference(focus)].mean()).round(1).to_dict()})
  foc = pd.DataFrame(rows)
  foc.to_csv(os.path.join(HERE, 'attr_dryland_underestimation.csv'), index=False)
  print('\nattribution shares (%) at the dryland towers where the transformer underestimates peaks\n'
        + foc.to_string(index=False))


if __name__ == '__main__':
  main()
