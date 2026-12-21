# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Lag importance in bins along aridity (method proposed by J. Andrade).

Per record, signed attributions are summed over the lags of a bin (0, 1, 2,
3-7, 8-31 days; wind = u and v components together) before taking the absolute
value; per tower the mean over records is divided by the bin's number of days
and expressed as a share of the tower's total attribution (sum over all inputs
of the mean |attribution|), so the two models are comparable. Groups: held-out
rangelands (AI < 0.15, 0.15-0.30, >= 0.30) and forests (AI < 0.65, >= 0.65);
mean over towers with a 95% tower-bootstrap CI.

Also a memory-contribution metric after Zhao et al. (2026, eq. 7): share of the
total |attribution| of a variable set coming from lags >= k (k = 1, 3), per
tower, then group means with bootstrap CIs. Our window is 32 days (Zhao: 365).

  python lag_bins.py   # default: EG / interventional SHAP; IG / TreeSHAP: --trf-prefix ig_records_embfix --gbm-prefix shap_records_gbm --tag ig

Outputs (DATA_ROOT/metrics/model_eval/results_main/): lag_bins_{tag}.csv,
lag_bins_transformer_{tag}.png, lag_bins_gbm_{tag}.png, memory_contribution_{tag}.csv.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _paths as P
import attribution_analysis as aa

HERE = P.out_dir('results_main')
N_BOOT = 2000
RNG = np.random.default_rng(11)
BINS = {'0': [0], '1': [1], '2': [2], '3-7': list(range(3, 8)), '8-31': list(range(8, 32))}
VARS = {
  'Precipitation': ['precipitation'],
  'Shortwave radiation': ['surface_solar_radiation_downwards_sum'],
  'VPD': ['vpd'],
  'Reference ET (ETo)': ['eto'],
  'Tmax': ['tmax'],
  'Tmin': ['tmin'],
  'Wind (u + v)': ['u_component_of_wind_10m', 'v_component_of_wind_10m'],
  'Soil moisture 0-10 cm': ['soilm_0_10cm'],
  'Soil moisture 10-40 cm': ['soilm_10_40cm'],
  'Soil moisture 40-200 cm': ['soilm_40_200cm'],
}
WEATHER = ['precipitation', 'surface_solar_radiation_downwards_sum', 'surface_thermal_radiation_downwards_sum',
           'vpd', 'vp', 'eto', 'tmax', 'tmin', 'u_component_of_wind_10m', 'v_component_of_wind_10m',
           'surface_pressure']
MEMORY_SETS = {'weather (11 variables)': WEATHER, 'precipitation': ['precipitation'], 'VPD': ['vpd'],
               'soil moisture (3 layers)': aa.SOILM}
GROUPS = ['R AI<0.15', 'R 0.15-0.30', 'R AI>=0.30', 'F AI<0.65', 'F AI>=0.65']
GROUP_LABEL = {'R AI<0.15': 'Rangeland AI < 0.15', 'R 0.15-0.30': 'Rangeland 0.15-0.30',
               'R AI>=0.30': 'Rangeland AI >= 0.30', 'F AI<0.65': 'Forest AI < 0.65', 'F AI>=0.65': 'Forest AI >= 0.65'}
GROUP_COLOR = dict(zip(GROUPS, ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4']))
GROUP_MARK = dict(zip(GROUPS, ['o', 'o', 'o', '^', '^']))


def group(lu, ai):
  if lu == 'R':
    return 'R AI<0.15' if ai < 0.15 else ('R 0.15-0.30' if ai < 0.30 else 'R AI>=0.30')
  if lu == 'F':
    return 'F AI<0.65' if ai < 0.65 else 'F AI>=0.65'
  return None


def tower_tables(prefix):
  """Per tower: binned per-day shares (variable x bin) and memory contributions."""
  attr = aa.load_model(prefix)                        # signed, 3-member mean, one row per record
  imp = aa.site_importance(attr)                      # mean |attr| per input per tower
  total = imp.drop(columns=[c for c in imp.columns if c.startswith('lt_')]).sum(axis=1)
  rows = []
  for var, comps in VARS.items():
    for b, lags in BINS.items():
      cols = [f'{c}_{l}' for c in comps for l in lags if f'{c}_{l}' in attr.columns]
      v = attr[cols].sum(axis=1).abs().groupby(attr.site_id).mean() / len(lags) / total
      rows.append(pd.DataFrame({'site_id': v.index, 'variable': var, 'bin': b, 'share_per_day': v.values}))
  binned = pd.concat(rows, ignore_index=True)
  mem = []
  for name, vs in MEMORY_SETS.items():
    # (a) Zhao et al. eq. 7: |attribution| per input and lag, summed
    tot = imp[[f'{v}_{l}' for v in vs for l in range(32)]].sum(axis=1)
    # (b) signed-binned: |sum of signed attributions within each bin| per record, per variable
    #     (wind u+v and other inputs kept separate), bins summed; less inflated by lag-to-lag noise
    bsum = {}
    for b, lags in BINS.items():
      parts = [attr[[f'{v}_{l}' for l in lags]].sum(axis=1).abs() for v in vs]
      bsum[b] = sum(parts).groupby(attr.site_id).mean()
    btot = sum(bsum.values())
    for k in (1, 3):
      deep = imp[[f'{v}_{l}' for v in vs for l in range(k, 32)]].sum(axis=1)
      bdeep = sum(bsum[b] for b, lags in BINS.items() if min(lags) >= k)
      mem.append(pd.DataFrame({'site_id': tot.index, 'set': name, 'k': k, 'method': 'abs per lag (Zhao eq. 7)',
                               'memory_pct': (100 * deep / tot).values}))
      mem.append(pd.DataFrame({'site_id': btot.index, 'set': name, 'k': k, 'method': 'signed-binned',
                               'memory_pct': (100 * bdeep / btot).values}))
  return binned, pd.concat(mem, ignore_index=True)


def boot_mean(v):
  v = np.asarray(v, float)
  if len(v) == 0:
    return np.nan, np.nan, np.nan
  b = v[RNG.integers(0, len(v), (N_BOOT, len(v)))].mean(axis=1)
  return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def summarise(df, keys, value, st):
  df = df.assign(group=df.site_id.map(st.group)).dropna(subset=['group'])
  rows = []
  for k, g in df.groupby(keys + ['group']):
    m, lo, hi = boot_mean(g[value])
    rows.append({**dict(zip(keys + ['group'], k)), 'n_towers': len(g), 'mean': m, 'lo': lo, 'hi': hi})
  return pd.DataFrame(rows)


def plot(summ, model, label, ymax, fname):
  fig, axes = plt.subplots(2, 5, figsize=(17, 7.2), facecolor=aa.SURFACE, gridspec_kw={'hspace': 0.42, 'wspace': 0.28})
  xb = list(BINS)
  offs = dict(zip(GROUPS, np.linspace(-0.2, 0.2, len(GROUPS))))
  d = summ[summ.model == model]
  for ax, var in zip(axes.flat, VARS):
    aa.style(ax, 'y')
    for g in GROUPS:
      e = d[(d.variable == var) & (d.group == g)].set_index('bin').reindex(xb)
      x = np.arange(len(xb)) + offs[g]
      ax.plot(x, 100 * e['mean'], '-', color=GROUP_COLOR[g], lw=1.5, alpha=0.9)
      ax.vlines(x, 100 * e['lo'], 100 * e['hi'], color=GROUP_COLOR[g], lw=1.6)
      ax.plot(x, 100 * e['mean'], GROUP_MARK[g], ms=6, color=GROUP_COLOR[g], mec=aa.SURFACE, mew=1,
              label=f'{GROUP_LABEL[g]} ({int(e.n_towers.max())})')
    ax.set_xticks(range(len(xb)), xb)
    ax.set_ylim(0, 100 * ymax[var])
    ax.set_title(var, loc='left', fontsize=9.5, color=aa.INK)
  for ax in axes[1]:
    ax.set_xlabel('Lag bin (days before the overpass)')
  for ax in axes[:, 0]:
    ax.set_ylabel('Share of attribution per day (%)')
  h, l = axes[0, 0].get_legend_handles_labels()
  fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.03))
  fig.suptitle(f'Lag importance: {label}', x=0.125, ha='left', y=0.98, fontsize=11, color=aa.INK)
  fig.text(0.5, -0.08, 'Per record, signed attributions summed within each lag bin (wind: u and v together) before taking |.|; '
           'per tower mean / days in bin, as a share of the tower total attribution. Mean over held-out towers '
           '(counts in legend) with 95% tower-bootstrap CI. Same y-scale per variable in the transformer and GBM figures.',
           ha='center', fontsize=8, color=aa.INK2, wrap=True)
  fig.savefig(os.path.join(HERE, fname), dpi=300, bbox_inches='tight', facecolor=aa.SURFACE)
  plt.close(fig)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--trf-prefix', default='eg_records_embfix')
  ap.add_argument('--gbm-prefix', default='shapi_records_gbm')
  ap.add_argument('--tag', default='eg')
  a = ap.parse_args()
  st = pd.read_csv(P.STATIONS, index_col=0).rename(columns={'Site ID': 'site_id', 'type': 'lu'}).set_index('site_id')
  st['group'] = [group(l, x) for l, x in zip(st.lu, st.AI)]
  method = {'ig': ('IG', 'TreeSHAP'), 'eg': ('EG', 'interventional SHAP')}.get(a.tag, (a.trf_prefix, a.gbm_prefix))
  labels = {'transformer': f'transformer ({method[0]})', 'gbm': f'gradient boosting ({method[1]})'}
  summ, mems = [], []
  for model, prefix in (('transformer', a.trf_prefix), ('gbm', a.gbm_prefix)):
    binned, mem = tower_tables(prefix)
    summ.append(summarise(binned, ['variable', 'bin'], 'share_per_day', st).assign(model=model))
    mems.append(summarise(mem, ['method', 'set', 'k'], 'memory_pct', st).assign(model=model))
  summ, mems = pd.concat(summ, ignore_index=True), pd.concat(mems, ignore_index=True)
  summ.to_csv(os.path.join(HERE, f'lag_bins_{a.tag}.csv'), index=False)
  mems.to_csv(os.path.join(HERE, f'memory_contribution_{a.tag}.csv'), index=False)
  ymax = (summ.groupby('variable').hi.max() * 1.08).to_dict()
  for model in ('transformer', 'gbm'):
    plot(summ, model, labels[model], ymax, f'lag_bins_{model}_{a.tag}.png')
  # console summary
  for model in ('transformer', 'gbm'):
    for var in ('Precipitation', 'VPD', 'Soil moisture 0-10 cm'):
      t = summ[(summ.model == model) & (summ.variable == var)].pivot(index='group', columns='bin', values='mean')
      print(f'\n{model} {var} (share per day, %)\n' + (100 * t.reindex(GROUPS)[list(BINS)]).round(3).to_string())
  m = mems[mems.k.isin([1, 3])]
  print('\nmemory contribution (% of |attribution| from lags >= k)\n'
        + m.assign(cell=m.apply(lambda r: f"{r['mean']:.1f} [{r.lo:.1f}, {r.hi:.1f}]", axis=1))
        .pivot_table(index=['method', 'model', 'set', 'k'], columns='group', values='cell', aggfunc='first')[GROUPS].to_string())


if __name__ == '__main__':
  main()
