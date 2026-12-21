# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Markdown tables of the article, built from the analysis outputs (no retyping).

  Table 1   benchmark metrics at held-out stations (baselines_summary.csv,
            subgroups/benchmark_by_land_use.csv for OpenET-SSEBop on common records)
  Table S6  official OpenET products vs the local SSEBop and the data-driven models
  Table S7  ablation results, both models, by split (ablations/ablation_bootstrap*.csv)

Writes DATA_ROOT/metrics/model_eval/manuscript_tables/tables.md
"""
import os

import pandas as pd

import _paths as P

OUT = P.out_dir('manuscript_tables')
E = P.EVAL_DIR

MODEL_ORDER = [('EMBFIX (transformer)', 'Transformer'), ('Gradient boosting', 'Gradient boosting'),
               ('Random forest', 'Random forest'), ('GRU', 'GRU'), ('Ridge (linear)', 'Ridge regression')]
SPLIT_NAME = {'eval': 'Validation', 'test': 'Test', 'pooled': 'Pooled', 'pooled eval+test': 'Pooled'}

# matched-control experiments, each vs its matched control (run_ablation_bootstrap.py --model review)
REVIEW_ORDER = [('W0_SM', 'Overpass day only, no soil moisture (vs full)', 'Transformer'),
                ('gbm_W0_SM', 'Overpass day only, no soil moisture (vs full)', 'Gradient boosting'),
                ('W0_SM_vs_W0', 'No soil moisture, given overpass day only (vs overpass day only)', 'Transformer'),
                ('gbm_W0_SM_vs_W0', 'No soil moisture, given overpass day only (vs overpass day only)',
                 'Gradient boosting'),
                ('W3_tdl3_vs_FULL_tdl3', 'Look-back 3 days, TDL to day 3 (vs all inputs, TDL to day 3)', 'Transformer'),
                ('W1_tdl1_vs_FULL_tdl1', 'Look-back 1 day, TDL to day 1 (vs all inputs, TDL to day 1)', 'Transformer'),
                ('W0_noTDL_vs_noTDL', 'Overpass day only, no TDL (vs all inputs, no TDL)', 'Transformer'),
                ('FULL_tdl3_vs_FULL', 'TDL restricted to days 0-3 (vs full)', 'Transformer'),
                ('FULL_tdl1_vs_FULL', 'TDL restricted to days 0-1 (vs full)', 'Transformer'),
                ('L2loss', 'Squared-error loss (vs full)', 'Transformer'),
                ('noSTRAT', 'No land use balancing (vs full)', 'Transformer'),
                ('noSiteReg', 'No site-constant input regularization (vs full)', 'Transformer')]

ABL_ORDER = [('W21', 'Look-back 21 days'), ('W14', 'Look-back 14 days'), ('W7', 'Look-back 7 days'),
             ('W3', 'Look-back 3 days'), ('W1', 'Look-back 1 day'), ('W0', 'Overpass day only'),
             ('SM', 'No soil moisture'), ('S', 'No soil properties'), ('S_SM', 'No soil moisture and soil properties'),
             ('S_SM_W', 'No soil properties, weather, and soil moisture'), ('AE', 'No AlphaEarth'),
             ('L', 'No Landsat observation'), ('LST', 'No Landsat surface temperature'),
             ('noLMM', 'No manifold mixup'), ('LMMstrong', 'Stronger mixup'), ('noTDL', 'No TDL'),
             ('noCGF', 'No context gating')]


def ci(d, lo, hi, nd=3):
  return f'{d:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]'


def table3():
  b = pd.read_csv(os.path.join(E, 'baselines_summary', 'baselines_summary.csv'))
  lu = pd.read_csv(os.path.join(E, 'subgroups', 'benchmark_by_land_use.csv'))
  rows = ['| Model | Set | RMSE (mm day^-1) | Bias (mm day^-1) | R^2 | KGE | 90% PI coverage | Delta MSE vs transformer [95% CI] |',
          '|---|---|---|---|---|---|---|---|']
  r2mm = r2_mm()
  for key, name in MODEL_ORDER:
    m = b[b.model == key]
    for split in ['test', 'eval']:          # the independent test set first
      r = m[m.split == split].iloc[0].copy()
      r['r2'] = r2mm[(key, split)]      # 1 - SSE/SST in mm (baselines_summary r2 is Pearson^2 in transformed space)
      d = '-' if pd.isna(r.delta_mse_vs_embfix) else ci(r.delta_mse_vs_embfix, r.delta_lo, r.delta_hi)
      rows.append(f'| {name} | {SPLIT_NAME[split]} | {r.rmse_mm:.2f} [{r.rmse_mm_lo:.2f}, {r.rmse_mm_hi:.2f}] | '
                  f'{r.bias_mm:+.2f} | {r.r2:.2f} | {r.kge:.2f} | {r.pi90_coverage:.3f} | {d} |')
    p = m[m.split == 'pooled eval+test']
    if len(p):
      r = p.iloc[0]
      rows.append(f'| {name} | Pooled | - | - | - | - | - | {ci(r.delta_mse_vs_embfix, r.delta_lo, r.delta_hi)} |')
  sm = ssebop_metrics()
  for split in ['test', 'eval', 'pooled']:
    s = lu[(lu.split == split) & (lu['class'] == 'All')].set_index('model')
    r = s.loc['ssebop']
    m = sm[(sm.split == split) & (sm.model == 'ssebop')].iloc[0]
    rows.append(f'| OpenET-SSEBop | {SPLIT_NAME[split]} | {m.rmse:.2f} [{m.rmse_lo:.2f}, {m.rmse_hi:.2f}] | '
                f'{m.mbe:+.2f} | {m.r2:.2f} | {m.kge:.2f} | - | Delta RMSE {ci(r.d_rmse, r.d_lo, r.d_hi, 2)} mm day^-1 |')
  return '\n'.join(rows)


def r2_mm():
  """Coefficient of determination R^2 = 1 - SSE/SST of the smearing-corrected mm/day predictions (all held-out
  records), per model and split."""
  import subgroup_analysis as sga   # puts the repo on sys.path
  import eval_metrics as evm
  tags = {'EMBFIX (transformer)': 'transformer', 'Gradient boosting': 'gbm', 'Random forest': 'rf', 'GRU': 'gru',
          'Ridge (linear)': 'ridge'}
  out = {}
  for key, name in tags.items():
    for split in ('eval', 'test'):
      m = sga.model_mm(sga.MODELS[name][0], split)
      out[(key, split)] = evm.compute_metrics(m.y_true_mm, m.y_pred_mmsm)['nse']   # 1 - SSE/SST
  return out


def ssebop_metrics(n_boot=2000, seed=11):
  """RMSE (station-bootstrap CI), bias, R^2 (squared Pearson) and KGE of OpenET-SSEBop and, for reference,
  of the transformer on the common held-out records (all six products available); same metric
  definitions as baselines_summary (eval_metrics.compute_metrics). Cached to ssebop_metrics.csv."""
  import numpy as np
  import subgroup_analysis as sga   # puts the repo on sys.path
  import eval_metrics as evm
  rec = sga.benchmark_records()
  rng = np.random.default_rng(seed)
  rows = []
  for split, r in (('eval', rec[rec.split == 'eval']), ('test', rec[rec.split == 'test']), ('pooled', rec)):
    sites = r.site_id.unique()
    idx = rng.integers(0, len(sites), (n_boot, len(sites)))
    for model in ('ssebop', 'transformer'):
      m = evm.compute_metrics(r.y_true_mm, r[model])
      e2 = ((r[model] - r.y_true_mm) ** 2).groupby(r.site_id).agg(['sum', 'count']).reindex(sites)
      boot = np.sqrt(e2['sum'].to_numpy()[idx].sum(1) / e2['count'].to_numpy()[idx].sum(1))
      rows.append({'split': split, 'model': model, 'n_sites': len(sites), 'n': len(r), 'rmse': m['rmse'],
                   'rmse_lo': np.percentile(boot, 2.5), 'rmse_hi': np.percentile(boot, 97.5),
                   'mbe': m['mbe'], 'r2': m['nse'], 'kge': m['kge'], 'nse': m['nse']})   # R^2 = 1 - SSE/SST
  out = pd.DataFrame(rows)
  out.to_csv(os.path.join(OUT, 'ssebop_metrics.csv'), index=False)
  print(out.round(3).to_string())
  return out


def table_s4():
  t = pd.read_csv(os.path.join(E, 'ablations', 'ablation_bootstrap.csv'))
  g = pd.read_csv(os.path.join(E, 'ablations', 'ablation_bootstrap_gbm.csv'))
  g['config'] = g.config.str.replace('^gbm_', '', regex=True)
  rows = ['| Experiment | Model | Validation | Test | Pooled | Pooled change (%) | Pooled, without ET_1 and ET_8 |',
          '|---|---|---|---|---|---|---|']

  def cells(df, cfg):
    out = {}
    for split in ['eval', 'test', 'pooled']:
      r = df[(df.config == cfg) & (df.split == split)]
      if not len(r):
        return None
      r = r.iloc[0]
      star = '*' if r.lo > 0 or r.hi < 0 else ''
      out[split] = ci(r.delta, r.lo, r.hi) + star
      if split == 'pooled':
        out['pct'] = f'{100 * r.delta / r.mse_b:+.0f}'
        s2 = '*' if r.excl_lo > 0 or r.excl_hi < 0 else ''
        out['excl'] = ci(r.excl_delta, r.excl_lo, r.excl_hi) + s2
    return out

  ctl = [('FULL_vs_EMBFIX', t, 'Transformer'), ('FULL_vs_GBM', g, 'Gradient boosting')]
  for cfg, df, name in ctl:
    c = cells(df, cfg)
    rows.append(f'| Control (retrained full vs original) | {name} | {c["eval"]} | {c["test"]} | {c["pooled"]} | '
                f'{c["pct"]} | {c["excl"]} |')
  for cfg, label in ABL_ORDER:
    for df, name in [(t, 'Transformer'), (g, 'Gradient boosting')]:
      c = cells(df, cfg)
      if c is None:
        continue
      rows.append(f'| {label} | {name} | {c["eval"]} | {c["test"]} | {c["pooled"]} | {c["pct"]} | {c["excl"]} |')
  rv = pd.read_csv(os.path.join(E, 'ablations', 'ablation_bootstrap_review.csv'))
  for cfg, label, name in REVIEW_ORDER:
    c = cells(rv, cfg)
    if c is not None:
      rows.append(f'| {label} | {name} | {c["eval"]} | {c["test"]} | {c["pooled"]} | {c["pct"]} | {c["excl"]} |')
  return '\n'.join(rows)


def table_s6():
  """Local openet-ssebop vs the official OpenET SSEBop on matching overpass days, 2016-2021."""
  s = pd.read_csv(os.path.join(P.DATA, 'openet_benchmark', 'official', 'official_vs_local_summary.csv'), index_col=0)
  order = ['All stations', 'Held-out stations', 'Rangeland AI < 0.15', 'Rangeland 0.15-0.30', 'Rangeland AI >= 0.30',
           'Forest AI < 0.65', 'Forest AI >= 0.65', 'Croplands', 'Wetlands']
  rows = ['| Group | Stations | Records | R^2, local vs official | Local minus official (mm day^-1) | '
          'Zero ET, local / official (%) | Bias vs observed, local / official (mm day^-1) | '
          'RMSE vs observed, local / official (mm day^-1) |',
          '|---|---|---|---|---|---|---|---|']
  for k in order:
    if k not in s.index:
      continue
    r = s.loc[k]
    rows.append(f'| {k} | {int(r.n_stations)} | {int(r.n_records)} | {r.r2_local_vs_official:.2f} | '
                f'{r.bias_local_minus_official:+.2f} | {100 * r.zero_share_local:.0f} / {100 * r.zero_share_official:.0f} | '
                f'{r.bias_local_vs_tower:+.2f} / {r.bias_official_vs_tower:+.2f} | '
                f'{r.rmse_local_vs_tower:.2f} / {r.rmse_official_vs_tower:.2f} |')
  return '\n'.join(rows)


if __name__ == '__main__':
  txt = ('## Table 1\n\n' + table3() + '\n\n## Table S7\n\n' + table_s4() + '\n\n## Table S6\n\n' + table_s6() + '\n')
  path = os.path.join(OUT, 'tables.md')
  with open(path, 'w', encoding='utf-8') as f:
    f.write(txt)
  print(txt)
  print('->', path)
