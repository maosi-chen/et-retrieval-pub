# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Paired site bootstrap of two models (or two groups of training runs) on the
same held-out records.

Records within a site share a site-level error component (closure error,
footprint/pixel mismatch, instrumentation), so the effective number of
independent units is closer to the site count than the record count. The
difference in MSE between two arms is therefore resampled by SITE, pairing both
arms on the same resampled sites; with several training runs (seeds) per arm a
second interval also resamples the runs (sites + runs), so it includes seed
noise.

Inputs are record tables (eval_metrics.py: record_table_{tag}_{split}_{date}.parquet),
one per training run, all scored on the same records.

Usage
-----
  # one run per arm
  python eval_site_bootstrap.py --compare A.parquet B.parquet

  # several training runs (seeds) per arm; --exclude-sites adds a sensitivity
  # block without the listed sites
  python eval_site_bootstrap.py \
    --group-a a_s142.parquet a_s143.parquet a_s144.parquet \
    --group-b b_s142.parquet b_s143.parquet b_s144.parquet \
    --exclude-sites ET_8 ET_1

A = first arm, B = second; delta MSE = MSE_A - MSE_B (positive = A worse).
"""

import argparse
import os

import numpy as np
import pandas as pd


# Columns every record table must carry; used to reject the wrong file early.
RECORD_TABLE_COLUMNS = ('site_id', 'key', 'y_true', 'y_pred', 'err', 'sq')


# ==============================================================================
# Paired site bootstrap
# ==============================================================================
def align_run_groups(tables_a, tables_b):
  """Align every record table of both groups on `key`.

  Returns (site_id Series, sq_a [R_a, n], sq_b [R_b, n]) in one shared record
  order. Every table must hold exactly the same eval records -- a run group is
  several training runs (seeds) of ONE arm scored on one fixed eval set.
  """
  base = tables_a[0][['key', 'site_id']].sort_values('key').reset_index(drop=True)
  if base['key'].duplicated().any():
    raise ValueError('duplicate keys in the first record table')

  def _sq(df, label):
    m = base[['key']].merge(df[['key', 'sq']], on='key', how='left',
                            validate='one_to_one')
    if len(df) != len(base) or m['sq'].isna().any():
      raise ValueError(
        f'{label}: eval records did not align ({m["sq"].notna().sum()} matched '
        f'of {len(base)} / {len(df)}). All tables must come from the same eval '
        f'TFRecords.')
    return m['sq'].to_numpy()

  sq_a = np.stack([_sq(df, f'group A table {i}') for i, df in enumerate(tables_a)])
  sq_b = np.stack([_sq(df, f'group B table {i}') for i, df in enumerate(tables_b)])
  return base['site_id'], sq_a, sq_b


def grouped_site_bootstrap(site_id, sq_a, sq_b, n_boot=2000, seed=0):
  """CI on MSE_A - MSE_B for two GROUPS of runs, pairing on resampled sites.

  sq_a / sq_b are [runs, records] squared errors on the same records. The arm
  MSE is the mean over its runs of each run's MSE (= the MSE of the per-record
  mean squared error), so a group of one run reduces to the classic paired
  site bootstrap.

  Two intervals:
    ci_site : resample sites only (runs fixed). Site difficulty cancels inside
              each draw. It treats each arm's runs as the whole truth, so it
              ignores training noise -- with one run per arm it can be
              narrower than the seed-to-seed spread of a single config.
    ci_hier : two-level: resample sites AND, independently per arm, runs with
              replacement. Adds seed noise to the interval. Only defined when
              some arm has >= 2 runs; with 2-3 runs it is still optimistic
              (a bootstrap over so few runs understates their variance).
  """
  codes, sites = pd.factorize(site_id, sort=True)
  n_sites = len(sites)
  counts = np.bincount(codes, minlength=n_sites).astype(float)

  def _site_sums(sq):                                  # [R, n_sites]
    return np.stack([np.bincount(codes, weights=r, minlength=n_sites) for r in sq])

  s_a, s_b = _site_sums(sq_a), _site_sums(sq_b)
  rng = np.random.default_rng(seed)
  idx = rng.integers(0, n_sites, (n_boot, n_sites))    # shared across arms
  n_rec = counts[idx].sum(axis=1)

  def _draw_mse(sums_by_site):                          # [n_boot, n_sites] -> [n_boot]
    return np.take_along_axis(sums_by_site, idx, axis=1).sum(axis=1) / n_rec

  delta_site = (_draw_mse(np.broadcast_to(s_a.mean(0), (n_boot, n_sites)))
                - _draw_mse(np.broadcast_to(s_b.mean(0), (n_boot, n_sites))))
  ci_site = np.percentile(delta_site, [2.5, 97.5])

  ci_hier, delta_hier = None, None
  if len(sq_a) > 1 or len(sq_b) > 1:
    r_a = rng.integers(0, len(sq_a), (n_boot, len(sq_a)))
    r_b = rng.integers(0, len(sq_b), (n_boot, len(sq_b)))
    delta_hier = _draw_mse(s_a[r_a].mean(axis=1)) - _draw_mse(s_b[r_b].mean(axis=1))
    ci_hier = np.percentile(delta_hier, [2.5, 97.5])

  mean_a, mean_b = sq_a.mean(0), sq_b.mean(0)
  point = float(mean_a.mean() - mean_b.mean())
  per_site = (pd.DataFrame({'site_id': site_id.to_numpy(), 'd': mean_a - mean_b})
                .groupby('site_id')['d'].mean()
                .rename('delta_mse')
                .sort_values())
  p_a_worse = float(((delta_hier if delta_hier is not None else delta_site) > 0).mean())
  return {
    'point': point,
    'ci_site': ci_site,
    'ci_hier': ci_hier,
    'p_a_worse': p_a_worse,
    'per_site': per_site,
    'run_mse_a': sq_a.mean(axis=1),
    'run_mse_b': sq_b.mean(axis=1),
  }


# ==============================================================================
# IO helpers
# ==============================================================================
def load_table(path):
  if path.endswith('.csv'):
    return pd.read_csv(path)
  return pd.read_parquet(path)


def load_record_table(path):
  """load_table + a schema check, so the wrong file fails at the top."""
  df = load_table(path)
  missing = [c for c in RECORD_TABLE_COLUMNS if c not in df.columns]
  if missing:
    raise ValueError(
      f'{os.path.basename(path)} is missing {missing} and is not a record '
      f'table (columns: {list(df.columns)[:12]}). Pass a '
      f'record_table_*.parquet.')
  return df


# ==============================================================================
# Comparison
# ==============================================================================
def _verdict(ci):
  return 'SIGNIFICANT' if (ci[0] > 0 or ci[1] < 0) else 'NOT DISTINGUISHABLE'


def _print_compare_block(res, title):
  ci_s, ci_h = res['ci_site'], res['ci_hier']
  point = res['point']
  print(f'\n=== {title} ===')
  print(f'  n sites   : {res["per_site"].size}')
  print(f'  delta MSE : {point:+.4f}   ({"A worse" if point > 0 else "A better"})')
  print(f'  95% CI, sites only       : [{ci_s[0]:+.4f}, {ci_s[1]:+.4f}]   -> '
        f'{_verdict(ci_s)}')
  if ci_h is not None:
    print(f'  95% CI, sites + runs     : [{ci_h[0]:+.4f}, {ci_h[1]:+.4f}]   -> '
          f'{_verdict(ci_h)}   <- use this one')
  print(f'  P(A worse): {res["p_a_worse"]:.3f}'
        f'{"   (sites + runs)" if ci_h is not None else ""}')

  for label, mses in (('A', res['run_mse_a']), ('B', res['run_mse_b'])):
    runs = ' '.join(f'{m:.4f}' for m in mses)
    spread = f'   spread {mses.max() - mses.min():.4f}' if len(mses) > 1 else ''
    print(f'  run MSEs {label}: {runs}   mean {mses.mean():.4f}{spread}')

  half_site = (ci_s[1] - ci_s[0]) / 2.0
  print(f'\n  MDE, sites only (95% CI half-width): {half_site:.4f}')
  if ci_h is not None:
    print(f'  MDE, sites + runs                  : {(ci_h[1] - ci_h[0]) / 2.0:.4f}')
  spreads = [m.max() - m.min() for m in (res['run_mse_a'], res['run_mse_b'])
             if len(m) > 1]
  if spreads:
    print(f'  largest within-arm seed spread     : {max(spreads):.4f}')
  else:
    print('  One run per arm: the site-only CI ignores training noise. Run >= 2 '
          'seeds per')
    print('  arm (--group-a/--group-b) to include it.')
  print('  Treat any change smaller than these as no change, regardless of how')
  print('  good the mechanism story is.')
  print('\n  per-site delta (A - B), most improved first:')
  print(res['per_site'].to_string())


def run_compare(args):
  paths_a, paths_b = ((args.compare[:1], args.compare[1:]) if args.compare
                      else (args.group_a, args.group_b))
  site_id, sq_a, sq_b = align_run_groups(
    [load_record_table(p) for p in paths_a],
    [load_record_table(p) for p in paths_b])

  print('\n=== PAIRED SITE BOOTSTRAP (A - B) ===')
  for label, paths in (('A', paths_a), ('B', paths_b)):
    for p in paths:
      print(f'  {label}: {p}')

  res = grouped_site_bootstrap(site_id, sq_a, sq_b, args.n_boot, args.seed)
  _print_compare_block(res, f'ALL SITES  (A: {len(paths_a)} run(s), '
                            f'B: {len(paths_b)} run(s))')

  if args.exclude_sites:
    missing = sorted(set(args.exclude_sites) - set(site_id))
    if missing:
      print(f'\n  [warn] --exclude-sites not in the eval set: {missing}')
    keep = ~site_id.isin(args.exclude_sites).to_numpy()
    res_x = grouped_site_bootstrap(site_id[keep].reset_index(drop=True),
                                   sq_a[:, keep], sq_b[:, keep],
                                   args.n_boot, args.seed)
    dropped = [s for s in args.exclude_sites if s not in missing]
    _print_compare_block(res_x, f'SENSITIVITY: EXCLUDING {", ".join(dropped)}')
    same_sign = np.sign(res_x['point']) == np.sign(res['point'])
    print(f'\n  sign of delta {"unchanged" if same_sign else "FLIPS"} without '
          f'the excluded sites.')


# ==============================================================================
# Entry point
# ==============================================================================
def main():
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('-B', '--n-boot', dest='n_boot', type=int, default=2000)
  parser.add_argument('--seed', type=int, default=0)
  parser.add_argument('--compare', nargs=2, metavar=('A', 'B'), default=None,
                      help='two record tables to compare '
                           '(one run per arm; see --group-a/--group-b)')
  parser.add_argument('--group-a', dest='group_a', nargs='+', default=None,
                      metavar='PATH',
                      help='record tables of arm A, one per training run '
                           '(seed); compared with --group-b')
  parser.add_argument('--group-b', dest='group_b', nargs='+', default=None,
                      metavar='PATH', help='record tables of arm B')
  parser.add_argument('--exclude-sites', dest='exclude_sites', nargs='+',
                      default=None, metavar='SITE',
                      help='also report the comparison without these sites '
                           '(sensitivity check, e.g. ET_8 ET_1)')
  args = parser.parse_args()

  grouped = args.group_a is not None or args.group_b is not None
  if grouped and (args.group_a is None or args.group_b is None):
    parser.error('--group-a and --group-b go together.')
  if grouped and args.compare:
    parser.error('use either --compare A B or --group-a ... --group-b ..., '
                 'not both.')
  if not (args.compare or grouped):
    parser.error('give --compare A B or --group-a ... --group-b ...')

  run_compare(args)


if __name__ == '__main__':
  main()
