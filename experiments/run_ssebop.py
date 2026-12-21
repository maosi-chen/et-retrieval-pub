# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""External benchmark: OpenET-SSEBop vs the EMBFIX model at the held-out stations,
and the check of the local SSEBop against the official OpenET products.

  local    : SSEBop computed on Google Earth Engine (openet-ssebop) for the
             eval/test records (src/benchmark_ssebop.py), then compared with the
             EMBFIX ensemble on the records both have
  official : official OpenET SSEBop daily ET on overpass days, 2016-2021, from
             the OpenET API, compared with the local values; then the OpenET
             Ensemble for the held-out stations (src/benchmark_ssebop_official.py)

Run `run_ssebop_train_towers.py` after `local` and before `official`: the official
comparison uses the local values of all splits (train, eval, test).

Environment: EE_PROJECT (Earth Engine Cloud project id) for `local`;
OPENET_API_KEY (OpenET account API key, https://account.etdata.org) for
`official`, asked for with a hidden prompt if not set and never written to disk.

Outputs in PROJECT_ROOT/data/openet_benchmark/:
  points_{split}.csv, ssebop_{split}.csv                        (local; resumable)
  benchmark_metrics_embfix_ens_{date}.csv, benchmark_records_embfix_ens_{date}.csv
  official/raw/<site>.json, official/raw_ensemble/<site>.json   (resumable)
  official/official_vs_local_records.csv, official/official_vs_local_summary.csv

  python run_ssebop.py local
  python run_ssebop.py official
"""
import argparse
import getpass
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import pandas as pd  # noqa: E402

import benchmark_ssebop as bs  # noqa: E402

SPLITS = ['eval', 'test']
N_WORKERS = 8


def run_local(authenticate=False):
  OUT = bs.OUT_DIR
  bs.init_ee(authenticate=authenticate)

  # records to benchmark
  points = {split: bs.build_points(split) for split in SPLITS}

  # SSEBop for all records (resumable; rows with status 'error' are re-tried)
  bs.run_ssebop(points['test'], f'{OUT}/ssebop_test.csv', n_workers=N_WORKERS)
  bs.run_ssebop(points['eval'], f'{OUT}/ssebop_eval.csv', n_workers=N_WORKERS)
  for split in SPLITS:
    print(f'--- {split}')
    bs.ssebop_status(f'{OUT}/ssebop_{split}.csv')

  # model (smearing-corrected mm/day) vs SSEBop on common records, with site-bootstrap CIs
  metrics, joined = bs.compare(SPLITS)
  cols = ['tvt_split', 'lut_split', 'product', 'n_sites', 'n_records', 'share_of_split_records',
          'r2', 'rmse', 'rmse_lo', 'rmse_hi', 'mbe', 'mbe_lo', 'mbe_hi', 'kge']
  print(metrics[metrics.lut_split == 'All'][cols].round(3))


def run_official():
  if not os.environ.get('OPENET_API_KEY'):
    os.environ['OPENET_API_KEY'] = getpass.getpass('OpenET API key: ')
  import benchmark_ssebop_official as bso

  # official SSEBop at every station with local values in 2016-2021, then the comparison
  rec = bso.local_records(); st = bso.stations_to_query(rec)
  print(len(rec), 'local records 2016-2021 at', len(st), 'stations')
  bso.download(st)            # resumable: skips stations already in official/raw/
  bso.compare()               # -> official/official_vs_local_{records,summary}.csv

  # OpenET Ensemble at the held-out stations (compared with the data-driven models in analysis/)
  rec = bso.local_records(); st = bso.stations_to_query(rec)
  held = rec[rec.split.isin(['eval', 'test'])].Site_ID.unique()
  bso.download(st[st.site_id.isin(held)], model='ensemble')     # resumable


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('step', choices=['local', 'official'])
  ap.add_argument('--authenticate', action='store_true',
                  help='run ee.Authenticate() first (once per machine)')
  args = ap.parse_args()
  pd.set_option('display.width', 220)
  if args.step == 'local':
    run_local(args.authenticate)
  else:
    run_official()


if __name__ == '__main__':
  main()
