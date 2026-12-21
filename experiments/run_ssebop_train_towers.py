# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""OpenET-SSEBop at the training towers (aridity profile).

Extends the SSEBop benchmark (run_ssebop.py local, eval/test) to the train
split, so SSEBop accuracy is available at all towers. SSEBop is not trained on
the towers, so its accuracy along the aridity gradient does not depend on the
site split. The models' train predictions are in-sample, so no model
comparison is made on train. Needs EE_PROJECT (Earth Engine Cloud project id).

Outputs in PROJECT_ROOT/data/openet_benchmark/:
  points_train.csv, ssebop_train.csv (resumable)
  ssebop_vs_tower_by_site.csv        SSEBop vs tower per site, all splits (status 'ok' only; mm/day)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import benchmark_ssebop as bs  # noqa: E402

N_WORKERS = 8


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--authenticate', action='store_true',
                  help='run ee.Authenticate() first (once per machine)')
  args = ap.parse_args()
  pd.set_option('display.width', 220)
  OUT = bs.OUT_DIR
  bs.init_ee(authenticate=args.authenticate)

  # train records and SSEBop for all of them (resumable; rerun if interrupted)
  points = bs.build_points('train')          # -> points_train.csv
  out = f'{OUT}/ssebop_train.csv'
  bs.run_ssebop(points, out, n_workers=N_WORKERS)
  bs.ssebop_status(out)

  # SSEBop vs tower per site, all splits; `split` is the tower's split in the model's design
  rows = []
  for split in ['train', 'eval', 'test']:
    pts = pd.read_csv(f'{OUT}/points_{split}.csv')
    ss = pd.read_csv(f'{OUT}/ssebop_{split}.csv')
    j = pts.merge(ss, on='key')
    j = j[(j.status == 'ok') & j.ssebop_et.notna()]
    for site, g in j.groupby('Site_ID'):
      e = g.ssebop_et - g.ET_corr
      rows.append({'site_id': site, 'split': split, 'land_use_type': g.land_use_type.iat[0],
                   'n': len(g), 'n_points': int((pts.Site_ID == site).sum()),
                   'rmse': float(np.sqrt(np.mean(e ** 2))), 'bias': float(e.mean()),
                   'r': float(np.corrcoef(g.ET_corr, g.ssebop_et)[0, 1]) if len(g) > 2 else np.nan,
                   'share_zero': float((g.ssebop_et == 0).mean())})
  by_site = pd.DataFrame(rows)
  by_site.to_csv(f'{OUT}/ssebop_vs_tower_by_site.csv', index=False)
  print(len(by_site), 'sites')
  print(by_site.groupby(['split', 'land_use_type'])[['rmse', 'bias', 'share_zero']].median().round(3))


if __name__ == '__main__':
  main()
