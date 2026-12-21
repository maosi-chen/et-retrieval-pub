# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Tabular baselines: ridge, random forest, gradient boosting (LightGBM), and the
gradient-boosting input ablations.

Inputs are the same transformed examples as the EMBFIX model, with the 31-day
sequences flattened into lagged columns (src/baselines_tabular.py).
Hyper-parameters are chosen on the eval split with small fixed grids, then
refit with seeds 142/143/144 (ridge: one deterministic fit). CPU only.
Needs lightgbm, scikit-learn, joblib.

Outputs (under PROJECT_ROOT):
  baselines/tuning_{kind}.csv, best_params_{kind}.json, {tag}/model.joblib
  metrics/site_bootstrap/record_table_{tag}_{split}_{date}.parquet
      tags: ridge, rf_s{seed}, gbm_s{seed}, abl_gbm_{name}_s{seed}, and the ensembles
  metrics/model_eval/{kind}_ens/, abl_gbm_{name}_ens/                metrics, smearing, intervals
"""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import pandas as pd  # noqa: E402

import baselines_tabular as bt  # noqa: E402
import eval_metrics as evm  # noqa: E402

KINDS = ['ridge', 'rf', 'gbm']


def main():
  pd.set_option('display.width', 220)
  land_use = evm.site_land_use()

  # 1. transformed examples (EMBFIX Transform)
  data = bt.load_all()          # {split: (X, meta)}

  # 2. tune on eval, refit with seeds, write record tables
  for kind in KINDS:
    best, tuning = bt.tune(kind, data)
    bt.train_and_write(kind, best, data)
    print(tuning)

  # 3. evaluate each family (ensemble of its seeds; smearing, intervals)
  for kind in KINDS:
    members = {t: None for t in bt.family_tags(kind)}
    evm.evaluate(members, ['train', 'eval', 'test'], f'{kind}_ens', land_use=land_use)

  # 4. gradient-boosting ablations: the tuned GBM refit with each input group of
  #    ablation.INPUT_ABLATIONS held at its train-split mean, plus a FULL control
  #    (resumable: configurations whose record tables exist are skipped)
  gbm_abl = bt.gbm_ablations(data)                       # {name: [tags]}
  for name, tags in gbm_abl.items():
    run = f'abl_gbm_{name}_ens'
    if glob.glob(f'{evm.EVAL_DIR}/{run}/metrics_{run}_*.csv'):
      print(f'  [done] {run}')
      continue
    evm.evaluate({t: None for t in tags}, ['train', 'eval', 'test'], run, land_use=land_use)


if __name__ == '__main__':
  main()
