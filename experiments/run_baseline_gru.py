# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""GRU baseline, trained by the same train_run_fn.run_fn as the EMBFIX model.

Same transformed inputs (EMBFIX Transform outputs), stratified sampling,
jitter, adaptive loss, optimiser, LR schedule, early stopping and serving
signatures (src/train_direct.py); seeds 142/143/144. Then evaluation as a
3-seed ensemble (paired bootstrap vs the transformer: analysis/benchmark_summary.py).
Needs a GPU.

Outputs (under PROJECT_ROOT):
  serving/seq_ET_GRU_BASELINE/{stamp}/                        models
  local_pipeline/seq_ET_GRU_BASELINE/TrainerDirect/{stamp}/   history.csv, checkpoints
  baselines/gru_runs.json                                     run folders
  metrics/site_bootstrap/record_table_gru_s{seed}_{split}_{date}.parquet, record_table_gru_ens_*
  metrics/model_eval/gru_ens/                                 metrics, smearing, intervals

  python run_baseline_gru.py                  # train and evaluate
  python run_baseline_gru.py --skip-training  # reuse baselines/gru_runs.json
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import config_init  # noqa: E402
import eval_metrics as evm  # noqa: E402
import model_baseline_GRU  # noqa: E402
import train_direct  # noqa: E402

SEEDS = [142, 143, 144]
RUNS_JSON = os.path.join(evm.PROJECT_ROOT, 'baselines', 'gru_runs.json')


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--skip-training', action='store_true', help='reuse the runs in baselines/gru_runs.json')
  args = ap.parse_args()

  if args.skip_training:
    with open(RUNS_JSON) as f:
      runs = json.load(f)
  else:
    cmd_args = {'train_config': 'train_config.json', 'model_config': 'model_config.json',
                'desc_model': 'GRU_BASELINE'}
    train_config, model_config = config_init.init_fn_model_train(cmd_args)
    train_config['model_config']['gru_baseline'] = dict(model_baseline_GRU.GRU_DEFAULTS)
    examples_dir, tft_dir = train_direct.transform_paths()     # EMBFIX Transform outputs
    runs = {}
    for seed in SEEDS:
      train_config['shuffle_seed'] = seed
      runs[f'gru_s{seed}'] = train_direct.run_training(train_config, examples_dir, tft_dir)
    os.makedirs(os.path.dirname(RUNS_JSON), exist_ok=True)
    with open(RUNS_JSON, 'w') as f:
      json.dump(runs, f, indent=1)

  # evaluate as a 3-seed ensemble
  land_use = evm.site_land_use()
  gru_members = {tag: r['serving_dir'] for tag, r in runs.items()}
  metrics_gru, tables_gru = evm.evaluate(gru_members, ['train', 'eval', 'test'], 'gru_ens', land_use=land_use)
  print(metrics_gru.query("model == 'ensemble' and lut_split == 'All'")
        [['tvt_split', 'ft_space', 'n_sites', 'r2', 'rmse', 'rmse_lo', 'rmse_hi', 'mbe', 'kge']].round(3))


if __name__ == '__main__':
  main()
