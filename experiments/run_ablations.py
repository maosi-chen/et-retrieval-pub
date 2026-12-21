# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Ablation study: the EMBFIX transformer retrained without inputs / components.

Configs (src/ablation.py): FULL (control), look-back windows W21..W0, SM, S,
S_SM, S_SM_W, AE, L, LST (inputs held at their train-split mean inside the
model), noLMM, noTDL, noCGF, LMMstrong (components), then W0_SM, W0_noTDL,
W1_tdl1, W3_tdl3, FULL_tdl1, FULL_tdl3, L2loss, noSTRAT, noSiteReg. Seeds 142/143/144.
Training calls train_run_fn.run_fn directly on the EMBFIX Transform outputs
(src/train_direct.py). Needs a GPU. Resumable: finished runs are skipped.

Outputs (under PROJECT_ROOT):
  serving/seq_ET_TRFM_ResMLP_LF_CGF_LMM_TDL_EMBFIX_ABL_{name}/   models
  ablations/ablation_runs.json, train_means.json                 run registry, ablation constants
  metrics/site_bootstrap/record_table_abl_{name}_s{seed}_{split}_{date}.parquet
  metrics/model_eval/abl_{name}_ens/                             metrics, smearing, intervals
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import ablation as abl  # noqa: E402
import train_direct  # noqa: E402

# training order (= priority); each group is trained before the next
TRAIN_GROUPS = [
  ['FULL', 'W0', 'W1', 'W7', 'SM'],
  ['S', 'S_SM', 'S_SM_W'],
  ['W3', 'W14', 'W21'],
  ['noLMM', 'noTDL', 'noCGF'],
  ['AE', 'L', 'LST', 'LMMstrong'],
]
EXTRA_LOOKBACK = ['W0_SM', 'W0_noTDL', 'W1_tdl1', 'W3_tdl3', 'FULL_tdl1', 'FULL_tdl3']
EXTRA_LOSS_SAMPLING = ['L2loss', 'noSTRAT', 'noSiteReg']


def main():
  examples_dir, tft_dir = train_direct.transform_paths()      # EMBFIX Transform outputs
  means = abl.train_means(examples_dir, tft_dir)              # cached in ablations/train_means.json

  # 1. train
  for names in TRAIN_GROUPS:
    abl.train_all(names, examples_dir=examples_dir, tft_dir=tft_dir, means=means)

  # 2. evaluate (3-seed ensembles, smearing, intervals) and write record tables; the paired bootstraps
  #    are run by analysis/run_ablation_bootstrap.py
  abl.evaluate_all(abl.load_runs())

  # 3. look-back / TDL / soil-moisture experiments
  abl.train_all(EXTRA_LOOKBACK, examples_dir=examples_dir, tft_dir=tft_dir, means=means)
  abl.evaluate_all(abl.load_runs(), names=EXTRA_LOOKBACK)

  # 4. loss shape and stratified sampling
  abl.train_all(EXTRA_LOSS_SAMPLING, examples_dir=examples_dir, tft_dir=tft_dir, means=means)
  abl.evaluate_all(abl.load_runs(), names=EXTRA_LOSS_SAMPLING)


if __name__ == '__main__':
  main()
