# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Review check (comment 2.2): per-cell lag effects of the transformer under a matched training objective.

The original look-back ablations (W1, W3, W0 vs FULL) keep the temporal derivative loss (TDL) over the full
32-day sequence, so they also penalize the model on days whose inputs were removed. Here each look-back run
is compared with a control that has all inputs and the same TDL restriction:
  W1_tdl1 vs FULL_tdl1, W3_tdl3 vs FULL_tdl3, W0_noTDL vs noTDL,
and, for reference, the original pairs W1/W3/W0 vs FULL. Cells, bootstrap and statistics as in cell_effects.py.
Output: metrics/model_eval/cell_effects/cell_lag_ablation_matched.csv
"""
import os

import pandas as pd

import cell_effects as ce

PAIRS = [('W1_tdl1', 'FULL_tdl1'), ('W3_tdl3', 'FULL_tdl3'), ('W0_noTDL', 'noTDL'),
         ('W1', 'FULL'), ('W3', 'FULL'), ('W0', 'FULL')]


def pair_effects(cfg, control, st, cells):
  orig = ce.newest
  # tower_errors() uses '<prefix>_FULL_ens' as the reference: point it to the matched control
  ce.newest = lambda tag, split: orig(tag.replace('abl_FULL_ens', f'abl_{control}_ens'), split)
  try:
    err = ce.tower_errors([cfg], 'abl')
  finally:
    ce.newest = orig
  return ce.ablation_by_cell(err, [cfg], st, cells).assign(control=control)


if __name__ == '__main__':
  st = ce.towers()
  cells = ce.cell_order(st)
  out = pd.concat([pair_effects(c, k, st, cells) for c, k in PAIRS], ignore_index=True)
  path = os.path.join(ce.HERE, 'cell_lag_ablation_matched.csv')
  out.to_csv(path, index=False)
  show = out[out.n_towers >= ce.MIN_TOWERS][['cfg', 'control', 'cell', 'n_towers', 'd_mse_pct', 'd_mse_pct_lo',
                                             'd_mse_pct_hi', 'significant']]
  pd.set_option('display.width', 200)
  print(show.pivot_table(index='cell', columns='cfg', values='d_mse_pct').round(0).to_string())
  print('\nsignificant cells:')
  print(show[show.significant == True].round(0).to_string())
  print('->', path)
