# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Paired site+run bootstrap of every ablation vs FULL (and FULL vs EMBFIX),
computed from the record tables with src/eval_site_bootstrap.py (compare mode).

A = ablation, B = control; positive delta MSE = removing it hurts.
Splits: eval, test, and pooled (eval + test tables of each run concatenated).
Output: ablation_bootstrap.csv and the raw outputs in raw/.
"""
import os
import re
import subprocess
import sys

import pandas as pd

import _paths as P

HERE = P.out_dir('ablations')   # outputs: DATA_ROOT/metrics/model_eval/ablations/
SB = P.SB_DIR
RUNNER = os.path.join(P.SRC, 'eval_site_bootstrap.py')
POOLED = os.path.join(HERE, 'pooled_tables')
RAW = os.path.join(HERE, 'raw')
SEEDS = (142, 143, 144)
ORDER = ['W0', 'W1', 'W3', 'W7', 'W14', 'W21', 'SM', 'S', 'S_SM', 'S_SM_W', 'noLMM', 'noTDL', 'noCGF', 'AE', 'L', 'LST', 'LMMstrong']
EMBFIX = ['embfix_s142', 'embfix_s143', 'embfix_s144']

_BLOCK = re.compile(
  r'=== (ALL SITES|SENSITIVITY: EXCLUDING)[^\n]*===\s*'
  r'.*?delta MSE : ([+-]?[\d.]+).*?CI, sites \+ runs\s*:\s*\[([+-]?[\d.]+), ([+-]?[\d.]+)\]\s*->\s*([A-Z ]+?)\s*<-'
  r'.*?P\(A worse\): ([\d.]+).*?run MSEs A:[^\n]*mean ([\d.]+).*?run MSEs B:[^\n]*mean ([\d.]+)'
  r'.*?MDE, sites \+ runs\s*: ([\d.]+)', re.S)


def table(tag, split):
  """Newest record table of tag/split (exact tag match)."""
  pat = re.compile(rf'^record_table_{re.escape(tag)}_{split}_\d{{8}}\.parquet$')
  files = sorted(f for f in os.listdir(SB) if pat.match(f))
  if not files:
    raise FileNotFoundError(f'{tag} {split}')
  return os.path.join(SB, files[-1])


def pooled(tag):
  os.makedirs(POOLED, exist_ok=True)
  out = os.path.join(POOLED, f'record_table_{tag}_pooled.parquet')
  if not os.path.exists(out):
    pd.concat([pd.read_parquet(table(tag, s)) for s in ('eval', 'test')],
              ignore_index=True).to_parquet(out)
  return out


def paths(tags, split):
  return [pooled(t) if split == 'pooled' else table(t, split) for t in tags]


def run(label, a, b, split):
  os.makedirs(RAW, exist_ok=True)
  cmd = [sys.executable, RUNNER, '--group-a', *paths(a, split), '--group-b', *paths(b, split),
         '--exclude-sites', 'ET_8', 'ET_1']
  res = subprocess.run(cmd, capture_output=True, text=True)
  with open(os.path.join(RAW, f'{label}_{split}.txt'), 'w', encoding='utf-8') as f:
    f.write(res.stdout + '\n--- stderr\n' + res.stderr[-5000:])
  row = {'config': label, 'split': split}
  for m in _BLOCK.finditer(res.stdout):
    pre = '' if m.group(1).startswith('ALL') else 'excl_'
    row.update({f'{pre}delta': float(m.group(2)), f'{pre}lo': float(m.group(3)),
                f'{pre}hi': float(m.group(4)), f'{pre}verdict': m.group(5).strip(),
                f'{pre}p_a_worse': float(m.group(6)), f'{pre}mse_a': float(m.group(7)),
                f'{pre}mse_b': float(m.group(8)), f'{pre}mde': float(m.group(9))})
  if 'delta' not in row:
    print(f'[warn] {label} {split}: not parsed (see raw/)')
  else:
    print(f"{label:14s} {split:6s} {row['delta']:+.4f} [{row['lo']:+.4f}, {row['hi']:+.4f}] "
          f"{row['verdict']:<20s} MDE {row['mde']:.4f}", flush=True)
  return row


GBM_ORDER = ['W0', 'W1', 'W3', 'W7', 'W14', 'W21', 'SM', 'S', 'S_SM', 'S_SM_W', 'AE', 'L', 'LST']
GBM = ['gbm_s142', 'gbm_s143', 'gbm_s144']

# Matched-control experiments ('review' set): (label, ablated config, control config).
#   W0_SM     : overpass-day weather only and no soil moisture at any lag; vs FULL and vs W0 (isolates the
#               day-0 soil moisture once lagged weather is gone)
#   W*_tdl*   : look-back k with the TDL restricted to days 0..k, vs FULL with the same TDL restriction;
#   W0_noTDL  : look-back 0 without TDL, vs noTDL (all inputs, no TDL)
#   FULL_tdl* : effect of the TDL restriction alone (vs FULL)
REVIEW_TRF = [('W0_SM', 'W0_SM', 'FULL'), ('W0_SM_vs_W0', 'W0_SM', 'W0'),
              ('W0_noTDL_vs_noTDL', 'W0_noTDL', 'noTDL'),
              ('W1_tdl1_vs_FULL_tdl1', 'W1_tdl1', 'FULL_tdl1'),
              ('W3_tdl3_vs_FULL_tdl3', 'W3_tdl3', 'FULL_tdl3'),
              ('FULL_tdl1_vs_FULL', 'FULL_tdl1', 'FULL'), ('FULL_tdl3_vs_FULL', 'FULL_tdl3', 'FULL'),
              ('L2loss', 'L2loss', 'FULL'), ('noSTRAT', 'noSTRAT', 'FULL'),
              ('noSiteReg', 'noSiteReg', 'FULL')]
REVIEW_GBM = [('gbm_W0_SM', 'W0_SM', 'FULL'), ('gbm_W0_SM_vs_W0', 'W0_SM', 'W0')]


if __name__ == '__main__':
  import argparse
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument('--model', choices=['transformer', 'gbm', 'review'], default='transformer',
                  help="transformer: abl_* vs abl_FULL (and FULL vs EMBFIX); gbm: abl_gbm_* vs abl_gbm_FULL "
                       "(and the refit FULL vs the original gbm_s14x); review: only the review experiments "
                       "(REVIEW_TRF, REVIEW_GBM) -> ablation_bootstrap_review.csv")
  args = ap.parse_args()
  if args.model == 'transformer':
    full = [f'abl_FULL_s{s}' for s in SEEDS]
    jobs = [('FULL_vs_EMBFIX', full, EMBFIX)] + [(n, [f'abl_{n}_s{s}' for s in SEEDS], full) for n in ORDER]
    out = 'ablation_bootstrap.csv'
  elif args.model == 'review':
    trf = lambda n: [f'abl_{n}_s{s}' for s in SEEDS]
    gbm = lambda n: [f'abl_gbm_{n}_s{s}' for s in SEEDS]
    jobs = ([(lab, trf(a), trf(b)) for lab, a, b in REVIEW_TRF]
            + [(lab, gbm(a), gbm(b)) for lab, a, b in REVIEW_GBM])
    out = 'ablation_bootstrap_review.csv'
  else:
    full = [f'abl_gbm_FULL_s{s}' for s in SEEDS]
    jobs = [('gbm_FULL_vs_GBM', full, GBM)] + [(f'gbm_{n}', [f'abl_gbm_{n}_s{s}' for s in SEEDS], full)
                                              for n in GBM_ORDER]
    out = 'ablation_bootstrap_gbm.csv'
  rows = [run(label, a, b, split) for label, a, b in jobs for split in ('eval', 'test', 'pooled')]
  pd.DataFrame(rows).to_csv(os.path.join(HERE, out), index=False)
  print('saved', os.path.join(HERE, out))
