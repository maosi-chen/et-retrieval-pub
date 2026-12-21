# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Shared locations for the analysis scripts.

The data root is the ET_DATA_ROOT environment variable (default: the parent folder of the repository).
Outputs go to {DATA_ROOT}/metrics/model_eval/<name>/, never into the repository. The repository's src/
folder is put on sys.path so that the scripts can import its modules (eval_metrics, ...).
"""
import glob
import os
import re
import sys

ANALYSIS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ANALYSIS)
SRC = os.path.join(REPO, 'src')
if SRC not in sys.path:
  sys.path.insert(0, SRC)
DATA_ROOT = os.environ.get('ET_DATA_ROOT', os.path.dirname(REPO))
DATA = os.path.join(DATA_ROOT, 'data')
METRICS = os.path.join(DATA_ROOT, 'metrics')
SB_DIR = os.path.join(METRICS, 'site_bootstrap')
EVAL_DIR = os.path.join(METRICS, 'model_eval')
ATTR_DIR = os.path.join(METRICS, 'attributions')
ABL_DIR = os.path.join(DATA_ROOT, 'ablations')
STATIONS = os.path.join(REPO, 'data', 'station_info_lu.csv')   # shipped with the repository


def pinned(path):
  """The dated output file used for the article (<name>_YYYYMMDD.<ext>) if it exists, otherwise the newest file
  with the same name and another date, e.g. after rerunning the experiments."""
  if os.path.exists(path):
    return path
  head, ext = os.path.splitext(path)
  stem = re.sub(r'_\d{8}$', '', head)
  files = sorted(f for f in glob.glob(stem + '_*' + ext) if re.fullmatch(r'_\d{8}', f[len(stem):-len(ext)]))
  if not files:
    raise FileNotFoundError(path)
  return files[-1]


def out_dir(name):
  """{DATA_ROOT}/metrics/model_eval/<name>/, created if needed."""
  path = os.path.join(EVAL_DIR, name)
  os.makedirs(path, exist_ok=True)
  return path
