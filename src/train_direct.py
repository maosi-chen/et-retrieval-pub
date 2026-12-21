# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""Train a model through train_run_fn.run_fn without building a TFX pipeline.

The Trainer component only hands run_fn a few paths (FnArgs). Supplying them
directly lets a new model (e.g. the GRU baseline) train on the EXISTING
transformed examples and Transform graph of another pipeline -- here the
EMBFIX pipeline -- so every model sees byte-identical inputs and no ExampleGen /
Transform has to be rerun. Outputs follow the Trainer/Pusher layout:

  model_run_dir : {pipeline_root}/TrainerDirect/{stamp}/   (history.csv, checkpoints)
  serving dir   : {serving_model_dir}/{stamp}/             (SavedModel with signatures)

so eval_metrics.latest_model_uri(pipeline_name) / evaluate() find the model.
"""

import os
import shutil
import time
import types

import eval_metrics as evm


def transform_paths(members=None, tag=None):
  """(examples_dir, tft_dir) of a pinned model's Transform output (default:
  the first member of the current baseline, i.e. the EMBFIX Transform)."""
  paths = evm.member_paths(members=members)
  p = paths[tag] if tag else next(iter(paths.values()))
  return p['examples'], p['tft_dir']


def run_training(train_config, examples_dir=None, tft_dir=None, clear_backup=True):
  """Train once with run_fn; returns {'serving_dir', 'model_run_dir', 'stamp'}.

  train_config : full config from config_init.init_fn_model_train (its
                 desc_model selects the network, e.g. 'GRU_BASELINE'; its
                 shuffle_seed sets the seed)
  examples_dir / tft_dir : Transform outputs to train on (default: EMBFIX)
  clear_backup : delete train_pipeline.train_backup_dir first. Keras
                 BackupAndRestore resumes from it otherwise, so a new seed
                 could silently continue an interrupted earlier run.
  """
  import train_run_fn
  if examples_dir is None or tft_dir is None:
    examples_dir, tft_dir = transform_paths()
  tp = train_config['train_pipeline']
  stamp = str(int(time.time()))
  serving_dir = os.path.join(tp['serving_model_dir'], stamp)
  model_run_dir = os.path.join(tp['pipeline_root'], 'TrainerDirect', stamp)
  os.makedirs(model_run_dir, exist_ok=True)
  backup = tp.get('train_backup_dir')
  if clear_backup and backup and os.path.isdir(backup):
    print(f'  removing stale backup {backup}')
    shutil.rmtree(backup)

  fn_args = types.SimpleNamespace(
    train_files=[os.path.join(examples_dir, 'Split-train', '*')],
    eval_files=[os.path.join(examples_dir, 'Split-eval', '*')],
    transform_graph_path=tft_dir,
    serving_model_dir=serving_dir,
    model_run_dir=model_run_dir,
    custom_config=train_config,
    hyperparameters=None,
  )
  print(f"  desc_model={tp['desc_model']}  seed={train_config['shuffle_seed']}\n"
        f"  examples={examples_dir}\n  serving -> {serving_dir}\n  run dir -> {model_run_dir}")
  train_run_fn.run_fn(fn_args)
  return {'serving_dir': serving_dir, 'model_run_dir': model_run_dir, 'stamp': stamp}
