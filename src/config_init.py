# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import posixpath
import copy
import json
import logging
import pathlib
from pprint import pformat

import project_paths


# ---------------------------------------------------------------#
# get the config/parameters/constants

def init_fn_model_train(args):
  logging.info(f"\n\nIn init_fn_model_train, in {os.path.basename(__file__)}\n")

  logging.debug(f"[args] for run in {os.path.basename(__file__)}:\n  {pformat(args)}")

  # define constants
  logging.info("\ndefine constants")

  config_root = pathlib.Path(project_paths.REPO, 'config')

  train_config, model_config = \
    get_model_train_config(
      config_root, args['train_config'], args['model_config'],
      desc_model=args.get('desc_model')
    )


  return train_config, model_config


def get_model_train_config(
  config_root, train_config_FSN, model_config_FSN, desc_model=None
):
  logging.debug(f"[train_config_FSN]:\n  {train_config_FSN}")
  logging.debug(f"[model_config_FSN]:\n  {model_config_FSN}")

  train_config = get_train_config(train_config_FSN, config_root, desc_model=desc_model)
  model_config = get_model_config(model_config_FSN, config_root, train_config)
  train_config.update({'model_config': copy.deepcopy(model_config)})

  return train_config, model_config


# ---------------------------------------------------------------#
# load the model_config and train_config dicts
def get_train_config(train_config_FSN, config_root, desc_model=None):
  train_config_text = config_root.joinpath(train_config_FSN).read_text()
  train_config = json.loads(train_config_text)

  if train_config['is_local_or_cloud_run'] == 'cloud':
    raise NotImplementedError("load train config for gcloud hasn't been implemented yet.")

  elif train_config['is_local_or_cloud_run'] == 'local':

    train_config['train_pipeline'] = copy.deepcopy(train_config['train_pipeline_local'])

    ## train_pipeline -> project_root ("{ET_DATA_ROOT}" -> project_paths.PROJECT_ROOT)
    train_config['train_pipeline']['project_root'] = \
      train_config['train_pipeline']['project_root'].format(ET_DATA_ROOT=project_paths.PROJECT_ROOT)

    # Optional override of desc_model (e.g. GRU_BASELINE, ablation runs); default = train_config.json
    if desc_model:
      train_config['train_pipeline']['desc_model'] = desc_model

    # "pipeline_name": "{DESC_DATA}_{DESC_MODEL}"
    ## E.g., "desc_data": "seq_ET", "desc_model": "TRFM_ResMLP_LF_CGF_LMM_TDL"
    train_config['train_pipeline']['pipeline_name'] = \
      train_config['train_pipeline']['pipeline_name'].format(
        DESC_DATA=train_config['train_pipeline']['desc_data'],
        DESC_MODEL=train_config['train_pipeline']['desc_model'])

    ## train_pipeline -> pipeline_root
    ### "{PROJECT_ROOT}/local_pipeline/{PIPELINE_NAME}",
    train_config['train_pipeline']['pipeline_root'] = \
      train_config['train_pipeline']['pipeline_root'].format(
        PROJECT_ROOT=train_config['train_pipeline']['project_root'],
        PIPELINE_NAME=train_config['train_pipeline']['pipeline_name'])

    ## train_pipeline -> module_root
    ## "{REPO}/src/"
    train_config['train_pipeline']['module_root'] = \
      train_config['train_pipeline']['module_root'].format(
        PROJECT_ROOT=train_config['train_pipeline']['project_root'], REPO=project_paths.REPO)

    ## train_pipeline -> run_fn_file
    ### "{module_root}/train_run_fn.py"
    train_config['train_pipeline']['run_fn_file'] = posixpath.join(
      train_config['train_pipeline']['module_root'],
      train_config['train_pipeline']['run_fn_fsn'])
    train_config['train_pipeline']['transform_module_file'] = posixpath.join(
      train_config['train_pipeline']['module_root'],
      train_config['train_pipeline']['transform_module_fsn'])

    ## train_pipeline -> train_backup_dir
    ### "{PROJECT_ROOT}/train_backup/{PIPELINE_NAME}"
    train_config['train_pipeline']['train_backup_dir'] = \
      train_config['train_pipeline']['train_backup_dir'].format(
        PROJECT_ROOT=train_config['train_pipeline']['project_root'],
        PIPELINE_NAME=train_config['train_pipeline']['pipeline_name'])


    ## train_pipeline -> serving_model_dir
    ### "{PROJECT_ROOT}/serving/{PIPELINE_NAME}/"
    train_config['train_pipeline']['serving_model_dir'] = \
      train_config['train_pipeline']['serving_model_dir'].format(
        PROJECT_ROOT=train_config['train_pipeline']['project_root'],
        PIPELINE_NAME=train_config['train_pipeline']['pipeline_name'])

    ##
    train_config['train_pipeline']['raw_data_dir_sitesplit'] = \
      train_config['train_pipeline']['raw_data_dir_sitesplit'].format(
        PROJECT_ROOT=train_config['train_pipeline']['project_root']
      )

    ##
    train_config['train_pipeline']['domain_labels_path'] = \
      train_config['train_pipeline']['domain_labels_path'].format(
        PROJECT_ROOT=train_config['train_pipeline']['project_root'], REPO=project_paths.REPO
      )

  else:
    raise NotImplementedError((f"Unsupported is_local_or_cloud_run "
                        f"{train_config['is_local_or_cloud_run']}"))

  return train_config


def get_model_config(model_config_FSN, config_root, train_config):
  model_config_text = config_root.joinpath(model_config_FSN).read_text()
  model_config = json.loads(model_config_text)

  global_batch_size = train_config['train_pipeline']['global_batch_size']

  model_config['glb']['global_batch_size'] = global_batch_size

  return model_config
