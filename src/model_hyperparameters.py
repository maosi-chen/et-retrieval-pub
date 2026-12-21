# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import json
import keras_tuner


def _get_hyperparameters(train_config_cp) -> keras_tuner.HyperParameters:
  """Returns hyperparameters for building Keras model."""
  hp = keras_tuner.HyperParameters()

  # default train_config as a Fixed hp
  hp.Fixed('train_config', json.dumps(train_config_cp))

  return hp

def _restore_hyperparameters(hp):
  """Returns the train_config dict stored as the fixed hyperparameter 'train_config'."""
  train_config_restore = json.loads(hp.get('train_config'))
  return train_config_restore
