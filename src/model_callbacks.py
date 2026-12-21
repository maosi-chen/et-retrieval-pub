# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import os

import tensorflow as tf

from rl_adaptive import (
    TrackAdaptiveLossCallback,
)

class LearningRateLogger(tf.keras.callbacks.Callback):
  """
  A simple and generic callback to log the learning rate at the end of each epoch.
  It works with any Keras learning rate schedule or a fixed float.
  """

  def on_epoch_end(self, epoch, logs=None):
    logs = logs or {}

    current_lr = self.model.optimizer.learning_rate

    # Add the value to the logs dictionary.
    logs['lr'] = tf.keras.backend.get_value(current_lr)


class EarlyStoppingRestoreAtEnd(tf.keras.callbacks.EarlyStopping):
  """Keras 2 EarlyStopping restores best weights only when it fires; also restore
  when the epoch budget runs out first, so the exported model is always the best-EMA epoch."""

  def on_train_end(self, logs=None):
    if self.restore_best_weights and self.best_weights is not None and self.stopped_epoch == 0:
      print(f'[EarlyStoppingRestoreAtEnd] budget reached; restoring best weights from epoch {self.best_epoch + 1}')
      self.model.set_weights(self.best_weights)
    super().on_train_end(logs)

class EMAMonitorCallback(tf.keras.callbacks.Callback):
  """Bias-corrected EMA of logs[source] -> logs[target].

  Accumulation begins at `start_epoch` so the warm-up transient does not
  contaminate the average; before that the raw value is passed through so
  the key always exists for ModelCheckpoint's filename template.
  """

  def __init__(self, source, target, beta=0.8, start_epoch=0):
    super().__init__()
    self.source, self.target = source, target
    self.beta, self.start_epoch = beta, start_epoch
    self._s, self._t = 0.0, 0

  def on_train_begin(self, logs=None):
    self._s, self._t = 0.0, 0

  def on_epoch_end(self, epoch, logs=None):
    if logs is None or self.source not in logs:
      if logs is not None and self._t > 0:
        logs[self.target] = self._s / (1.0 - self.beta ** self._t)
      return
    v = float(logs[self.source])
    if epoch < self.start_epoch:
      logs[self.target] = v                       # pass-through during warm-up
      return
    self._t += 1
    self._s = self.beta * self._s + (1.0 - self.beta) * v
    logs[self.target] = self._s / (1.0 - self.beta ** self._t)


def prepare_callbacks(cm_cfg, model_run_dir):
  ## monitoring metric name
  raw_monitor_name = 'val_et_output_raw_mse'
  monitor_name     = raw_monitor_name + '_ema'
  ema_callback     = EMAMonitorCallback(
    raw_monitor_name, monitor_name,
    beta=cm_cfg.get('early_stop_ema_beta', 0.8),
    start_epoch=cm_cfg.get('warmup_epochs', 0),
  )

  ## Terminate on NaN
  tonan_callback = tf.keras.callbacks.TerminateOnNaN()

  stop_early_callback = EarlyStoppingRestoreAtEnd(
    monitor=monitor_name,
    mode='min',
    patience=cm_cfg['early_stop_patience'],
    start_from_epoch=cm_cfg['early_stop_start_epoch'],
    restore_best_weights=True,
    )


  ## log the learning rate
  lr_logger = LearningRateLogger()


  ## tracking alphas and scales in adaptive loss layer
  if cm_cfg['model_config']['loss']['type'] == 'adaptive':
    track_adaptiveloss_callback = TrackAdaptiveLossCallback()
  else:
    track_adaptiveloss_callback = None

  ## checkpoints
  ckpt_fullpath = os.path.join(
    model_run_dir,
    'checkpoints',
    "{epoch:03d}-{" + raw_monitor_name + ":.4f}"
    "-ema{" + monitor_name + ":.4f}.ckpt")
  model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=ckpt_fullpath,
    monitor=monitor_name,
    save_best_only=True,
    mode='min',
    save_weights_only=False,
    save_freq='epoch')

  ## BackupAndRestore
  train_backup_callback = tf.keras.callbacks.BackupAndRestore(
    backup_dir=cm_cfg['train_pipeline']['train_backup_dir'])

  ## tensorboard
  if cm_cfg['model_config']['callbacks']['use_tensorboard']:
    log_dir = os.path.join(model_run_dir, 'logs')
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
      log_dir=log_dir, update_freq='batch')

  ## csv logger
  csv_logger_callback = tf.keras.callbacks.CSVLogger(
    os.path.join(model_run_dir, 'history.csv'), append=False)


  ## putting all callbacks together
  if cm_cfg['model_config']['strategy']['name'] == 'TPUStrategy':
    callbacks = [
      tonan_callback,
      lr_logger,
      ema_callback,
      stop_early_callback,
      model_checkpoint_callback,
      train_backup_callback,
      csv_logger_callback,
    ]
  else:
    callbacks = [
      tonan_callback,
      lr_logger,
      ema_callback,
      stop_early_callback,
      model_checkpoint_callback,
      train_backup_callback,
      csv_logger_callback,
    ]
    if cm_cfg['model_config']['callbacks']['use_tensorboard']:
      callbacks.append(tensorboard_callback)
  if cm_cfg['model_config']['loss']['type'] == 'adaptive':
    callbacks.append(track_adaptiveloss_callback)

  return callbacks
