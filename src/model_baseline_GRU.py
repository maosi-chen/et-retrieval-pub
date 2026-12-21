# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
"""GRU baseline for the ET retrieval benchmark.

A deliberately plain sequence model trained by the SAME pipeline as the main
model (train_run_fn.run_fn: same transformed inputs, same stratified sampling
and jitter, same adaptive robust loss, optimiser, LR schedule, early stopping
and serving signatures), so the comparison isolates the architecture:

  dynamic branch : [dt_cos_t, dt_sin_t, 14 met/soil-moisture vars_t] for the 32
                   days, oldest -> newest, through stacked GRUs (last state)
  static branch  : day-0 Landsat bands + VIs, location/climate normals,
                   AlphaEarth, soil properties, landsat_type embedding -> Dense
  head           : concat -> Dense -> et_output

No mixup, temporal-derivative loss or domain head. Selected in train_run_fn
when train_pipeline.desc_model starts with 'GRU_BASELINE'. Sizes come from an
optional model_config['gru_baseline'] block (defaults below).
"""

import copy

import tensorflow as tf

from model_baseline_TRFM_ResMLP_LF_CGF_LMM_TDL import UnweightedMSE
from model_hyperparameters import _restore_hyperparameters
from model_layers import StackLayer
from rl_adaptive import AdaptiveLoss_SharedB
from utility_common_vars import (
  float32_dp,
  prior_days,
  soil_layers,
  landsat_vars,
  vegetation_indices,
  site_meta_AlphaEarth_vars,
  site_meta_loc_clim_vars,
  site_meta_soil_var_types,
  datetime_var_names,
  metvar_names,
)

GRU_DEFAULTS = {
  'units': 64,          # GRU hidden size
  'num_layers': 2,      # stacked GRU layers
  'dropout': 0.2,       # dropout on GRU outputs, static encoding and head
  'static_units': 64,   # static encoder width
  'head_units': 64,     # prediction head width
}


def _inputs(names, dtype=tf.float32):
  return {n.lower(): tf.keras.Input(shape=(1,), dtype=dtype, name=n.lower()) for n in names}


def build_gru_network(config):
  """Functional network: dict of (B, 1) inputs -> {'et_output': (B, 1)}."""
  g = {**GRU_DEFAULTS, **config.get('gru_baseline', {})}
  soil_vars = [f'{t}{l}' for t in site_meta_soil_var_types for l in range(soil_layers)]
  dt_vars = [f'{v}_{d}' for v in datetime_var_names for d in range(prior_days + 1)]
  met_vars = [f'{v}_{d}' for v in metvar_names for d in range(prior_days + 1)]

  static_in = {**_inputs(landsat_vars), **_inputs(vegetation_indices),
               **_inputs(site_meta_loc_clim_vars), **_inputs(site_meta_AlphaEarth_vars),
               **_inputs(soil_vars)}
  dyn_in = {**_inputs(dt_vars), **_inputs(met_vars)}
  lst_in = tf.keras.Input(shape=(1,), dtype=tf.int64, name='landsat_type')
  inputs = {**static_in, **dyn_in, 'landsat_type': lst_in}

  # landsat_type embedding; any norm cap goes on the WEIGHTS (per-row), never on
  # the output, so predictions stay independent of the batch
  emb_cfg = config['embed_landsat_type']
  constraint = None
  if config['glb']['constraint']['type'] == 'MaxNorm':
    constraint = tf.keras.constraints.MaxNorm(
      max_value=config['glb']['constraint']['args']['max_value'], axis=1)
  emb = tf.keras.layers.Embedding(
    input_dim=emb_cfg['vocab_limit'], output_dim=emb_cfg['embed_dim'],
    embeddings_initializer=emb_cfg['init'], embeddings_constraint=constraint,
    name='embedding_layer_landsat_type')(lst_in)
  emb = tf.keras.layers.Reshape((emb_cfg['embed_dim'],), name='reshape_layer_landsat_type')(emb)

  static = tf.keras.layers.Concatenate(name='static_concat')(list(static_in.values()) + [emb])
  static = tf.keras.layers.Dense(g['static_units'], activation='gelu', name='static_dense')(static)
  static = tf.keras.layers.Dropout(g['dropout'], name='static_dropout')(static)

  # (B, T, F), oldest day first so the last GRU state belongs to day 0
  steps = []
  for d in reversed(range(prior_days + 1)):
    feats = ([dyn_in[f'{v.lower()}_{d}'] for v in datetime_var_names]
             + [dyn_in[f'{v.lower()}_{d}'] for v in metvar_names])
    steps.append(tf.keras.layers.Concatenate(name=f'dyn_concat_t{d}')(feats))
  seq = StackLayer(axis=1, name='dyn_stack')(steps)
  for i in range(g['num_layers']):
    last = i == g['num_layers'] - 1
    seq = tf.keras.layers.GRU(g['units'], return_sequences=not last, name=f'gru_{i}')(seq)
    seq = tf.keras.layers.Dropout(g['dropout'], name=f'gru_dropout_{i}')(seq)

  h = tf.keras.layers.Concatenate(name='fusion')([seq, static])
  h = tf.keras.layers.Dense(g['head_units'], activation='gelu', name='head_dense')(h)
  h = tf.keras.layers.Dropout(g['dropout'], name='head_dropout')(h)
  et = tf.keras.layers.Dense(1, name='et_output')(h)
  return tf.keras.Model(inputs=inputs, outputs={'et_output': et}, name='GRU_baseline_net')


@tf.keras.utils.register_keras_serializable(package='et_retrieval.models', name='GRUBaselineModel')
class GRUBaselineModel(tf.keras.Model):
  """Wraps the network with the adaptive robust loss (its alpha/scale are
  trainable, hence a custom train_step, as in the main model)."""

  def __init__(self, net, et_loss_layer, global_batch_size, **kwargs):
    super().__init__(**kwargs)
    self.net = net
    self.et_loss_layer = et_loss_layer   # name expected by TrackAdaptiveLossCallback
    self.global_batch_size_flt = global_batch_size
    self.global_batch_size = tf.cast(global_batch_size, tf.int32)
    self.loss_tracker = tf.keras.metrics.Mean(name='loss')
    self.et_loss_tracker = tf.keras.metrics.Mean(name='et_loss')
    # Named explicitly: with a single output Keras would drop the 'et_output_'
    # prefix, but the callbacks monitor 'val_et_output_raw_mse'.
    self.raw_mse_tracker = UnweightedMSE(name='et_output_raw_mse')
    self.mae_tracker = tf.keras.metrics.MeanAbsoluteError(name='et_output_mae', dtype=float32_dp)

  @property
  def metrics(self):
    return [self.loss_tracker, self.et_loss_tracker, self.raw_mse_tracker, self.mae_tracker]

  def call(self, inputs, training=False):
    return self.net(inputs, training=training)

  def _metrics_update(self, y, preds, loss_vec, sample_weight):
    self.raw_mse_tracker.update_state(y['et_output'], preds['et_output'])
    self.mae_tracker.update_state(y['et_output'], preds['et_output'])
    self.loss_tracker.update_state(loss_vec)
    self.et_loss_tracker.update_state(loss_vec)
    return {m.name: m.result() for m in self.metrics}

  def train_step(self, data):
    x, y = data[0], data[1]
    sample_weight = data[2] if len(data) == 3 else None
    with tf.GradientTape() as tape:
      preds = self(x, training=True)        # through __call__: records the input spec
      loss_vec = self.et_loss_layer(y['et_output'], preds['et_output'])   # [B, 1]
      loss = tf.nn.compute_average_loss(loss_vec, global_batch_size=self.global_batch_size)
    grads = tape.gradient(loss, self.trainable_variables)
    self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
    return self._metrics_update(y, preds, loss_vec, sample_weight)

  def test_step(self, data):
    x, y = data[0], data[1]
    sample_weight = data[2] if len(data) == 3 else None
    preds = self(x, training=False)
    loss_vec = self.et_loss_layer(y['et_output'], preds['et_output'])
    return self._metrics_update(y, preds, loss_vec, sample_weight)

  def get_config(self):
    config = super().get_config()
    config.update({
      'net': tf.keras.utils.serialize_keras_object(self.net),
      'et_loss_layer': tf.keras.utils.serialize_keras_object(self.et_loss_layer),
      'global_batch_size': self.global_batch_size_flt,
    })
    return config

  @classmethod
  def from_config(cls, config):
    config['net'] = tf.keras.utils.deserialize_keras_object(config['net'])
    config['et_loss_layer'] = tf.keras.utils.deserialize_keras_object(config['et_loss_layer'])
    return cls(**config)


def get_model_GRU_baseline(hparams):
  """Same contract as get_model_TRFM_ResMLP_LF_CGF_LMM_TDL (called by run_fn)."""
  train_config = _restore_hyperparameters(hparams)
  config = copy.deepcopy(train_config['model_config'])

  aloss = AdaptiveLoss_SharedB(
    1, tf.float32,
    alpha_lo=config['loss']['adaptive']['alpha_lo'],
    alpha_hi=config['loss']['adaptive']['alpha_hi'],
    alpha_init=config['loss']['adaptive']['alpha_init'],
    scale_lo=config['loss']['adaptive']['scale_lo'],
    scale_init=config['loss']['adaptive']['scale_init'],
    reduction=tf.keras.losses.Reduction.NONE,
    name='adaptive_loss')
  if not aloss.built:
    aloss.build((None, 1))

  global_batch_size = config['glb'].get('global_batch_size',
                                       train_config['train_pipeline']['global_batch_size'])
  model = GRUBaselineModel(build_gru_network(config), aloss, global_batch_size=global_batch_size)

  # optimiser and schedule identical to the main model
  global_batch_size = train_config['train_pipeline']['global_batch_size']
  steps_per_epoch = int(train_config['total_train_examples'] // global_batch_size)
  total_steps = train_config['num_epochs'] * steps_per_epoch
  warmup_steps = train_config['warmup_epochs'] * steps_per_epoch
  schedule = tf.keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=train_config['lr_min_init'],
    decay_steps=total_steps - warmup_steps,
    alpha=train_config['lr_min_init'] / train_config['lr_max_init'],
    warmup_target=train_config['lr_max_init'],
    warmup_steps=warmup_steps,
    name='CosineDecay')
  optimizer = tf.keras.optimizers.AdamW(
    learning_rate=schedule,
    weight_decay=config['glb']['reg']['weights']['l2'],
    global_clipnorm=config['optimizer']['clipnorm'])
  model.compile(optimizer=optimizer, loss=None)   # metrics are tracked in the model
  return model
