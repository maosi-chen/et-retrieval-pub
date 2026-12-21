# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import logging
import copy

import tensorflow as tf
from tfx import v1 as tfx
import tensorflow_transform as tft

from train_distribution_strategy import get_distribution_strategy

import keras_tuner
from model_hyperparameters import _get_hyperparameters

from inputs import input_fn

from utility_functions_land_use_type_labels import (
  get_lut_vocab_mapping,
)

from model_baseline_TRFM_ResMLP_LF_CGF_LMM_TDL import (
  get_model_TRFM_ResMLP_LF_CGF_LMM_TDL,
)
from model_baseline_GRU import (
  get_model_GRU_baseline,
)

from model_callbacks import prepare_callbacks

from train_serve_functions import (
  get_transformed_serve_tf_examples_fn,
  get_serve_tf_examples_fn,
  get_transform_features_signature,
)

def run_fn(fn_args: tfx.components.FnArgs):
  run_fn_normal_fit(fn_args)


def run_fn_normal_fit(fn_args: tfx.components.FnArgs):
  ## cm_cfg <- train_config
  cm_cfg = copy.deepcopy(fn_args.custom_config)

  SEED = cm_cfg['shuffle_seed']
  tf.keras.utils.set_random_seed(SEED)   # python random + numpy + tf


  ### ------------------------------------------------------ ###
  strategy = get_distribution_strategy(cm_cfg['model_config']['strategy'])
  print("strategy: ", strategy)

  per_replica_batch_size = int(
    cm_cfg['model_config']['glb']['global_batch_size'] / \
    strategy.num_replicas_in_sync)
  print("per_replica_batch_size: ", per_replica_batch_size)
  cm_cfg.update({'per_replica_batch_size': per_replica_batch_size})
  cm_cfg['model_config'].update({
    'per_replica_batch_size': per_replica_batch_size
  })

  ### ------------------------------------------------------ ###
  ### load the Transform output (transform graph)
  tf_transform_output = tft.TFTransformOutput(fn_args.transform_graph_path)

  ### ------------------------------------------------------ ###
  if fn_args.hyperparameters:
    hparams = keras_tuner.HyperParameters.from_config(fn_args.hyperparameters)
  else:
    # Hyperparameters fixed by the config (no Tuner in the pipeline).
    hparams = _get_hyperparameters(cm_cfg)
  logging.info(f"HyperParameters for training: {hparams.get_config()}")

  # Stratified sampling is used instead of sample weights.
  # --- Stratified Sampling Setup ---
  lut_vocab_map = get_lut_vocab_mapping(tf_transform_output)
  forest_ids = []
  if lut_vocab_map:
    # Group 'Evergreen Forests' and 'Mixed Forests'
    f1 = lut_vocab_map.get('Evergreen Forests')
    f2 = lut_vocab_map.get('Mixed Forests')
    if f1 is not None: forest_ids.append(f1)
    if f2 is not None: forest_ids.append(f2)
  print("forest_ids: ", forest_ids)


  ### ------------------------------------------------------ ###
  print("fn_args.train_files", fn_args.train_files)
  train_dataset = input_fn(
    fn_args.train_files,
    tf_transform_output,
    batch_size=cm_cfg['train_pipeline']['global_batch_size'],
    label_key=cm_cfg['label_key'],
    num_epochs=None,
    shuffle=cm_cfg['shuffle'],  # Have to be True to perform stratified sampling + mixup
    shuffle_buffer_size=cm_cfg['shuffle_buffer_size'],
    shuffle_seed=cm_cfg['shuffle_seed'],
    prefetch_buffer_size=cm_cfg['prefetch_buffer_size'],
    reader_num_threads=cm_cfg['reader_num_threads'],
    parser_num_threads=cm_cfg['parser_num_threads'],
    drop_final_batch=cm_cfg['drop_final_batch'],
    ## augmentation switches
    sw_augment_noise=cm_cfg['model_config']['data_augmentation']['feature_jittering']['enabled'],
    ## augmentation parameters
    aug_noise_stddev=cm_cfg['model_config']['data_augmentation']['feature_jittering']['noise_stddev'],
    # Stratified Args. model_config['stratified_sampling'] = False switches the land-use balancing off by
    # sampling the groups in proportion to their record counts (same pipeline; noSTRAT ablation in ablation.py).
    lut_vocab_mapping=lut_vocab_map,
    forest_group_ids=forest_ids,
    group_weights='uniform' if cm_cfg['model_config'].get('stratified_sampling', True) else 'natural',
  )
  validation_dataset = input_fn(
    fn_args.eval_files,
    tf_transform_output,
    batch_size=cm_cfg['train_pipeline']['global_batch_size'],
    label_key=cm_cfg['label_key'],
    num_epochs=1,
    shuffle=False,
    shuffle_buffer_size=None,
    shuffle_seed=cm_cfg['shuffle_seed'],
    prefetch_buffer_size=cm_cfg['prefetch_buffer_size'],
    reader_num_threads=cm_cfg['reader_num_threads'],
    parser_num_threads=cm_cfg['parser_num_threads'],
    drop_final_batch=False,
    ## augmentation switches
    sw_augment_noise=False,

  )

  ### ------------------------------------------------------ ###
  ### contruct new model
  if cm_cfg['train_pipeline']['desc_model'].startswith("TRFM_ResMLP_LF_CGF_LMM_TDL"):
    get_model_fn = get_model_TRFM_ResMLP_LF_CGF_LMM_TDL
  elif cm_cfg['train_pipeline']['desc_model'].startswith("GRU_BASELINE"):
    get_model_fn = get_model_GRU_baseline
  else:
    raise NotImplementedError(f"Unsupported desc_model: {cm_cfg['train_pipeline']['desc_model']}")
  with strategy.scope():
    model = get_model_fn(hparams)

    # Get input spec from the dataset metadata
    # train_dataset.element_spec is (features_spec, labels_spec)
    feature_spec = train_dataset.element_spec[0]
    # Create dummy tensors to force-build the model
    # This is more robust than model.build(shapes) for Subclassed models
    dummy_inputs = {}
    for k, spec in feature_spec.items():
      # spec is a TensorSpec, e.g., shape=(None, 1)
      # Create a concrete shape with batch_size=1
      dummy_shape = [1] + list(spec.shape[1:])
      if spec.dtype == tf.string:
        # Handle string inputs (e.g., categorical)
        dummy_inputs[k] = tf.constant([""], shape=dummy_shape, dtype=tf.string)
      else:
        # Handle numeric inputs
        dummy_inputs[k] = tf.zeros(dummy_shape, dtype=spec.dtype)
    # Call the model once.
    # This triggers 'call()', traces the graph, sets built=True,
    # and populates the input spec needed by ModelCheckpoint/BackupAndRestore.
    print("Calling model on dummy inputs to force build...")
    _ = model(dummy_inputs)
  print('New model created successfully.')
  print(model.summary())

  ### ------------------------------------------------------ ###
  # callbacks
  ## prepare all callbacks
  callbacks = prepare_callbacks(cm_cfg, fn_args.model_run_dir)

  ### training
  model.fit(
    train_dataset,
    epochs=cm_cfg['num_epochs'],
    steps_per_epoch=cm_cfg['total_train_examples'] // cm_cfg['train_pipeline']['global_batch_size'],
    validation_data=validation_dataset,
    validation_steps=None,
    callbacks=callbacks,
    verbose=cm_cfg['verbose']
  )

  ### ------------------------------------------------------ ###
  ### model export
  signatures = {
    'transformed_serving_fn': # from transformed input to ET prediction
      get_transformed_serve_tf_examples_fn(
        model,
        tf_transform_output,
      ),
    'serving_default': # from raw input to ET prediction
      get_serve_tf_examples_fn(
        model,
        tf_transform_output,
      ),

    'transform_features':
      get_transform_features_signature(
        model,
        tf_transform_output,
      )

  }
  model.save(fn_args.serving_model_dir,
             save_format='tf', signatures=signatures,
             )
#              )
