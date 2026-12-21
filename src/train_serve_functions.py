# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import logging

import tensorflow as tf


from utility_functions_sparse import (
  _tf_example_sparse_to_dense,
)

from utility_common_vars import (
  UnusedKeys
)

def get_transformed_serve_tf_examples_fn(
  model, tf_transform_output):

  @tf.function(input_signature=[
    tf.TensorSpec(shape=[None], dtype=tf.string, name='trfm_examples')
  ])
  def transformed_serve_tf_examples_fn(serialized_tf_examples):
    trfm_feature_spec = tf_transform_output.transformed_feature_spec()
    for iUnKey in UnusedKeys:
      trfm_feature_spec.pop(iUnKey.lower())
    parsed_trfm_features = tf.io.parse_example(
      serialized_tf_examples, trfm_feature_spec)

    transformed_features = _tf_example_sparse_to_dense(1, parsed_trfm_features)

    logging.info("-------------------------------")
    logging.info("serve_transformed_features (from trfm_examples)", transformed_features)
    logging.info("-------------------------------")


    model_predictions = model(transformed_features)
    return model_predictions  # {'et_output': ..., 'domain_output': ...}

  return transformed_serve_tf_examples_fn


def get_serve_tf_examples_fn(
  model, tf_transform_output):

  model.tft_lyr = tf_transform_output.transform_features_layer()

  @tf.function(input_signature=[
    tf.TensorSpec(shape=[None], dtype=tf.string, name='examples')
  ])
  def serve_tf_examples_fn(serialized_tf_examples):
    raw_feature_spec = tf_transform_output.raw_feature_spec()

    parsed_features = tf.io.parse_example(
      serialized_tf_examples, raw_feature_spec)

    transformed_features = model.tft_lyr(parsed_features)
    # note: parse_example return a batch of parsed examples, therefore we need _tf_example_sparse_to_dense to
    # be able to handle batch dim.
    transformed_features = _tf_example_sparse_to_dense(1, transformed_features)

    logging.info("-------------------------------")
    logging.info("serve_transformed_features", transformed_features)
    logging.info("-------------------------------")


    model_predictions = model(transformed_features)
    return model_predictions # {'et_output': ..., 'domain_output': ...}


  return serve_tf_examples_fn


def get_transform_features_signature(
        model, tf_transform_output):
  """Returns a serving signature that return transformed features."""
  model.tft_lyr = tf_transform_output.transform_features_layer()

  @tf.function(input_signature=[
    tf.TensorSpec(shape=[None], dtype=tf.string, )
  ])
  def transform_features_fn(serialized_tf_examples):
    """Returns the transformed_features to be fed as input to evaluator."""
    raw_feature_spec = tf_transform_output.raw_feature_spec()

    parsed_features = tf.io.parse_example(
      serialized_tf_examples, raw_feature_spec)

    transformed_features = model.tft_lyr(parsed_features)
    transformed_features = _tf_example_sparse_to_dense(1, transformed_features)

    logging.info('eval_transformed_features = %s', transformed_features)
    return transformed_features

  return transform_features_fn
