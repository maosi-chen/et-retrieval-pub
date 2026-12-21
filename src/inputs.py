# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
from functools import partial

import re
import tensorflow as tf

from tensorflow.python.data.ops import readers as core_readers
from tensorflow.python.data.ops import dataset_ops

from utility_common_vars import (
  UnusedKeys,
  categorical_vars,
  prior_days,
)

from utility_functions_sparse import (
  _tf_example_sparse_to_dense_no_batch,
)

# ==============================================================================
# Helper Map Functions (Defined outside input_fn)
# ==============================================================================

def _parse_tfr_element(features_spec, serialized_example):
  """Parses a single TFRecord example."""
  return tf.io.parse_single_example(serialized_example, features_spec)


def _apply_feature_jittering(noise_stddev, label_key, example):
  """Applies Gaussian noise to numeric features. This simulates sensor noise and acts as a regularizer."""
  out_example = example.copy()
  for ft_name, ft_ts in example.items():
    # Skip categorical variables and the label
    if ft_name in categorical_vars or ft_name == label_key:
      continue
    if not ft_ts.dtype.is_floating:
      continue
    # Exclude AlphaEarth embeddings (a00-a63)
    if re.match(r'^a\d{2}$', ft_name.lower()):
      continue

    # Exclude historical ET sequence targets from jittering!
    if 'et_corr_' in ft_name.lower():
      continue

    noise = tf.random.normal(
      shape=tf.shape(ft_ts),
      mean=0.0,
      stddev=noise_stddev,
      dtype=tf.float32,
    )
    out_example[ft_name] = ft_ts + noise
  return out_example


def _count_step(n, _):
  """Reducer for counting dataset elements (group_weights='natural')."""
  return n + 1


def _split_labels(label_key, features):
  """Separates labels from features."""

  # 1. Pop the original scalar label
  et_scalar = features.pop(label_key)

  # 2. Pop the domain label
  domain_output = features.pop('alphaearth_cluster')

  # 3. Pop the 32 flattened historical days and stack them into a sequence
  # Each is shape [B, 1], so tf.concat along axis=-1 gives [B, prior_days+1]
  et_seq_list = [features.pop(f'et_corr_{i}') for i in range(prior_days + 1)]
  et_seq_tensor = tf.concat(et_seq_list, axis=-1)  # Results in shape [B, T]

  labels = {
    'et_output': et_scalar,
    'domain_output': domain_output,
    'et_corr_seq': et_seq_tensor  # Sequence gracefully handed to train_step
  }

  # NO sample weights generated here. Stratified sampling handles the balance.
  return features, labels


def _filter_raw_proto_by_id(ids_list, feature_name, raw_proto):
  """
  Parses ONLY the required feature from the raw string to make a filtering decision.
  Drastically reduces CPU load by avoiding full parsing for dropped examples.
  """
  # 1. Define a minimal spec just for the filter column
  # We assume VarLenFeature (Sparse) as is standard with TFT output for categoricals
  # If your preprocessing_fn made it FixedLen, change to tf.io.FixedLenFeature
  spec = {feature_name: tf.io.VarLenFeature(tf.int64)}

  # 2. Parse ONLY that feature
  parsed = tf.io.parse_single_example(raw_proto, spec)

  # 3. Extract value (Sparse -> Dense)
  # default_value=-1 ensures we don't crash on missing data, just filter it out
  lut_tensor = tf.sparse.to_dense(parsed[feature_name], default_value=-1)

  # 4. Vectorized Check
  # Convert python list to TF constant once
  target_ids = tf.constant(ids_list, dtype=tf.int64)

  # Check if the value exists in the target_ids list
  # tf.equal broadcasts: [1] vs [N] -> [N] booleans
  # tf.reduce_any: logical OR
  return tf.reduce_any(tf.equal(lut_tensor[0], target_ids))

#-------------------------------------------#
def input_fn(
  file_pattern,
  tf_transform_output,
  batch_size=32,
  ##
  label_key=None,
  ##
  num_epochs=None,
  ##
  shuffle=True,
  shuffle_buffer_size=10000,
  shuffle_seed=None,
  ##
  prefetch_buffer_size=None,
  reader_num_threads=None,
  parser_num_threads=None,
  drop_final_batch=False,
  ## augmentation switches
  sw_augment_noise=False,
  ## augmentation parameters
  aug_noise_stddev=0.01,
  ## stratified sampling args
  lut_vocab_mapping=None,
  forest_group_ids=None,
  group_weights='uniform',
  ):
  """
  Input Pipeline:
  1. Reads and Parses TFRecords.
  2. (If Training) splits data into groups (Cropland, Forest, etc.).
  3. Caches groups in RAM for speed.
  4. Stratified Re-sampling (Balancing classes). group_weights='uniform' (default) gives every land-use
     group the same share of each batch; 'natural' samples the groups in proportion to their record counts
     (no balancing, same pipeline; used by the noSTRAT ablation).
  5. Applies Jittering dynamically.
  6. Batches and Splits labels.
  """
  sloppy_ordering = False

  # 1. Prepare Feature Spec
  transformed_feature_spec = (
    tf_transform_output.transformed_feature_spec().copy())
  for iUnKey in UnusedKeys:
    transformed_feature_spec.pop(iUnKey.lower())

  # Helpers (global)
  # Full parse function to apply AFTER filtering
  full_parse_fn = partial(_parse_tfr_element, transformed_feature_spec)
  # Densify function
  densify_fn = partial(_tf_example_sparse_to_dense_no_batch, 1)


  # 2. Defaults
  if reader_num_threads is None: reader_num_threads = 1
  if parser_num_threads is None: parser_num_threads = 2
  if prefetch_buffer_size is None: prefetch_buffer_size = dataset_ops.AUTOTUNE

  # 3. Create dataset of all matching filenames (File Listing)
  dataset = dataset_ops.Dataset.list_files(
    file_pattern, shuffle=shuffle, seed=shuffle_seed)

  # 4. Read TFRecords (Interleave)
  reader_args = {'compression_type': 'GZIP'}
  def read_raw_fn(filename):
    return core_readers.TFRecordDataset(filename, **reader_args)

  dataset = dataset.interleave(
    read_raw_fn,
    cycle_length=reader_num_threads,
    block_length=1,
    num_parallel_calls=reader_num_threads,
    deterministic=not sloppy_ordering
  )
  options = tf.data.Options()
  options.deterministic = not sloppy_ordering
  dataset = dataset.with_options(options)

  # 5. Stratified Sampling
  if shuffle and lut_vocab_mapping and forest_group_ids:
    datasets_by_group = []
    # Define Groups
    groups = [
      [lut_vocab_mapping.get('Croplands')],
      [lut_vocab_mapping.get('Grasslands')],
      [lut_vocab_mapping.get('Shrublands')],
      forest_group_ids,  # Merged Forests
      [lut_vocab_mapping.get('Wetland/Riparian')]
    ]

    # Create Filtered Datasets
    for grp_ids in groups:
      # Filter out None (e.g. if vocab missing)
      valid_ids = [gx for gx in grp_ids if gx is not None]
      if valid_ids:
        # A. LAZY FILTER: Check raw bytes first
        # filter by lut function
        filter_fn = partial(_filter_raw_proto_by_id, valid_ids, 'land_use_type')
        ds_g = dataset.filter(filter_fn)
        # B. FULL PARSE: Only parse the survivors
        ds_g = ds_g.map(full_parse_fn, num_parallel_calls=parser_num_threads, deterministic=not sloppy_ordering)
        # C. DENSITY
        ds_g = ds_g.map(densify_fn, num_parallel_calls=parser_num_threads, deterministic=not sloppy_ordering)
        # D. CACHE (Dense Tensors)
        ds_g = ds_g.cache()

        datasets_by_group.append(ds_g)

    processed_datasets = []
    # Per-Group Processing: Shuffle -> Repeat -> Mixup
    # Note: We split the total buffer size among groups to maintain memory usage
    per_group_buffer = max(100, shuffle_buffer_size // max(1, len(datasets_by_group)))
    for ds_g in datasets_by_group:
      # Shuffle FIRST, then Repeat. This ensures optimal randomness per epoch cycle.
      # reshuffle_each_iteration=True is default, ensuring new order on repeats.
      ds_g = ds_g.shuffle(per_group_buffer, seed=shuffle_seed, reshuffle_each_iteration=True)
      ds_g = ds_g.repeat()
      processed_datasets.append(ds_g)

    # Merge via Stratified Sampling
    num_groups = len(processed_datasets)
    if num_groups > 0:
      # Raw lut fraction: Crop(26), Grass(24), Shrub(21), Forest(22=13+9), Wetland(6)
      # Uniform weights: Model sees 20% of each group (if 5 groups)
      # It preserves the relative balance of the first 4 groups
      # while boosting Wetlands (6% -> 20%) to ensure gradients are learned.
      weights = [1.0 / float(num_groups)] * num_groups
      if group_weights == 'natural':
        # one counting pass over the cached groups (training split, ~18k records)
        counts = [float(ds_g.reduce(tf.constant(0, tf.int64), _count_step).numpy()) for ds_g in datasets_by_group]
        weights = [c / sum(counts) for c in counts]
        print('group_weights natural:', [round(w, 3) for w in weights])
      dataset = dataset_ops.Dataset.sample_from_datasets(
        processed_datasets, weights=weights, seed=shuffle_seed
      )
    else:
      # Fallback if filtering failed
      dataset = dataset.map(full_parse_fn, num_parallel_calls=parser_num_threads, deterministic=not sloppy_ordering)
      dataset = dataset.map(densify_fn, num_parallel_calls=parser_num_threads, deterministic=not sloppy_ordering)
      dataset = dataset.cache()
      if shuffle:
        dataset = dataset.shuffle(shuffle_buffer_size, seed=shuffle_seed, reshuffle_each_iteration=True)
      if num_epochs != 1:
        dataset = dataset.repeat(num_epochs)

  else:
    # Standard Pipeline (Validation / Inference / No Stratification)
    # 1. Parse All
    dataset = dataset.map(full_parse_fn, num_parallel_calls=parser_num_threads, deterministic=not sloppy_ordering)
    # 2. Densify
    dataset = dataset.map(densify_fn, num_parallel_calls=parser_num_threads, deterministic=not sloppy_ordering)
    # 3. Cache
    dataset = dataset.cache()
    # 4. Shuffle/Repeat
    if shuffle:
      dataset = dataset.shuffle(shuffle_buffer_size, seed=shuffle_seed, reshuffle_each_iteration=True)
    if num_epochs != 1:
      dataset = dataset.repeat(num_epochs)

  # 6. Augmentation: Jittering (Per Example)
  if sw_augment_noise:
    lbl_key_safe = label_key.lower() if label_key else ""
    jitter_fn = partial(_apply_feature_jittering, aug_noise_stddev, lbl_key_safe)
    dataset = dataset.map(jitter_fn, num_parallel_calls=parser_num_threads, deterministic=not sloppy_ordering)

  # 7. Batching
  # NOTE(mrry): We set `drop_remainder=True` when `num_epochs is None` to
  # improve the shape inference, because it makes the batch dimension static.
  # It is safe to do this because in that case we are repeating the input
  # indefinitely, and all batches will be full-sized.
  dataset = dataset.batch(
    batch_size, drop_remainder=drop_final_batch or (num_epochs is None))

  # 8. Split Labels & Apply Sample Weights (Per Batch)
  if label_key:
    lbl_key_safe = label_key.lower()
    split_fn = partial(_split_labels, lbl_key_safe)
    dataset = dataset.map(split_fn, num_parallel_calls=parser_num_threads, deterministic=not sloppy_ordering)

  # 9. prefetch
  dataset = dataset.prefetch(prefetch_buffer_size)

  return dataset
