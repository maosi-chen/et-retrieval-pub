# Copyright 2026 Maosi Chen
# SPDX-License-Identifier: Apache-2.0
import tensorflow as tf

def get_lut_vocab_mapping(tf_transform_output):
  """
  Reads the Land Use Type vocabulary and returns a dict mapping Class Name -> Integer ID.
  """
  feature_name = 'land_use_type'
  vocab_path = tf_transform_output.vocabulary_file_by_name(feature_name)
  mapping = {}
  try:
    with tf.io.gfile.GFile(vocab_path, 'r') as f:
      for idx, line in enumerate(f):
        token = line.strip()
        mapping[token] = idx
  except Exception as e:
    print(f"Error reading vocab: {e}")
    return None
  print(f"Loaded LUT Vocab Mapping: {mapping}")
  return mapping
